#if defined(KOKKOS_ENABLE_CUDA)
#include <nvtx3/nvToolsExt.h>
#endif
#include <algorithm>
#include <iostream>
#include <utility>
#include <limits>
#include <stdexcept>

#include "WindSolver.hpp"
#include "dynamics/solvers/TopAngularMomentum.hpp"
#include "dynamics/solvers/VerticalEllipticSolver.hpp"
#include "dynamics/operators/HorizontalWindReconstruction.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "core/geometry/HorizontalLocation.hpp"

namespace VVM {
namespace Dynamics {

namespace {
constexpr int columns_per_team = 64;

// Each thread solves one column. The last forward value stays in a register and
// earlier levels are interleaved across the team for contiguous accesses.
size_t
column_scratch_bytes(int nz, int h) {
#if defined(KOKKOS_ENABLE_CUDA)
    const int levels = nz - 2 * h - 2;
    if (levels <= 0) {
        return 0;
    }
    const size_t bytes = size_t(levels) * columns_per_team * sizeof(Real);
    if (bytes <= size_t(Kokkos::TeamPolicy<>::scratch_size_max(0))) {
        return bytes;
    }
#endif
    return 0;
}
} // namespace

WindSolver::~WindSolver() {
#if defined(ENABLE_NCCL)
    int device = -1;
    if (cudaGetDevice(&device) == cudaSuccess) {
        cudaDeviceSynchronize();
        for (const auto& graph : mapped_graphs_) {
            cudaGraphExecDestroy(graph.second);
        }

        if (solve_w_graph_exec_) {
            cudaGraphExecDestroy(solve_w_graph_exec_);
        }
        if (relax_2d_graph_exec_) {
            cudaGraphExecDestroy(relax_2d_graph_exec_);
        }
    }
#endif
}

WindSolver::WindSolver(const Core::Grid& grid,
    const Utils::ConfigurationManager& config,
    const Core::Parameters& params,
    VVM::Core::HaloExchanger& halo_exchanger,
    VVM::Core::State& state)
    : grid_(grid), config_(config), params_(params), state_(state),
      YTEM_field_("YTEM",
          {grid.get_local_total_points_z(),
              grid.get_local_total_points_y(),
              grid.get_local_total_points_x()}),
      w_deep_field_("w_deep",
          {grid.get_local_total_points_z(),
              grid.get_local_total_points_y(),
              grid.get_local_total_points_x()}),
      W3DN_field_("W3DN",
          {grid.get_local_total_points_z(),
              grid.get_local_total_points_y(),
              grid.get_local_total_points_x()}),
      rhs_psi_field_("rhs_psi", {grid.get_local_total_points_y(), grid.get_local_total_points_x()}),
      rhs_chi_field_("rhs_chi", {grid.get_local_total_points_y(), grid.get_local_total_points_x()}),
      psi_out_field_("psi_out", {grid.get_local_total_points_y(), grid.get_local_total_points_x()}),
      chi_out_field_("chi_out", {grid.get_local_total_points_y(), grid.get_local_total_points_x()}),
      psi_tmp_field_("psi_tmp", {grid.get_local_total_points_y(), grid.get_local_total_points_x()}),
      chi_tmp_field_("chi_tmp", {grid.get_local_total_points_y(), grid.get_local_total_points_x()}),
      halo_exchanger_(halo_exchanger), horizontal_elliptic_solver_(grid_, halo_exchanger_) {

    const auto& horizontal = grid_.horizontal_specification();

    if (config.get_value<bool>("dynamics.solver.predict_top_angular_momentum", false)) {
        top_angular_momentum_ = std::make_unique<TopAngularMomentum>(grid_, config_);
        if (grid_.get_mpi_rank() == 0) {
            std::cout << "[WindSolver] Predicting RLL top-layer axial angular momentum."
                      << std::endl;
        }
    }

    if (horizontal.ny > 1 && horizontal.topology.q2 == Core::HorizontalEdgeTopology::Bounded) {
        bounded_q2_stencils_ = std::make_unique<Core::Boundary::HorizontalBoundaryStencils>(grid_);
    }

    std::string solver_method_str =
        config.get_value<std::string>("dynamics.solver.w_solver_method");
    if (solver_method_str == "tridiagonal") {
        w_solver_method_ = WSolverMethod::TRIDIAGONAL;
    }
    else {
        w_solver_method_ = WSolverMethod::JACOBI;
    }

    const auto horizontal_method =
        config.get_value<std::string>("dynamics.solver.horizontal_method", "jacobi");
    if (horizontal_method == "pcg") {
        auto& options = horizontal_elliptic_options_;
        options.method = HorizontalEllipticSolver::Method::PCG;
        const auto preconditioner =
            config.get_value<std::string>("dynamics.solver.pcg_preconditioner", "diagonal");
        if (preconditioner != "diagonal" && preconditioner != "multigrid") {
            throw std::invalid_argument(
                "dynamics.solver.pcg_preconditioner must be diagonal or multigrid.");
        }
        options.multigrid = preconditioner == "multigrid";
#if defined(ENABLE_NCCL)
        // Only fixed batches are captured. The host still checks both true residuals.
        options.cuda_graph_pcg = !options.multigrid;
        options.cuda_graph_multigrid = options.multigrid &&
            config.get_value<bool>("optimization.cuda_graph_multigrid", true);
#endif
        options.iterations = config.get_value<int>("dynamics.solver.pcg_max_iterations", 4096);
        options.relative_tolerance =
            config.get_value<double>("dynamics.solver.pcg_relative_tolerance",
                options.relative_tolerance);
    }
    else if (horizontal_method == "jacobi") {
        horizontal_elliptic_options_.iterations = params_.solver_iteration;
        horizontal_elliptic_options_.diagonal_shift = params_.get_value_host(params_.WRXMU);
    }
    else {
        throw std::invalid_argument("dynamics.solver.horizontal_method must be jacobi or pcg.");
    }
    horizontal_elliptic_options_.refresh_initial_halos =
        bounded_q2_stencils_ != nullptr ||
        grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian;

    VVM::Real h_WRXMU, h_rdx2, h_rdy2;
    Kokkos::deep_copy(h_WRXMU, params_.WRXMU);
    Kokkos::deep_copy(h_rdx2, params_.rdx2);
    Kokkos::deep_copy(h_rdy2, params_.rdy2);
    h_inv_C0_ = real(1.0) / (h_WRXMU + real(2.0) * h_rdx2 + real(2.0) * h_rdy2);

    int nz = grid_.get_local_total_points_z();
    int ny = grid_.get_local_total_points_y();
    int nx = grid_.get_local_total_points_x();

    if (w_solver_method_ == WSolverMethod::TRIDIAGONAL) {
        const int h = grid_.get_halo_cells();
        const size_t ncols = static_cast<size_t>(ny - 2 * h) * static_cast<size_t>(nx - 2 * h);
        // Fall back to a global workspace on CPUs and for tall columns.
        if (!column_scratch_bytes(nz, h)) {
            tri_tmp_ = Kokkos::View<VVM::Real**>("tri_tmp", ncols, nz);
        }
    }

    if (!state_.has_field("utop_mean_tmp")) {
        state_.add_field<0>("utop_mean_tmp", {});
    }
    if (!state_.has_field("vtop_mean_tmp")) {
        state_.add_field<0>("vtop_mean_tmp", {});
    }
    if (!state_.has_field("W3DNM1")) {
        state_.add_field<3>("W3DNM1",
            {nz, ny, nx},
            Core::FieldMetadata{Core::GridStaggering::StaggeredZ,
                "m s-1",
                "previous-step vertical wind"});
    }
    if (!state_.has_field("u_topo")) {
        state_.add_field<3>("u_topo",
            {nz, ny, nx},
            Core::FieldMetadata{Core::GridStaggering::StaggeredX,
                "m s-1",
                "topography-adjusted x wind"});
    }
    if (!state_.has_field("v_topo")) {
        state_.add_field<3>("v_topo",
            {nz, ny, nx},
            Core::FieldMetadata{Core::GridStaggering::StaggeredY,
                "m s-1",
                "topography-adjusted y wind"});
    }
    if (!state_.has_field("w_topo")) {
        state_.add_field<3>("w_topo",
            {nz, ny, nx},
            Core::FieldMetadata{Core::GridStaggering::StaggeredZ,
                "m s-1",
                "topography-adjusted vertical wind"});
    }
    if (!state_.has_field("xi_topo")) {
        state_.add_field<3>("xi_topo",
            {nz, ny, nx},
            Core::FieldMetadata{Core::GridStaggering::StaggeredYZ,
                "s-1",
                "topography-adjusted x vorticity"});
    }
    if (!state_.has_field("eta_topo")) {
        state_.add_field<3>("eta_topo",
            {nz, ny, nx},
            Core::FieldMetadata{Core::GridStaggering::StaggeredXZ,
                "s-1",
                "topography-adjusted y vorticity"});
    }
}

void
WindSolver::solve(const Core::BoundaryConditionManager& bc_manager, Real step_fraction) {

    if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian) {

        solve_generalized(step_fraction);
        return;
    }

    prepare_cartesian_wind_recovery_inputs(bc_manager);

    const bool implicit = state_.has_field("implicit_w_dt_gamma");
    if (implicit) {
        update_cartesian_sponge(step_fraction);
    }
    solve_w();
    if (implicit) {
        apply_implicit_w_sponge(cartesian_sponge_.drag,
            &xi_topo_ref_.get(state_, "xi_topo"), &eta_topo_ref_.get(state_, "eta_topo"));
    }
    recover_cartesian_horizontal_wind();
}

void
WindSolver::update_cartesian_sponge(Real step_fraction) {
    auto& storage = cartesian_sponge_;
    if (!(step_fraction > real(0) && step_fraction <= real(1))) {
        throw std::invalid_argument("Implicit w sponge requires a step fraction in (0, 1].");
    }
    if (storage.fraction == step_fraction) {
        return;
    }
    const int nz = grid_.get_local_total_points_z(), h = grid_.get_halo_cells();
    if (!storage.drag.data()) {
        using Profile = Core::Field<1>::ViewType;
        storage = {Profile("w_drag", nz), Profile("w_scale", nz), Profile("w_lower", nz),
            Profile("w_diagonal", nz), Profile("w_upper", nz), Profile("w_pivot", nz),
            Profile("w_normalized_upper", nz)};
    }
    storage.fraction = step_fraction;
    const auto drag = storage.drag, scale = storage.scale;
    const auto a = storage.lower, b = storage.diagonal, c = storage.upper;
    const auto pivot = storage.pivot, normalized = storage.normalized_upper;
    const auto base = state_.get_field<1>("implicit_w_dt_gamma").get_device_data();
    const auto lower = params_.AGAU.get_device_data(), upper = params_.CGAU.get_device_data();
    const auto diagonal = params_.BGAU.get_device_data();

    // Divide (1 + dt*gamma) Lh w + Lz w = rhs by 1 + dt*gamma. All Cartesian
    // columns share the same factors. Keep graph-captured pointers stable.
    Kokkos::parallel_for("CartesianSpongeFactors", 1, KOKKOS_LAMBDA(int) {
        for (int k = h; k < nz - h - 1; ++k) {
            drag(k) = step_fraction * base(k);
            scale(k) = real(1) / (real(1) + drag(k));
            a(k) = lower(k) * scale(k);
            c(k) = upper(k) * scale(k);
            b(k) = diagonal(k) + (real(1) - scale(k)) * (lower(k) + upper(k));
            pivot(k) = b(k) - (k == h ? real(0) : a(k) * normalized(k - 1));
            normalized(k) = c(k) / pivot(k);
        }
    });
}

void
WindSolver::solve_w() {
    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    // The private work arrays carry the Grid halo, so they share extents and index
    // origin with the State fields: no shift between the two.
    const auto& iter_num = params_.solver_iteration;
    const auto& rdx = params_.rdx;
    const auto& rdy = params_.rdy;
    const auto& rdx2 = params_.rdx2;
    const auto& rdy2 = params_.rdy2;
    // const auto& rdz2 = params.rdz2;
    const auto& WRXMU = params_.WRXMU;
    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();
    const auto& c = cartesian_sponge_;
    const auto scale = c.scale;
    const auto AGAU = scale.data() ? c.lower : params_.AGAU.get_device_data();
    const auto BGAU = scale.data() ? c.diagonal : params_.BGAU.get_device_data();
    const auto CGAU = scale.data() ? c.upper : params_.CGAU.get_device_data();

    const auto& rhobar_up = rhobar_up_ref_.get(state_, "rhobar_up").get_device_data();
    const auto& xi = xi_topo_ref_.get(state_, "xi_topo").get_device_data();
    const auto& eta = eta_topo_ref_.get(state_, "eta_topo").get_device_data();

    auto& w_field = w_ref_.get(state_, "w");
    auto& w = w_field.get_mutable_device_data();

    auto YTEM = YTEM_field_.get_mutable_device_data();

    Kokkos::parallel_for("Poisson",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h, h, h}, {nz - h - 1, ny - h, nx - h}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const Real rhs = -(eta(k, j, i) - eta(k, j, i - 1)) * rdx() -
                             (xi(k, j, i) - xi(k, j - 1, i)) * rdy();
            YTEM(k, j, i) = scale.data() ? scale(k) * rhs : rhs;
        });

    // Linear extrapolation of initial guess
    auto& W3DNM1 = W3DNM1_ref_.get(state_, "W3DNM1").get_mutable_device_data();
    auto w_deep = w_deep_field_.get_mutable_device_data();
    Kokkos::parallel_for("W3DNP1",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            VVM::Real w_val = w(k, j, i);

            if (k >= h && k < nz - h - 1) {
                VVM::Real w_np1 = real(2.0) * w_val - W3DNM1(k, j, i);
                W3DNM1(k, j, i) = w_val;
                w(k, j, i) = w_np1;
                w_deep(k, j, i) = w_np1;
            }
            else {
                W3DNM1(k, j, i) = w_val;
                w_deep(k, j, i) = w_val;
            }
        });

    const auto bn_new = scale.data() ? c.pivot : params_.bn_new.get_device_data();
    const auto cn_new = scale.data() ? c.normalized_upper : params_.cn_new.get_device_data();
#if defined(ENABLE_NCCL)
    cudaStream_t stream = Kokkos::Cuda().cuda_stream();
    if (solve_w_graph_created_) {
        cudaGraphLaunch(solve_w_graph_exec_, stream);
        return;
    }
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
#endif

    // cur holds the newest iterate. Swapping Field pointers (rather than mutating the
    // Views in place) keeps the sequence deterministic, which is what makes the
    // captured graph valid for replay.
    DeepField* cur = &w_deep_field_;
    DeepField* prv = &W3DN_field_;
    if (bounded_q2_stencils_) {
        const int initial_halo_depth = w_solver_method_ == WSolverMethod::TRIDIAGONAL ? 1 : -1;
        exchange_w_solver_halos(*cur, initial_halo_depth);
    }

    if (w_solver_method_ == WSolverMethod::TRIDIAGONAL) {
        const size_t scratch_bytes = column_scratch_bytes(nz, h);
        for (int iter = 0; iter < iter_num; iter++) {
            {
                const int jlo = h, jhi = ny - h;
                const int ilo = h, ihi = nx - h;

                std::swap(cur, prv);
                auto P = prv->get_mutable_device_data();
                auto C = cur->get_mutable_device_data();

                const int nj = jhi - jlo, ni = ihi - ilo;
                const int ncols = nj * ni;
                const auto solve_column = KOKKOS_LAMBDA(int idx, Real* column, size_t stride) {
                    const int j = jlo + idx / ni;
                    const int i = ilo + idx % ni;

                    // Forward elimination. Keep division to preserve rounding.
                    Real forward =
                        (WRXMU() * P(h, j, i) + (P(h, j, i + 1) + P(h, j, i - 1)) * rdx2() +
                            (P(h, j + 1, i) + P(h, j - 1, i)) * rdy2() + YTEM(h, j, i)) /
                        BGAU(h);
#if defined(__CUDACC__)
#pragma unroll 8
#endif
                    for (int k = h + 1; k <= nz - h - 2; k++) {
                        column[(k - h - 1) * stride] = forward;
                        const VVM::Real rhs_k =
                            WRXMU() * P(k, j, i) + (P(k, j, i + 1) + P(k, j, i - 1)) * rdx2() +
                            (P(k, j + 1, i) + P(k, j - 1, i)) * rdy2() + YTEM(k, j, i);
                        forward = (rhs_k - AGAU(k) * forward) / bn_new(k);
                    }

                    // Backward substitution
                    Real pm_next = forward;
                    C(nz - h - 2, j, i) = pm_next / rhobar_up(nz - h - 2);
#if defined(__CUDACC__)
#pragma unroll 8
#endif
                    for (int k = nz - h - 3; k >= h; k--) {
                        const VVM::Real pm_k = column[(k - h) * stride] - cn_new(k) * pm_next;
                        C(k, j, i) = pm_k / rhobar_up(k);
                        pm_next = pm_k;
                    }

                    // Rigid lid and surface.
                    C(h - 1, j, i) = real(0.0);
                    C(nz - h - 1, j, i) = real(0.0);
                };

                // Pass the closure as kernel arguments. Kokkos' constant-memory
                // staging synchronizes an event, which is illegal during graph capture.
                constexpr auto light = Kokkos::Experimental::WorkItemProperty::HintLightWeight;
                if (scratch_bytes) {
                    using Team = Kokkos::TeamPolicy<>;
                    const int teams = (ncols + columns_per_team - 1) / columns_per_team;
                    Team policy(teams, columns_per_team);
                    policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));
                    Kokkos::parallel_for("fused_tridiagonal_solver_scratch",
                        Kokkos::Experimental::require(policy, light),
                        KOKKOS_LAMBDA(const Team::member_type& team) {
                            auto* storage = static_cast<Real*>(
                                team.team_shmem().get_shmem(scratch_bytes));
                            const int idx = team.league_rank() * columns_per_team + team.team_rank();
                            if (idx < ncols) {
                                solve_column(idx, storage + team.team_rank(), columns_per_team);
                            }
                        });
                }
                else {
                    const auto tmp = tri_tmp_;
                    Kokkos::parallel_for("fused_tridiagonal_solver",
                        Kokkos::Experimental::require(Kokkos::RangePolicy<>(0, ncols), light),
                        KOKKOS_LAMBDA(int idx) {
                            solve_column(idx, &tmp(idx, h), tmp.stride_1());
                        });
                }
            }
            exchange_w_solver_faces(*cur);
        }
    }
    else {
        // Jacobi writes only where diagonal_term != 0, so the iterate must stay in one
        // buffer (as in the original) rather than alternating between two.
        auto C = cur->get_mutable_device_data();
        auto P = prv->get_mutable_device_data();
        for (int iter = 0; iter < iter_num; iter++) {
            {
                const int jlo = h, jhi = ny - h;
                const int ilo = h, ihi = nx - h;

                Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), P, C);

                Kokkos::parallel_for("jacobi_w_solver",
                    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h, jlo, ilo}, {nz - h - 1, jhi, ihi}),
                    KOKKOS_LAMBDA(int k, int j, int i) {
                        const VVM::Real horizontal_terms =
                            (P(k, j, i + 1) + P(k, j, i - 1)) * rdx2() +
                            (P(k, j + 1, i) + P(k, j - 1, i)) * rdy2();

                        const VVM::Real vertical_terms =
                            -AGAU(k) * P(k - 1, j, i) * rhobar_up(k - 1) -
                            CGAU(k) * P(k + 1, j, i) * rhobar_up(k + 1);

                        const VVM::Real diagonal_term = BGAU(k) * rhobar_up(k) - WRXMU();

                        if (diagonal_term != real(0.0)) {
                            C(k, j, i) =
                                (YTEM(k, j, i) + horizontal_terms + vertical_terms) / diagonal_term;
                        }
                    });
            }
            exchange_w_solver_faces(*cur);
        }
    }

    // Back into the State field, then the same depth-1 refresh the original did.
    {
        auto RES = cur->get_mutable_device_data();
        Kokkos::parallel_for("scatter_w_priv",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h - 1, h, h}, {nz - h, ny - h, nx - h}),
            KOKKOS_LAMBDA(int k, int j, int i) { w(k, j, i) = RES(k, j, i); });
    }
    halo_exchanger_.exchange_halos(w_field, 1);

    if (bounded_q2_stencils_) {
        bounded_q2_stencils_->fill_constant_q2_halos(w_field);
    }

#if defined(ENABLE_NCCL)
    cudaGraph_t graph = nullptr;
    cudaStreamEndCapture(stream, &graph);

    if (graph != nullptr) {
        cudaGraphInstantiate(&solve_w_graph_exec_, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        solve_w_graph_created_ = true;

        cudaGraphLaunch(solve_w_graph_exec_, stream);
    }
#endif
    return;
}

void
WindSolver::diagnose_cartesian_horizontal_potentials() {
    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();

    const auto& rhobar = rhobar_ref_.get(state_, "rhobar").get_device_data();
    const auto& rhobar_up = rhobar_up_ref_.get(state_, "rhobar_up").get_device_data();
    const auto& rdz = params_.rdz;

    auto& psi_field = psi_ref_.get(state_, "psi");
    auto& psinm1_field = psinm1_ref_.get(state_, "psinm1");
    auto& chi_field = chi_ref_.get(state_, "chi");
    auto& chinm1_field = chinm1_ref_.get(state_, "chinm1");

    auto& psi = psi_field.get_mutable_device_data();
    const auto& psinm1 = psinm1_field.get_device_data();

    auto& chi = chi_field.get_mutable_device_data();
    const auto& chinm1 = chinm1_field.get_device_data();

    const auto& zeta = zeta_con_ref_.get(state_, "zeta_con").get_device_data();
    auto& w = w_ref_.get(state_, "w").get_mutable_device_data();

    {
        auto rhs_psi = rhs_psi_field_.get_mutable_device_data();
        auto rhs_chi = rhs_chi_field_.get_mutable_device_data();
        auto psi_out = psi_out_field_.get_mutable_device_data();
        auto chi_out = chi_out_field_.get_mutable_device_data();

        // Right-hand sides and the time-extrapolated initial guesses,
        // preserving the existing Cartesian arithmetic exactly.
        Kokkos::parallel_for("build_rhs_and_guess_2d",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {ny, nx}),
            KOKKOS_LAMBDA(int j, int i) {
                rhs_psi(j, i) = zeta(nz - h - 1, j, i);

                rhs_chi(j, i) = flex_height_coef_mid(nz - h - 1) * rhobar_up(nz - h - 2) *
                                w(nz - h - 2, j, i) * rdz() / rhobar(nz - h - 1);

                psi_out(j, i) = real(2.) * psi(j, i) - psinm1(j, i);

                chi_out(j, i) = real(2.) * chi(j, i) - chinm1(j, i);
            });
    }

    relax_2d_batched();

    {
        auto psi_out = psi_out_field_.get_mutable_device_data();
        auto chi_out = chi_out_field_.get_mutable_device_data();
        auto psinm1_w = psinm1_field.get_mutable_device_data();
        auto chinm1_w = chinm1_field.get_mutable_device_data();

        Kokkos::parallel_for("scatter_psi_chi",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
            KOKKOS_LAMBDA(int j, int i) {
                psinm1_w(j, i) = psi(j, i);
                chinm1_w(j, i) = chi(j, i);

                psi(j, i) = psi_out(j, i);
                chi(j, i) = chi_out(j, i);
            });
    }

    halo_exchanger_.exchange_multiple_halos({&psi_field, &chi_field, &psinm1_field, &chinm1_field});

    fill_bounded_q2_potential_halos(psi_field, chi_field);
    fill_bounded_q2_potential_halos(psinm1_field, chinm1_field);
}

void
WindSolver::recover_cartesian_horizontal_wind() {
    diagnose_cartesian_horizontal_potentials();

    reconstruct_cartesian_top_wind();

    apply_cartesian_top_wind_closure();

    integrate_uv_from_top();

    finalize_cartesian_wind();
    return;
}

void
WindSolver::integrate_uv_from_top() {
    if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian) {
        throw std::logic_error("WindSolver::integrate_uv_from_top currently implements Cartesian "
                               "State wind integration only.");
    }

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    auto& u = u_ref_.get(state_, "u").get_mutable_device_data();
    auto& v = v_ref_.get(state_, "v").get_mutable_device_data();
    const auto& w = w_ref_.get(state_, "w").get_device_data();
    const auto& xi = xi_topo_ref_.get(state_, "xi_topo").get_device_data();
    const auto& eta = eta_topo_ref_.get(state_, "eta_topo").get_device_data();

    const auto& rdx = params_.rdx;
    const auto& rdy = params_.rdy;
    const auto& dz = params_.dz;
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();

    Kokkos::parallel_for("u_downward_integration",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
        KOKKOS_LAMBDA(const int j, const int i) {
            // Preserve the original arithmetic and serial column dependency.
            // Cartesian conventions: xi = omega^1, eta = -omega^2.
            Real u_prev = u(nz - h - 1, j, i);
            Real v_prev = v(nz - h - 1, j, i);
#if defined(__CUDACC__)
#pragma unroll 8
#endif
            for (int k = nz - h - 2; k >= h - 1; --k) {
                u_prev -= ((w(k, j, i + 1) - w(k, j, i)) * rdx() - eta(k, j, i)) * dz() /
                          flex_height_coef_up(k);
                v_prev -= ((w(k, j + 1, i) - w(k, j, i)) * rdy() - xi(k, j, i)) * dz() /
                          flex_height_coef_up(k);
                u(k, j, i) = u_prev;
                v(k, j, i) = v_prev;
            }

            // Preserve VVMex's upward integration into the first upper ghost.
            // Do not replace this with CVVM's copied upper ghost in this path.
            u(nz - h, j, i) =
                u(nz - h - 1, j, i) +
                ((w(nz - h - 1, j, i + 1) - w(nz - h - 1, j, i)) * rdx() - eta(nz - h - 1, j, i)) *
                    dz() / flex_height_coef_up(nz - h - 1);
            v(nz - h, j, i) =
                v(nz - h - 1, j, i) +
                ((w(nz - h - 1, j + 1, i) - w(nz - h - 1, j, i)) * rdy() - xi(nz - h - 1, j, i)) *
                    dz() / flex_height_coef_up(nz - h - 1);
        });
}

// Solve the Z-point streamfunction and T-point velocity potential together.
// The surrounding CUDA graph remains owned by WindSolver because it is tied to
// these persistent WindSolver fields and is replayed by solve_uv().
void
WindSolver::relax_2d_batched() {
    // PCG checks convergence between batches, outside fixed-sweep graph capture.
    if (horizontal_elliptic_options_.method == HorizontalEllipticSolver::Method::PCG) {
        horizontal_elliptic_solver_.solve_at_z_and_t(rhs_psi_field_,
            psi_out_field_,
            rhs_chi_field_,
            chi_out_field_,
            horizontal_elliptic_options_);
        return;
    }

    const auto geometry_kind = grid_.geometry().kind();

#if defined(ENABLE_NCCL)
    cudaStream_t stream = Kokkos::Cuda().cuda_stream();

    if (relax_2d_graph_created_) {
        cudaGraphLaunch(relax_2d_graph_exec_, stream);
        return;
    }

    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
#endif

    if (geometry_kind == Core::Geometry::GeometryKind::Cartesian) {
        // Keep the original VVMex Cartesian solver exactly. Besides avoiding
        // unnecessary metric work, this preserves its floating-point ordering
        // and therefore its established regression results.
        const auto& WRXMU = params_.WRXMU;
        const auto& rdx2 = params_.rdx2;
        const auto& rdy2 = params_.rdy2;
        const int iter_num = params_.solver_iteration;

        const auto cartesian_geometry =
            grid_.geometry().device_view(Core::Geometry::HorizontalLocation::T);
        const VVM::Real cartesian_jacobian = cartesian_geometry.sqrt_g.constant;

        const int h = grid_.get_halo_cells();
        const int ny = grid_.get_local_total_points_y();
        const int nx = grid_.get_local_total_points_x();

        const VVM::Real inv_C0 = h_inv_C0_;

        auto rhs_psi = rhs_psi_field_.get_mutable_device_data();
        auto rhs_chi = rhs_chi_field_.get_mutable_device_data();

        Core::Field<2>* psi_cur = &psi_out_field_;
        Core::Field<2>* psi_prv = &psi_tmp_field_;
        Core::Field<2>* chi_cur = &chi_out_field_;
        Core::Field<2>* chi_prv = &chi_tmp_field_;

        if (bounded_q2_stencils_) {
            exchange_2d_solver_halos(*psi_cur, *chi_cur, 1);
        }

        for (int iter = 0; iter < iter_num; ++iter) {
            std::swap(psi_cur, psi_prv);
            std::swap(chi_cur, chi_prv);

            auto Pp = psi_prv->get_mutable_device_data();
            auto Cp = psi_cur->get_mutable_device_data();
            auto Pc = chi_prv->get_mutable_device_data();
            auto Cc = chi_cur->get_mutable_device_data();

            Kokkos::parallel_for("AOUT",
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
                KOKKOS_LAMBDA(const int j, const int i) {
                    // Cp(j, i) =
                    //     (WRXMU() * Pp(j, i) +
                    //      rdx2() * (Pp(j, i - 1) + Pp(j, i + 1)) +
                    //      rdy2() * (Pp(j - 1, i) + Pp(j + 1, i)) -
                    //      rhs_psi(j, i)) *
                    //     inv_C0;
                    //
                    // Cc(j, i) =
                    //     (WRXMU() * Pc(j, i) +
                    //      rdx2() * (Pc(j, i - 1) + Pc(j, i + 1)) +
                    //      rdy2() * (Pc(j - 1, i) + Pc(j + 1, i)) -
                    //      rhs_chi(j, i)) *
                    //     inv_C0;

                    Cp(j, i) = (WRXMU() * Pp(j, i) + rdx2() * (Pp(j, i - 1) + Pp(j, i + 1)) +
                                   rdy2() * (Pp(j - 1, i) + Pp(j + 1, i)) -
                                   cartesian_jacobian * rhs_psi(j, i)) *
                               inv_C0;

                    Cc(j, i) = (WRXMU() * Pc(j, i) + rdx2() * (Pc(j, i - 1) + Pc(j, i + 1)) +
                                   rdy2() * (Pc(j - 1, i) + Pc(j + 1, i)) -
                                   cartesian_jacobian * rhs_chi(j, i)) *
                               inv_C0;
                });

            exchange_2d_solver_faces(*psi_cur, *chi_cur);
        }

        if (psi_cur != &psi_out_field_) {
            Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                psi_out_field_.get_mutable_device_data(),
                psi_cur->get_device_data());

            Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                chi_out_field_.get_mutable_device_data(),
                chi_cur->get_device_data());
        }
    }
    else {
        // Non-Cartesian geometries use the generalized metric-aware solver.
        // Psi is at Z and chi is at T.
        horizontal_elliptic_solver_.solve_at_z_and_t(rhs_psi_field_,
            psi_out_field_,
            rhs_chi_field_,
            chi_out_field_,
            horizontal_elliptic_options_);
    }

#if defined(ENABLE_NCCL)
    cudaGraph_t graph = nullptr;
    cudaStreamEndCapture(stream, &graph);

    if (graph != nullptr) {
        cudaGraphInstantiate(&relax_2d_graph_exec_, graph, nullptr, nullptr, 0);

        cudaGraphDestroy(graph);
        relax_2d_graph_created_ = true;
        cudaGraphLaunch(relax_2d_graph_exec_, stream);
    }
#endif
}

void
WindSolver::fill_bounded_q2_potential_halos(Core::Field<2>& first, Core::Field<2>& second) const {
    if (!bounded_q2_stencils_) {
        return;
    }

    bounded_q2_stencils_->fill_constant_q2_halos(first);
    bounded_q2_stencils_->fill_constant_q2_halos(second);
}

void
WindSolver::exchange_2d_solver_halos(
    Core::Field<2>& first, Core::Field<2>& second, const int depth) {

    halo_exchanger_.exchange_multiple_halos({&first, &second}, depth);
    fill_bounded_q2_potential_halos(first, second);
}

void
WindSolver::exchange_2d_solver_faces(Core::Field<2>& first, Core::Field<2>& second) {
    halo_exchanger_.exchange_face_halos(first, second, 1);
    fill_bounded_q2_potential_halos(first, second);
}

void
WindSolver::exchange_w_solver_halos(WindSolver::DeepField& field, const int depth) {
    halo_exchanger_.exchange_halos(field, depth);

    // The q2 wall is external to MPI communication. Apply the physical
    // zero-normal-gradient condition after every iterative halo exchange.
    if (bounded_q2_stencils_) {
        bounded_q2_stencils_->fill_constant_q2_halos(field);
    }
}

void
WindSolver::exchange_w_solver_faces(WindSolver::DeepField& field) {
    halo_exchanger_.exchange_face_halos(field, 1);
    if (bounded_q2_stencils_) {
        bounded_q2_stencils_->fill_constant_q2_halos(field);
    }
}

void
WindSolver::reconstruct_cartesian_top_wind() {
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const auto psi = psi_ref_.get(state_, "psi").get_device_data();
    const auto chi = chi_ref_.get(state_, "chi").get_device_data();
    auto& utop_field = utop_ref_.get(state_, "utop");
    auto& vtop_field = vtop_ref_.get(state_, "vtop");
    auto& utop = utop_field.get_mutable_device_data();
    auto& vtop = vtop_field.get_mutable_device_data();

    const auto reconstruction =
        Operators::make_horizontal_wind_reconstruction_device_view(grid_.geometry());

    Kokkos::parallel_for("calculate_uvtop",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
        KOKKOS_LAMBDA(const int j, const int i) {
            // The shared reconstruction returns covariant horizontal wind.
            // For Cartesian geometry:
            //
            //   g_ij = delta_ij
            //
            // so covariant, contravariant, and physical horizontal
            // components are identical.
            utop(j, i) = reconstruction.calculate_covariant_q1_at_u(psi, chi, j, i);

            vtop(j, i) = reconstruction.calculate_covariant_q2_at_v(psi, chi, j, i);
        });
}

void
WindSolver::apply_cartesian_top_wind_closure() {
    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    auto& utop_field = utop_ref_.get(state_, "utop");
    auto& vtop_field = vtop_ref_.get(state_, "vtop");

    const auto& utop = utop_field.get_device_data();
    const auto& vtop = vtop_field.get_device_data();

    auto& u_field = u_ref_.get(state_, "u");
    auto& v_field = v_ref_.get(state_, "v");
    auto& u = u_field.get_mutable_device_data();
    auto& v = v_field.get_mutable_device_data();

    auto& utopm = utop_mean_tmp_ref_.get(state_, "utop_mean_tmp").get_mutable_device_data();
    auto& vtopm = vtop_mean_tmp_ref_.get(state_, "vtop_mean_tmp").get_mutable_device_data();

    state_.calculate_horizontal_means(utop_field, vtop_field, utopm, vtopm);

    const auto& utopmn = utopmn_ref_.get(state_, "utopmn").get_device_data();
    const auto& vtopmn = vtopmn_ref_.get(state_, "vtopmn").get_device_data();

    // Keep the original clipping behavior exactly.
    Kokkos::parallel_for("DataClipZero", 1, KOKKOS_LAMBDA(const int i) {
        if (Kokkos::abs(utopm()) < 1e-15) {
            utopm() = real(0.0);
        }

        if (Kokkos::abs(vtopm()) < 1e-15) {
            vtopm() = real(0.0);
        }
    });

    Kokkos::parallel_for("uvtop_process",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
        KOKKOS_LAMBDA(int j, int i) {
            u(nz - h - 1, j, i) = utopmn() + utop(j, i) - utopm();

            v(nz - h - 1, j, i) = vtopmn() + vtop(j, i) - vtopm();
        });
}

void
WindSolver::finalize_cartesian_wind() {
    if (uv_fields_.empty()) {
        uv_fields_ = {&u_ref_.get(state_, "u"), &v_ref_.get(state_, "v")};
    }

    halo_exchanger_.exchange_multiple_halos(uv_fields_);
}

void
WindSolver::prepare_cartesian_wind_recovery_inputs(
    const Core::BoundaryConditionManager& bc_manager) {
    const auto& ITYPEU = ITYPEU_ref_.get(state_, "ITYPEU").get_device_data();
    const auto& ITYPEV = ITYPEV_ref_.get(state_, "ITYPEV").get_device_data();
    const auto& ITYPEW = ITYPEW_ref_.get(state_, "ITYPEW").get_device_data();

    const auto& max_topo_idx = params_.max_topo_idx;
    auto& u_topo = u_topo_ref_.get(state_, "u_topo").get_mutable_device_data();
    const auto& u = u_ref_.get(state_, "u").get_device_data();
    auto& v_topo = v_topo_ref_.get(state_, "v_topo").get_mutable_device_data();
    const auto& v = v_ref_.get(state_, "v").get_device_data();
    auto& w_topo = w_topo_ref_.get(state_, "w_topo").get_mutable_device_data();
    const auto& w = w_ref_.get(state_, "w").get_device_data();

    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), u_topo, u);
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), v_topo, v);
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), w_topo, w);

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    Kokkos::parallel_for("wind_topo",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h - 1, 0, 0}, {max_topo_idx + 2, ny, nx}),
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            if (ITYPEU(k, j, i) != 1) {
                u_topo(k, j, i) = 0;
            }
            else {
                u_topo(k, j, i) = u(k, j, i);
            }

            if (ITYPEV(k, j, i) != 1) {
                v_topo(k, j, i) = 0;
            }
            else {
                v_topo(k, j, i) = v(k, j, i);
            }

            if (ITYPEW(k, j, i) != 1) {
                w_topo(k, j, i) = 0;
            }
            else {
                w_topo(k, j, i) = w(k, j, i);
            }
        });

    auto& xi_topo = xi_topo_ref_.get(state_, "xi_topo").get_mutable_device_data();
    const auto& xi = xi_con_ref_.get(state_, "xi_con").get_device_data();
    auto& eta_topo = eta_topo_ref_.get(state_, "eta_topo").get_mutable_device_data();
    const auto& eta = eta_con_ref_.get(state_, "eta_con").get_device_data();

    const auto& rdx = params_.rdx;
    const auto& rdy = params_.rdy;
    const auto& rdz = params_.rdz;
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();

    Kokkos::parallel_for("vorticity_topo",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h - 1, h, h}, {nz - h, ny - h, nx - h}),
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            if (ITYPEV(k, j, i) != 1) {
                xi_topo(k, j, i) =
                    (w_topo(k, j + 1, i) - w_topo(k, j, i)) * rdy() -
                    (v_topo(k + 1, j, i) - v_topo(k, j, i)) * rdz() * flex_height_coef_up(k);
            }
            else {
                xi_topo(k, j, i) = xi(k, j, i);
            }

            if (ITYPEU(k, j, i) != 1) {
                eta_topo(k, j, i) =
                    (w_topo(k, j, i + 1) - w_topo(k, j, i)) * rdx() -
                    (u_topo(k + 1, j, i) - u_topo(k, j, i)) * rdz() * flex_height_coef_up(k);
            }
            else {
                eta_topo(k, j, i) = eta(k, j, i);
            }
        });

    halo_exchanger_.exchange_halos(xi_topo_ref_.get(state_, "xi_topo"));
    halo_exchanger_.exchange_halos(eta_topo_ref_.get(state_, "eta_topo"));
    bc_manager.apply_horizontal_bcs(xi_topo_ref_.get(state_, "xi_topo"));
    bc_manager.apply_horizontal_bcs(eta_topo_ref_.get(state_, "eta_topo"));
}

void
WindSolver::initialize_restart_history() {
    // Use the physical restart wind as the first extrapolation history.
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
        W3DNM1_ref_.get(state_, "W3DNM1").get_mutable_device_data(),
        w_ref_.get(state_, "w").get_device_data());

    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
        psinm1_ref_.get(state_, "psinm1").get_mutable_device_data(),
        psi_ref_.get(state_, "psi").get_device_data());

    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
        chinm1_ref_.get(state_, "chinm1").get_mutable_device_data(),
        chi_ref_.get(state_, "chi").get_device_data());
}

} // namespace Dynamics
} // namespace VVM
