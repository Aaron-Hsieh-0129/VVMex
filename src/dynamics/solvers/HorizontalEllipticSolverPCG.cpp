#include "dynamics/solvers/HorizontalEllipticSolver.hpp"

#include "dynamics/solvers/HorizontalMultigrid.hpp"

#include "utils/Timer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace VVM::Dynamics {
namespace {

using Field = Core::Field<2>;
using Plane = Field::ViewType;
// Pass the small PCG kernel arguments directly. Staging them through Kokkos'
// shared CUDA constant buffer adds copies and is unsafe during graph replay.
using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<2>,
    Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
using Pair = Kokkos::Array<double, 2>;
constexpr int diagonal_batch = 8;
static_assert(diagonal_batch % 2 == 0, "Replayed batches must preserve the norm slots.");

// The direction, product and residual planes belong to the solver. A caller
// can supply different solution planes and convergence thresholds on each solve.
struct BatchInputs {
    Pair target;
    Kokkos::View<Real**, Kokkos::MemoryUnmanaged> solution[2];
    bool singular[2];
};

// One contiguous reduction for both systems. Accumulate in double even when
// the model fields are single precision.
template <int N>
struct Sums {
    double value[2][N]{};

    KOKKOS_INLINE_FUNCTION void
    operator+=(const Sums& other) {
        for (int k = 0; k < 2; ++k) {
            for (int n = 0; n < N; ++n) {
                value[k][n] += other.value[k][n];
            }
        }
    }
};

template <int N>
using Reduction = Kokkos::View<Sums<N>>;

// -J L on orthogonal grids. T uses U/V fluxes, Z uses V/U fluxes.
// A missing Neumann face contributes no flux. Dirichlet values are moved
// to the RHS so the Krylov vectors always have homogeneous boundaries.
struct Row {
    Real jacobian, x, south, north, inverse_diagonal;
    bool south_wall, north_wall, fixed;

    KOKKOS_INLINE_FUNCTION Real
    apply(const Plane& u, int j, int i) const {
        const Real center = u(j, i);
        const Real below = south_wall ? real(0) : u(j - 1, i);
        const Real above = north_wall ? real(0) : u(j + 1, i);
        return x * ((center - u(j, i - 1)) + (center - u(j, i + 1))) + south * (center - below) +
               north * (center - above);
    }
};

struct System {
    Plane rhs, solution, direction, residual, product;
    bool singular = false;
};

using Systems = Kokkos::Array<System, 2>;

enum Moment { Area, Reference, Potential };
enum Norm { RR, RZ, SumZ, BB, SumR, NormCount };

KOKKOS_INLINE_FUNCTION void
accumulate(double* sums, Real r, Real inverse_diagonal) {
    const double z = double(r) * inverse_diagonal;
    sums[RR] += double(r) * r;
    sums[SumR] += r;
    sums[RZ] += double(r) * z;
    sums[SumZ] += z;
}

} // namespace

struct HorizontalPcgWorkspace {
    const Core::Grid& grid;
    Core::HaloExchanger& halo;
#if defined(ENABLE_NCCL)
    // Own the reduction scratch captured by the graph. Unrelated Kokkos
    // reductions may grow the default instance's scratch between wind solves.
    Kokkos::Cuda execution{Kokkos::Cuda().cuda_stream()};
#else
    Kokkos::DefaultExecutionSpace execution;
#endif
    Policy interior;
    Kokkos::View<Row* [2]> rows;
    Plane residual[2], product[2];
    bool rows_ready = false, rows_free_slip = false;
    Reduction<3> moments{"pcg_moments"};
    Reduction<1> centered_source{"pcg_centered_source"};
    Reduction<NormCount> norms[2]{
        Reduction<NormCount>("pcg_norms_0"), Reduction<NormCount>("pcg_norms_1")};
    std::unique_ptr<HorizontalMultigrid> mg;
    Reduction<NormCount> mg_norms[2];
    int mg_solves = 0;
    Reduction<1> curvature{"pcg_curvature"};

#if defined(ENABLE_NCCL)
    cudaGraphExec_t cycle_graph = nullptr;
    cudaGraphExec_t first_graph = nullptr;
    cudaGraphExec_t diagonal_graph = nullptr;
    Kokkos::View<Sums<NormCount>, Kokkos::CudaHostPinnedSpace> batch_estimate;
    bool diagonal_warmed = false;
    Kokkos::View<BatchInputs> batch_inputs;
    bool cycle_warmed = false;

    ~HorizontalPcgWorkspace() {
        if (cycle_graph) {
            cudaGraphExecDestroy(cycle_graph);
        }
        if (first_graph) {
            cudaGraphExecDestroy(first_graph);
        }
        if (diagonal_graph) {
            cudaGraphExecDestroy(diagonal_graph);
        }
    }

    void
    set_batch_inputs(const Systems& systems, const Pair& target) {
        if (!batch_inputs.data()) {
            batch_inputs = Kokkos::View<BatchInputs>("pcg_batch_inputs");
            batch_estimate = decltype(batch_estimate)("pcg_batch_estimate");
        }
        const auto inputs = batch_inputs;
        Kokkos::parallel_for("HorizontalPCGBatchInputs", 1, KOKKOS_LAMBDA(int) {
            inputs().target = target;
            for (int k = 0; k < 2; ++k) {
                inputs().solution[k] = systems[k].solution;
                inputs().singular[k] = systems[k].singular;
            }
        });
    }

    template <typename Body>
    void
    replay(cudaGraphExec_t& executable, Body body) {
        const auto stream = Kokkos::DefaultExecutionSpace().cuda_stream();
        const auto check = [](cudaError_t status) {
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("Horizontal PCG CUDA graph: ") +
                                         cudaGetErrorString(status));
            }
        };
        if (!executable) {
            cudaGraph_t graph = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            try {
                body();
            }
            catch (...) {
                cudaStreamEndCapture(stream, &graph);
                if (graph) {
                    cudaGraphDestroy(graph);
                }
                throw;
            }
            check(cudaStreamEndCapture(stream, &graph));
            const auto status = cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            check(status);
        }
        check(cudaGraphLaunch(executable, stream));
    }
#endif

    HorizontalPcgWorkspace(const Core::Grid& grid, Core::HaloExchanger& halo, int h, int ny, int nx)
        : grid(grid), halo(halo), interior(execution, {h, h}, {ny - h, nx - h}),
          rows("pcg_rows", ny) {
        for (int k = 0; k < 2; ++k) {
            residual[k] = Plane("pcg_residual", ny, nx);
            product[k] = Plane("pcg_product", ny, nx);
        }
    }

    template <int N>
    void
    sum(const Reduction<N>& result) const {
        static_assert(sizeof(Sums<N>) == 2 * N * sizeof(double));
#if defined(ENABLE_NCCL)
        halo.sum_device_doubles(reinterpret_cast<double*>(result.data()), 2 * N);
#else
        if (grid.get_mpi_size() > 1) {
            Kokkos::fence();
            auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
            if (MPI_Allreduce(MPI_IN_PLACE,
                    host.data(),
                    2 * N,
                    MPI_DOUBLE,
                    MPI_SUM,
                    grid.get_comm()) != MPI_SUCCESS) {
                throw std::runtime_error("Horizontal PCG MPI_Allreduce failed.");
            }
            if (host.data() != result.data()) {
                Kokkos::deep_copy(result, host);
            }
        }
#endif
    }

    void
    prepare_rows(bool free_slip) {
        if (rows_ready && rows_free_slip == free_slip) {
            return;
        }
        using Core::Geometry::HorizontalLocation;
        const auto& geometry = grid.geometry();
        const auto t = geometry.device_view(HorizontalLocation::T).sqrt_g;
        const auto z = geometry.device_view(HorizontalLocation::Z).sqrt_g;
        const auto u = geometry.device_view(HorizontalLocation::U).sqrt_g_g_contra;
        const auto v = geometry.device_view(HorizontalLocation::V).sqrt_g_g_contra;
        const Real dx2 = real(1) / (geometry.dq1() * geometry.dq1());
        const Real dy2 = real(1) / (geometry.dq2() * geometry.dq2());
        const int h = grid.get_halo_cells();
        const int start = grid.get_local_physical_start_y();
        const int last = grid.get_global_points_y() - 1;
        const bool bounded = last > 0 && grid.horizontal_specification().topology.q2 ==
                                             Core::HorizontalEdgeTopology::Bounded;
        const auto coefficients = rows;
        Kokkos::parallel_for("HorizontalPCGRows",
            Kokkos::RangePolicy<>(h, grid.get_local_total_points_y() - h),
            KOKKOS_LAMBDA(int j) {
                const int y = start + j - h;
                for (int k = 0; k < 2; ++k) {
                    const bool walls = free_slip && k == 0;
                    auto& a = coefficients(j, k);
                    a.fixed = walls && y == last;
                    a.south_wall = bounded && y == 0;
                    a.north_wall = bounded && y == last - int(walls);
                    a.jacobian = k == 0 ? z(j, h) : t(j, h);
                    a.x = dx2 * (k == 0 ? v.a11(j, h) : u.a11(j, h));
                    a.south = a.south_wall && !walls
                                  ? real(0)
                                  : dy2 * (k == 0 ? u.a22(j, h) : v.a22(j - 1, h));
                    a.north = a.north_wall && !walls
                                  ? real(0)
                                  : dy2 * (k == 0 ? u.a22(j + 1, h) : v.a22(j, h));
                    a.inverse_diagonal = real(1) / (real(2) * a.x + a.south + a.north);
                }
            });
        rows_ready = true;
        rows_free_slip = free_slip;
    }

    // Fix the gauge before evaluating the true residual. The physical RHS
    // remains immutable. Its removed mean is weighted by J, not by cell count.
    void
    project(const Systems& systems, int begin, int end) const {
        const auto a = rows;
        const auto totals = moments;
        const int h = grid.get_halo_cells();
        const bool origin =
            grid.get_local_physical_start_x() == 0 && grid.get_local_physical_start_y() == 0;
        Kokkos::parallel_reduce("HorizontalPCGMeans",
            interior,
            KOKKOS_LAMBDA(int j, int i, Sums<3>& local) {
                for (int k = begin; k < end; ++k) {
                    const auto& s = systems[k];
                    if (s.singular) {
                        const double area = a(j, k).jacobian;
                        local.value[k][Area] += area;
                        // Center on one global sample so a constant RHS projects
                        // to exactly zero even with nonuniform area weights.
                        if (origin && i == h && j == h) {
                            local.value[k][Reference] += s.rhs(j, i);
                        }
                        local.value[k][Potential] += area * s.solution(j, i);
                    }
                }
            },
            totals);
        sum(totals);
        Kokkos::parallel_reduce("HorizontalPCGCenter",
            interior,
            KOKKOS_LAMBDA(int j, int i, Sums<1>& local) {
                for (int k = begin; k < end; ++k) {
                    if (systems[k].singular) {
                        const auto* m = totals().value[k];
                        systems[k].solution(j, i) -= real(m[Potential] / m[Area]);
                        local.value[k][0] +=
                            a(j, k).jacobian * (double(systems[k].rhs(j, i)) - m[Reference]);
                    }
                }
            },
            centered_source);
        sum(centered_source);
    }

    void
    true_residual(const Systems& systems, int begin, int end, Real south, Real north) const {
        const auto a = rows;
        const auto totals = moments;
        const auto source = centered_source;
        Kokkos::parallel_reduce("HorizontalPCGTrueResidual",
            interior,
            KOKKOS_LAMBDA(int j, int i, Sums<NormCount>& local) {
                for (int k = begin; k < end; ++k) {
                    const auto& s = systems[k];
                    const auto& row = a(j, k);
                    if (row.fixed) {
                        s.solution(j, i) = north;
                        continue;
                    }
                    const auto* m = totals().value[k];
                    const double mean = s.singular ? source().value[k][0] / m[Area] : 0;
                    Real b = real(row.jacobian * (mean - (double(s.rhs(j, i)) - m[Reference])));
                    if (!s.singular) {
                        if (row.south_wall) {
                            b += row.south * south;
                        }
                        if (row.north_wall) {
                            b += row.north * north;
                        }
                    }
                    const Real r = b - row.apply(s.solution, j, i);
                    s.residual(j, i) = r;
                    accumulate(local.value[k], r, row.inverse_diagonal);
                    local.value[k][BB] += double(b) * b;
                }
            },
            norms[0]);
        sum(norms[0]);
    }

    void
    precondition(const Systems& systems, int slot, const Pair& target) {
        const auto input = mg->rhs.views();
        const auto r = norms[slot];
        const auto a = rows;
        const auto dy = grid.geometry().dq2();
        // Periodic and Neumann operators have a constant null space. Even roundoff in
        // the mean of the residual can be amplified by the coarse solve.
        // Apply the projection on both sides of the V-cycle and use the
        // same projected residual in r^T z. SumR shares the PCG reduction.
        const double count = double(grid.get_global_points_x()) * grid.get_global_points_y();
        Kokkos::parallel_for("HorizontalMGSource", interior, KOKKOS_LAMBDA(int j, int i) {
            for (int k = 0; k < 2; ++k) {
                const double mean = systems[k].singular ? r().value[k][SumR] / count : 0;
                input(k, j, i) = a(j, k).fixed || r().value[k][RR] <= target[k]
                                     ? real(0)
                                     : dy * dy * (systems[k].residual(j, i) - mean);
            }
        });
#if defined(ENABLE_NCCL)
        if (mg->use_cuda_graph && cycle_warmed) {
            replay(cycle_graph, [&]() { mg->cycle(); });
        }
        else
#endif
        {
            mg->cycle();
#if defined(ENABLE_NCCL)
            cycle_warmed |= mg->use_cuda_graph;
#endif
        }
        const auto z = mg->u->views();
        Kokkos::parallel_reduce("HorizontalMGNorms",
            interior,
            KOKKOS_LAMBDA(int j, int i, Sums<NormCount>& local) {
                for (int k = 0; k < 2; ++k) {
                    if (a(j, k).fixed || r().value[k][RR] <= target[k]) {
                        continue;
                    }
                    const double v = z(k, j, i);
                    const double mean = systems[k].singular ? r().value[k][SumR] / count : 0;
                    local.value[k][RZ] += (double(systems[k].residual(j, i)) - mean) * v;
                    local.value[k][SumZ] += v;
                }
            },
            mg_norms[slot]);
        sum(mg_norms[slot]);
    }

    void
    step(const Systems& systems,
        int begin,
        int end,
        int iteration,
        bool multigrid,
        const Pair& target,
        Field& pz,
        Field& pt,
        const BatchInputs* batch = nullptr) {
        const auto a = rows;
        const auto current = norms[iteration % 2];
        const auto other = norms[1 - iteration % 2];
        if (multigrid) {
            precondition(systems, iteration % 2, target);
        }
        const auto dots = multigrid ? mg_norms[iteration % 2] : current;
        const auto previous = multigrid ? mg_norms[1 - iteration % 2] : other;
        const auto zmg =
            multigrid ? mg->u->views() : HorizontalMultigrid::Views{residual[0], residual[1]};
        const auto pap = curvature;
        const double count = double(grid.get_global_points_x()) * grid.get_global_points_y();
        const bool local = grid.get_mpi_size() == 1;
        const int h = grid.get_halo_cells();
        const int last_i = grid.get_local_total_points_x() - h - 1;
        const int last_j = grid.get_local_total_points_y() - h - 1;
        const bool periodic_y = grid.horizontal_specification().topology.q2 ==
                                    Core::HorizontalEdgeTopology::Periodic || grid.is_singleton_y();
        // The CUDA reduction limits the number of blocks. Give expensive cell
        // updates their own grid on large tiles, while retaining the original
        // reduction policy and accumulation order. Small tiles favor fusion.
#if defined(ENABLE_NCCL)
        const bool split = batch && size_t(last_i - h + 1) * (last_j - h + 1) >= 256 * 256;
        const Policy cells(execution, {h, h}, {last_j + 1, last_i + 1}, {32, 4});
#else
        constexpr bool split = false;
        const auto& cells = interior;
#endif
        // Project the preconditioned residual onto the complement of the constant null space.
        Kokkos::parallel_for("HorizontalPCGDirection", cells, KOKKOS_LAMBDA(int j, int i) {
            for (int k = begin; k < end; ++k) {
                const auto& s = systems[k];
                const auto* n = current().value[k];
                if (n[RR] <= (batch ? batch->target[k] : target[k]) || a(j, k).fixed) {
                    s.direction(j, i) = real(0);
                    continue;
                }
                const double z = multigrid ? double(zmg(k, j, i))
                                           : double(s.residual(j, i)) * a(j, k).inverse_diagonal;
                const bool singular = batch ? batch->singular[k] : s.singular;
                const double mean = singular ? dots().value[k][SumZ] / count : 0;
                const double history =
                    iteration == 0
                        ? 0
                        : dots().value[k][RZ] / previous().value[k][RZ] * s.direction(j, i);
                const Real p = real(z - mean + history);
                s.direction(j, i) = p;
                // A five-point product never reads corners or physical wall ghosts.
                // Each periodic face entry has a unique writer on a single rank.
                if (local) {
                    if (i == h) {
                        s.direction(j, last_i + 1) = p;
                    }
                    if (i == last_i) {
                        s.direction(j, h - 1) = p;
                    }
                    if (periodic_y && j == h) {
                        s.direction(last_j + 1, i) = p;
                    }
                    if (periodic_y && j == last_j) {
                        s.direction(h - 1, i) = p;
                    }
                }
            }
        });
        if (!local) {
            if (end - begin == 2) {
                halo.exchange_face_halos(pz, pt, 1);
            }
            else {
                halo.exchange_face_halos(begin == 0 ? pz : pt, 1);
            }
        }
        const auto active = KOKKOS_LAMBDA(int j, int k) {
            return !a(j, k).fixed &&
                   !(current().value[k][RR] <= (batch ? batch->target[k] : target[k]));
        };
        const auto apply = KOKKOS_LAMBDA(int j, int i, int k) {
            const auto& s = systems[k];
            const Real ap = a(j, k).apply(s.direction, j, i);
            s.product(j, i) = ap;
            return ap;
        };
        if (split) {
            Kokkos::parallel_for("HorizontalPCGApply", cells, KOKKOS_LAMBDA(int j, int i) {
                for (int k = 0; k < 2; ++k) {
                    if (active(j, k)) {
                        apply(j, i, k);
                    }
                }
            });
        }
        Kokkos::parallel_reduce("HorizontalPCGProduct",
            interior,
            KOKKOS_LAMBDA(int j, int i, Sums<1>& local) {
                for (int k = 0; k < 2; ++k) {
                    if (k < begin || k >= end || !active(j, k)) {
                        continue;
                    }
                    const auto& s = systems[k];
                    const Real ap = split ? s.product(j, i) : apply(j, i, k);
                    local.value[k][0] += double(s.direction(j, i)) * ap;
                }
            },
            pap);
        sum(pap);
        const auto update = KOKKOS_LAMBDA(int j, int i, int k) {
            const auto& s = systems[k];
            const double alpha = dots().value[k][RZ] / pap().value[k][0];
            Real& solution = batch ? batch->solution[k](j, i) : s.solution(j, i);
            solution += real(alpha * s.direction(j, i));
            const Real r = real(s.residual(j, i) - alpha * s.product(j, i));
            s.residual(j, i) = r;
            return r;
        };
        if (split) {
            Kokkos::parallel_for("HorizontalPCGUpdateFields", cells, KOKKOS_LAMBDA(int j, int i) {
                for (int k = 0; k < 2; ++k) {
                    const double denominator = pap().value[k][0];
                    if (active(j, k) && denominator > 0 && Kokkos::isfinite(denominator)) {
                        update(j, i, k);
                    }
                }
            });
        }
        Kokkos::parallel_reduce("HorizontalPCGUpdate",
            interior,
            KOKKOS_LAMBDA(int j, int i, Sums<NormCount>& local) {
                for (int k = 0; k < 2; ++k) {
                    if (k < begin || k >= end || !active(j, k)) {
                        continue;
                    }
                    const double denominator = pap().value[k][0];
                    if (!(denominator > 0) || !Kokkos::isfinite(denominator)) {
                        local.value[k][RR] = Kokkos::Experimental::quiet_NaN_v<double>;
                        continue;
                    }
                    const Real r = split ? systems[k].residual(j, i) : update(j, i, k);
                    accumulate(local.value[k], r, a(j, k).inverse_diagonal);
                }
            },
            other);
        sum(other);
    }
};

void
HorizontalEllipticSolver::solve_pcg(const Field* rhs_z,
    Field* z,
    const Field* rhs_t,
    Field* t,
    const Options& options,
    bool free_slip) {
    Utils::Timer timer("horizontal_pcg");
    using Core::Geometry::GeometryKind;
    const auto kind = grid_.geometry().kind();
    if (kind != GeometryKind::Cartesian && kind != GeometryKind::RegularLatLon) {
        throw std::invalid_argument(
            "Horizontal PCG requires Cartesian or regular_latlon geometry.");
    }
    if (!(options.relative_tolerance > 0 && options.relative_tolerance < 1)) {
        throw std::invalid_argument("Horizontal PCG relative tolerance must be between 0 and 1.");
    }
    if (free_slip && (!bounded_q2_stencils_ || !std::isfinite(options.psi_q2_minus) ||
                         !std::isfinite(options.psi_q2_plus))) {
        throw std::invalid_argument("Horizontal PCG requires finite values on both q2 walls.");
    }

    if (!pcg_) {
        pcg_ = std::make_shared<HorizontalPcgWorkspace>(grid_,
            halo_exchanger_,
            grid_.get_halo_cells(),
            grid_.get_local_total_points_y(),
            grid_.get_local_total_points_x());
    }
    auto& work = *pcg_;
    if (options.multigrid) {
        const auto& topology = grid_.horizontal_specification().topology;
        const bool periodic_cartesian = kind == GeometryKind::Cartesian && !free_slip &&
            topology.q1 == Core::HorizontalEdgeTopology::Periodic &&
            topology.q2 == Core::HorizontalEdgeTopology::Periodic;
        const bool channel = kind == GeometryKind::RegularLatLon && free_slip;
        if (!z || !t || !(periodic_cartesian || channel)) {
            throw std::invalid_argument(
                "Horizontal multigrid requires a paired solve on a doubly periodic Cartesian "
                "grid or a free-slip regular_latlon channel.");
        }
        if (!work.mg) {
            work.mg = std::make_unique<HorizontalMultigrid>(grid_, halo_exchanger_);
            work.mg_norms[0] = Reduction<NormCount>("mg_norms_0");
            work.mg_norms[1] = Reduction<NormCount>("mg_norms_1");
        }
#if defined(ENABLE_NCCL)
        for (auto* level = work.mg.get(); level; level = level->coarse.get()) {
            level->use_cuda_graph = options.cuda_graph_multigrid;
        }
#endif
    }
    work.prepare_rows(free_slip);
    const int begin = z ? 0 : 1, end = t ? 2 : 1;
    Systems systems;
    for (int k = begin; k < end; ++k) {
        auto& system = systems[k];
        system.rhs = (k == 0 ? rhs_z : rhs_t)->get_device_data();
        system.solution = (k == 0 ? z : t)->get_mutable_device_data();
        system.direction = (k == 0 ? scratch_at_z_ : scratch_at_t_).get_mutable_device_data();
        system.residual = work.residual[k];
        system.product = work.product[k];
        system.singular = !(free_slip && k == 0);
    }
    const auto refresh = [&]() {
        if (free_slip) {
            halo_exchanger_.exchange_multiple_halos({z, t}, 1);
            bounded_q2_stencils_->fill_positive_face_q2_dirichlet_halos(*z,
                options.psi_q2_minus,
                options.psi_q2_plus);
            bounded_q2_stencils_->fill_physical_q2_neumann_halos(*t);
        }
        else if (z && t) {
            refresh_solution_halos(*z, *t);
        }
        else {
            refresh_solution_halos(z ? *z : *t);
        }
    };

    // Check the actual residual before accepting a result. Restart from it
    // if the recursive estimate drifted below tolerance in finite precision.
    int iterations = 0;
    while (true) {
        work.project(systems, begin, end);
        refresh();
        work.true_residual(systems, begin, end, options.psi_q2_minus, options.psi_q2_plus);
        Sums<NormCount> initial;
        Kokkos::deep_copy(initial, work.norms[0]);
        Pair target{};
        bool converged = true;
        bool reset_wall = false;
        for (int k = begin; k < end; ++k) {
            const auto* n = initial.value[k];
            if (!std::isfinite(n[RR]) || !std::isfinite(n[BB])) {
                throw std::runtime_error("Non-finite horizontal PCG residual or source.");
            }
            if (n[BB] == 0) {
                // The homogeneous problem has the exact zero solution in this gauge.
                (k == 0 ? z : t)->set_to_zero();
                reset_wall |= !systems[k].singular;
                target[k] = n[RR];
                continue;
            }
            target[k] = options.relative_tolerance * options.relative_tolerance * n[BB];
            if (n[RR] > target[k]) {
                converged = false;
                if (iterations == options.iterations) {
                    std::ostringstream message;
                    message << "Horizontal PCG (" << (k == 0 ? "psi" : "chi") << ") failed after "
                            << iterations << " iterations, relative residual "
                            << std::sqrt(n[RR] / n[BB]) << " exceeds "
                            << options.relative_tolerance;
                    throw std::runtime_error(message.str());
                }
            }
        }
        if (converged) {
            if (options.multigrid && grid_.get_mpi_rank() == 0 &&
                (++work.mg_solves <= 10 || work.mg_solves % 100 == 0)) {
                const auto relative = [&](int k) {
                    const auto* n = initial.value[k];
                    return n[BB] == 0 ? 0.0 : std::sqrt(n[RR] / n[BB]);
                };
                std::printf("[PCG] multigrid solve=%d iterations=%d psi=%.3e chi=%.3e\n",
                    work.mg_solves,
                    iterations,
                    relative(0),
                    relative(1));
            }
            if (reset_wall) {
                refresh();
            }
            return;
        }

        // A V-cycle is much more expensive than a diagonal step. Poll after
        // each cycle to avoid launching extra cycles once both fields converge.
        const int interval = options.multigrid ? 1 : diagonal_batch;
        for (int step = 0; iterations < options.iterations;) {
            const int count = std::min(interval, options.iterations - iterations);
            Sums<NormCount> estimate;
#if defined(ENABLE_NCCL)
            const bool full_batch = options.cuda_graph_pcg && !options.multigrid && z && t &&
                                    count == diagonal_batch;
            if (full_batch && step == 0) {
                work.set_batch_inputs(systems, target);
            }
            if (full_batch && work.diagonal_warmed) {
                // Only the first step of a solve or residual restart has zero history.
                // Both graphs start and finish in norm slot zero.
                auto& graph = step == 0 ? work.first_graph : work.diagonal_graph;
                work.replay(graph, [&]() {
                    for (int i = 0; i < diagonal_batch; ++i) {
                        work.step(systems, begin, end, step + i, false, target,
                            scratch_at_z_, scratch_at_t_, work.batch_inputs.data());
                    }
                    Kokkos::deep_copy(work.execution, work.batch_estimate, work.norms[0]);
                });
                work.execution.fence("Read PCG batch residuals");
                estimate = work.batch_estimate();
            }
            else
#endif
            {
                for (int i = 0; i < count; ++i) {
                    work.step(systems, begin, end, step + i, options.multigrid, target,
                        scratch_at_z_, scratch_at_t_);
                }
                Kokkos::deep_copy(estimate, work.norms[(step + count) % 2]);
#if defined(ENABLE_NCCL)
                // Initialize Kokkos reduction scratch once before capturing either graph.
                work.diagonal_warmed |= full_batch;
#endif
            }
            iterations += count;
            step += count;
            bool done = true;
            for (int k = begin; k < end; ++k) {
                const double squared = estimate.value[k][RR];
                if (!std::isfinite(squared)) {
                    throw std::runtime_error(
                        "Horizontal PCG encountered invalid curvature or residual.");
                }
                if (squared > target[k]) {
                    done = false;
                }
            }
            if (done) {
                break;
            }
        }
    }
}

} // namespace VVM::Dynamics
