#ifndef VVM_DYNAMICS_WIND_SOLVER_HPP
#define VVM_DYNAMICS_WIND_SOLVER_HPP

#include <memory>
#include <map>
#include <vector>
#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

#include "core/grid/Grid.hpp"
#include "core/Parameters.hpp"
#include "core/state/State.hpp"
#include "core/boundary/HorizontalBoundaryStencils.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "core/vvm_types.hpp"
#include "core/boundary/BoundaryConditionManager.hpp"
#include "dynamics/solvers/HorizontalEllipticSolver.hpp"
#include "dynamics/solvers/HorizontalWindTopologyConstraint.hpp"
#include "dynamics/solvers/GeneralizedWindDiagnostic.hpp"
#include "dynamics/spatial_schemes/SpatialScheme.hpp"
#include "utils/ConfigurationManager.hpp"

namespace VVM {
namespace Dynamics {

enum class WSolverMethod { TRIDIAGONAL, JACOBI };

class VerticalEllipticSolver;
class TopAngularMomentum;

class WindSolver {
public:
    WindSolver(const Core::Grid& grid,
        const Utils::ConfigurationManager& config,
        const Core::Parameters& params,
        VVM::Core::HaloExchanger& halo_exchanger,
        VVM::Core::State& state);
    ~WindSolver();

    WindSolver(const WindSolver&) = delete;
    WindSolver& operator=(const WindSolver&) = delete;

    void solve(const Core::BoundaryConditionManager& bc_manager, Real step_fraction = real(1));

    void solve_w();
    void recover_cartesian_horizontal_wind(); // original solve_uv
    void solve_generalized(Real step_fraction = real(1));
    void predict_top_angular_momentum(bool coriolis, bool turbulence);
    void initialize_generalized_restart_state(bool canonical_horizontal_state = false);

    void relax_2d_batched();

    // Prepares the Cartesian terrain-adjusted wind/vorticity inputs used by
    // solve_w() and integrate_uv_from_top().
    void prepare_cartesian_wind_recovery_inputs(const Core::BoundaryConditionManager& bc_manager);

    // Integrate existing State u/v from their prescribed top physical level.
    // Uses xi_topo and legacy-sign eta_topo. Does not solve potentials,
    // modify top means, or exchange horizontal halos.
    // Currently implemented only for Cartesian geometry.
    void integrate_uv_from_top();

    void finalize_generalized_wind(Core::Field<3>& u_field, Core::Field<3>& v_field, bool terrain);

    // Generalized diagnostic execution and CUDA graph capture/replay.
    void diagnose_cartesian_horizontal_potentials();

    void reconstruct_cartesian_top_wind();
    void apply_cartesian_top_wind_closure();

    void snapshot_generalized_top_vertical_vorticity();

    GeneralizedWindDiagnosticFields prepare_generalized_wind_recovery(
        bool initial, bool terrain, GeneralizedWindDiagnosticOptions& options);

    void execute_generalized_wind_diagnostic(bool initial,
        GeneralizedWindDiagnosticFields& fields,
        HorizontalDiagnosticWorkspace& workspace,
        const GeneralizedWindDiagnosticOptions& options);

    void commit_generalized_recovered_wind(const GeneralizedWindDiagnosticFields& fields);

    void recover_generalized_horizontal_wind(bool initial,
        Real step_fraction,
        bool terrain,
        GeneralizedWindDiagnosticFields& fields,
        HorizontalDiagnosticWorkspace& workspace,
        const GeneralizedWindDiagnosticOptions& options);

    // Public enclosing function is required by NVHPC CUDA extended lambdas.
    void initialize_generalized_solver(int nz);
    void update_cartesian_sponge(Real step_fraction);
    void apply_implicit_w_sponge(Core::Field<1>::ViewType drag,
        Core::Field<3>* terrain_xi, Core::Field<3>* terrain_eta);

private:

    void fill_bounded_q2_potential_halos(Core::Field<2>& first, Core::Field<2>& second) const;
    void exchange_2d_solver_halos(Core::Field<2>& first, Core::Field<2>& second, int depth);
    void exchange_2d_solver_faces(Core::Field<2>& first, Core::Field<2>& second);

    void finalize_cartesian_wind();

    const Core::Grid& grid_;
    const Utils::ConfigurationManager& config_;
    const Core::Parameters& params_;
    Core::State& state_;
    WSolverMethod w_solver_method_;

    using DeepField = Core::Field<3, Kokkos::LayoutRight>;
    void exchange_w_solver_halos(DeepField& field, int depth);
    void exchange_w_solver_faces(DeepField& field);

    mutable DeepField YTEM_field_;
    mutable DeepField w_deep_field_;
    mutable DeepField W3DN_field_;

    mutable Core::Field<2> rhs_psi_field_;
    mutable Core::Field<2> rhs_chi_field_;
    mutable Core::Field<2> psi_out_field_;
    mutable Core::Field<2> chi_out_field_;
    mutable Core::Field<2> psi_tmp_field_;
    mutable Core::Field<2> chi_tmp_field_;

    Kokkos::View<VVM::Real**> tri_tmp_;

    struct CartesianSponge {
        Core::Field<1>::ViewType drag, scale, lower, diagonal, upper, pivot, normalized_upper;
        Real fraction = real(0);
    } cartesian_sponge_;

    Core::HaloExchanger& halo_exchanger_;

    HorizontalEllipticSolver horizontal_elliptic_solver_;
    HorizontalEllipticSolver::Options horizontal_elliptic_options_;

    std::unique_ptr<Core::Boundary::HorizontalBoundaryStencils> bounded_q2_stencils_;
    Kokkos::View<Operators::GeneralizedHorizontalWindReconstructionDeviceView>
        mapped_reconstruction_;
    std::unique_ptr<Core::Field<2>> mapped_top_correction_q1_, mapped_top_correction_q2_;
    std::unique_ptr<VerticalEllipticSolver> mapped_vertical_solver_;
    std::unique_ptr<Core::Field<1>> mapped_spacing_;
    std::unique_ptr<Core::Field<0>> mapped_prescribed_zonal_covariant_increment_;

    std::unique_ptr<Core::Field<3>> mapped_covariant_q1_wind_;
    std::unique_ptr<Core::Field<3>> mapped_covariant_q2_wind_;

    // Solver-private canonical representation of terrain-adjusted horizontal
    // vorticity.
    //
    // xi_topo / eta_topo remain physical/legacy State fields. These scratch
    // fields provide the representation consumed by the generalized horizontal
    // wind-recovery backend.
    std::unique_ptr<Core::Field<3>> mapped_terrain_xi_con_;
    std::unique_ptr<Core::Field<3>> mapped_terrain_eta_con_;

    std::unique_ptr<HorizontalWindTopologyConstraint> horizontal_wind_constraint_;
    std::unique_ptr<TopAngularMomentum> top_angular_momentum_;

    VVM::Real mapped_inverse_dz_ = VVM::real(0.0);
    VVM::Real mapped_psi_north_ = VVM::real(0.0);
    bool mapped_initialized_ = false;
    Real mapped_mean_nudging_tau_ = real(0.0);

    VVM::Real h_inv_C0_;

    Core::FieldRef<0> utopmn_ref_;
    Core::FieldRef<0> vtopmn_ref_;
    Core::FieldRef<0> utop_mean_tmp_ref_;
    Core::FieldRef<0> vtop_mean_tmp_ref_;
    Core::FieldRef<1> rhobar_ref_;
    Core::FieldRef<1> rhobar_up_ref_;
    Core::FieldRef<2> psi_ref_;
    Core::FieldRef<2> psinm1_ref_;
    Core::FieldRef<2> chi_ref_;
    Core::FieldRef<2> chinm1_ref_;
    Core::FieldRef<2> utop_ref_;
    Core::FieldRef<2> vtop_ref_;
    Core::FieldRef<3> u_ref_;
    Core::FieldRef<3> v_ref_;
    Core::FieldRef<3> w_ref_;

    Core::FieldRef<3> xi_con_ref_;
    Core::FieldRef<3> eta_con_ref_;
    Core::FieldRef<3> zeta_con_ref_;

    Core::FieldRef<3> xi_topo_ref_;
    Core::FieldRef<3> eta_topo_ref_;

    Core::FieldRef<3> W3DNM1_ref_;

    Core::FieldRef<3> u_topo_ref_;
    Core::FieldRef<3> v_topo_ref_;
    Core::FieldRef<3> w_topo_ref_;

    Core::FieldRef<3> ITYPEU_ref_;
    Core::FieldRef<3> ITYPEV_ref_;
    Core::FieldRef<3> ITYPEW_ref_;

    mutable std::vector<Core::Field<3>*> uv_fields_;

#if defined(ENABLE_NCCL)
    std::map<const VVM::Real*, cudaGraphExec_t> mapped_graphs_;
    bool solve_w_graph_created_ = false;
    cudaGraphExec_t solve_w_graph_exec_ = nullptr;

    bool relax_2d_graph_created_ = false;
    cudaGraphExec_t relax_2d_graph_exec_ = nullptr;
#endif

    void initialize_restart_history();
};

} // namespace Dynamics
} // namespace VVM

#endif // VVM_DYNAMICS_WIND_SOLVER_HPP
