#ifndef VVM_DYNAMICS_SOLVERS_HORIZONTAL_ELLIPTIC_SOLVER_HPP
#define VVM_DYNAMICS_SOLVERS_HORIZONTAL_ELLIPTIC_SOLVER_HPP

#include <memory>

#include "core/state/Field.hpp"
#include "core/grid/Grid.hpp"
#include "core/boundary/HorizontalBoundaryStencils.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "dynamics/operators/HorizontalLaplaceBeltrami.hpp"
#include "dynamics/operators/GeneralizedHorizontalElliptic.hpp"

namespace VVM {
namespace Dynamics {

struct HorizontalPcgWorkspace;

// Horizontal potential solvers for
//
//     LaplaceBeltrami(solution) = right_hand_side.
//
// Shifted Jacobi preserves the fixed-sweep regression path. PCG projects
// singular problems to zero area-weighted mean and checks the true residual.
class HorizontalEllipticSolver {
public:
    enum class Method { Jacobi, PCG };

    struct Options {
        int iterations = 0;
        VVM::Real diagonal_shift = VVM::real(0.0);

        bool refresh_initial_halos = true;
        // Dirichlet values for psi on bounded q2 edges.
        //
        // q2_minus: lower computational-q2 edge
        // q2_plus : upper computational-q2 edge
        VVM::Real psi_q2_minus = VVM::real(0.0);
        VVM::Real psi_q2_plus = VVM::real(0.0);

        Method method = Method::Jacobi;
        double relative_tolerance = sizeof(Real) == sizeof(double) ? 1e-8 : 1e-4;
        bool multigrid = false;
        bool cuda_graph_multigrid = false;
        bool cuda_graph_pcg = false;
    };

    HorizontalEllipticSolver(const Core::Grid& grid, Core::HaloExchanger& halo_exchanger);

    void make_extrapolated_guess(
        const Core::Field<2>& current, const Core::Field<2>& previous, Core::Field<2>& guess) const;

    // Solve LaplaceBeltrami(solution) = right_hand_side at T points.
    // The caller supplies the physical right-hand side. The solver internally
    // uses the equivalent Jacobian-weighted equation.
    void solve_at_t(
        const Core::Field<2>& right_hand_side, Core::Field<2>& solution, const Options& options);

    // Solve LaplaceBeltrami(solution) = right_hand_side at Z points.
    // This is the streamfunction placement used for psi.
    void solve_at_z(
        const Core::Field<2>& right_hand_side, Core::Field<2>& solution, const Options& options);

    // Solve the Z-point streamfunction and T-point velocity potential together.
    // Both methods share a batched halo exchange per iteration.
    void solve_at_z_and_t(const Core::Field<2>& right_hand_side_at_z,
        Core::Field<2>& solution_at_z,
        const Core::Field<2>& right_hand_side_at_t,
        Core::Field<2>& solution_at_t,
        const Options& options);

    // Generalized paired solve for a periodic-q1 / bounded-q2 free-slip domain.
    //
    // Psi uses prescribed Dirichlet values on the q2 wall faces, while chi uses
    // homogeneous Neumann conditions on the centered q2 rows.
    //
    // This routine owns only the elliptic/topological boundary treatment. It does
    // not select or evolve harmonic circulation and contains no RLL metric
    // assumptions.
    //
    // Cartesian keeps its existing exact-regression path and does not use this
    // generalized specialization.
    void solve_bounded_q2_free_slip_at_z_and_t(const Core::Field<2>& right_hand_side_at_z,
        Core::Field<2>& solution_at_z,
        const Core::Field<2>& right_hand_side_at_t,
        Core::Field<2>& solution_at_t,
        const Options& options);

private:
    std::shared_ptr<HorizontalPcgWorkspace> pcg_;
    void solve_pcg(const Core::Field<2>* rhs_z,
        Core::Field<2>* z,
        const Core::Field<2>* rhs_t,
        Core::Field<2>* t,
        const Options& options,
        bool free_slip = false);

    void validate_field_extents(const Core::Field<2>& field, const char* role) const;
    void validate_solve_arguments(const Core::Field<2>& right_hand_side,
        const Core::Field<2>& solution,
        const Options& options) const;
    void refresh_solution_halos(Core::Field<2>& field);
    void refresh_solution_halos(Core::Field<2>& first, Core::Field<2>& second);

    const Core::Grid& grid_;
    Core::HaloExchanger& halo_exchanger_;
    Operators::HorizontalLaplaceBeltramiDeviceView laplace_beltrami_;
    Core::Field<2> scratch_at_z_;
    Core::Field<2> scratch_at_t_;

    Kokkos::View<Operators::GeneralizedHorizontalEllipticDeviceView> generalized_;

    std::unique_ptr<Core::Boundary::HorizontalBoundaryStencils> bounded_q2_stencils_;

    void prepare_generalized_execution() const;

    void relax_generalized_single(bool at_z,
        const Core::Field<2>& right_hand_side,
        const Core::Field<2>& previous,
        Core::Field<2>& current,
        const Options& options) const;

    void relax_generalized_pair(const Core::Field<2>& right_hand_side_at_z,
        const Core::Field<2>& previous_at_z,
        Core::Field<2>& current_at_z,
        const Core::Field<2>& right_hand_side_at_t,
        const Core::Field<2>& previous_at_t,
        Core::Field<2>& current_at_t,
        const Options& options,
        bool constrain_q2_plus_wall = false) const;
};

} // namespace Dynamics
} // namespace VVM

#endif // VVM_DYNAMICS_SOLVERS_HORIZONTAL_ELLIPTIC_SOLVER_HPP
