#pragma once
#include "core/boundary/BoundaryConditionManager.hpp"
#include "core/boundary/HorizontalBoundaryStencils.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "core/Parameters.hpp"
#include "core/state/State.hpp"

namespace VVM::Dynamics {
class DynamicalCore;

class ImplicitMomentumSponge {
public:
    ImplicitMomentumSponge(const Utils::ConfigurationManager& config,
        const Core::Grid& grid,
        const Core::Parameters& params,
        Core::HaloExchanger& halo,
        Core::State& state);
    void initialize();
    void apply(DynamicalCore& core, const Core::BoundaryConditionManager& bc, Real dt);

    // CUDA requires the enclosing function of an extended lambda to be public.
    template <int Component>
    void solve_column(Core::Field<3>& increment, Real dt);

private:
    const Core::Grid& grid_;
    const Core::Parameters& params_;
    Core::HaloExchanger& halo_;
    Core::State& state_;
    Core::Boundary::HorizontalBoundaryStencils boundary_;
    Core::Field<3> du_, dv_, dw_, alpha_, previous_w_;
    Core::Field<2> previous_psi_, previous_chi_;
    Real dt_, nub_, horizontal_cfl_, vertical_cfl_, radius_;
    bool horizontal_limit_, vertical_limit_, surface_;
};
} // namespace VVM::Dynamics
