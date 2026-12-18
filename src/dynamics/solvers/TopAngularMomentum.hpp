#pragma once

#include <optional>

#include "core/state/State.hpp"

namespace VVM::Dynamics {

// One harmonic degree of freedom on a longitude-periodic spherical channel.
// At a fixed level the planetary contribution to the integral is constant.
// Predict the relative part, but transport absolute angular momentum.
class TopAngularMomentum {
public:
    TopAngularMomentum(const Core::Grid& grid, const Utils::ConfigurationManager& config);

    // Called once per time step with the old winds, before W is overwritten.
    void predict(Core::State& state, const Core::Field<1>& thickness,
        Core::ScalarView dt, bool coriolis, bool turbulence);

    // A diagnostic-only wind solve preserves incoming momentum without advancing.
    void correct(Core::State& state, Core::Field<3>& covariant_u);
    void restart();

private:
    const Core::Grid& grid_;
    Core::Field<2> budget_;
    Core::Field<2> previous_flux_;
    Core::ScalarView correction_{"top angular momentum correction"};
    Real omega_;
    Real drag_ = real(0);
    std::optional<Real> sponge_reference_;
    bool have_history_ = false;
    bool pending_ = false;
};

} // namespace VVM::Dynamics
