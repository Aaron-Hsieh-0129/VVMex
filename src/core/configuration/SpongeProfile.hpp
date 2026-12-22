#pragma once

#include "utils/ConfigurationManager.hpp"
#include <cmath>
#include <stdexcept>
#include <string>

namespace VVM::Core {

enum class SpongeProfile { Linear, Exponential };

inline SpongeProfile
sponge_profile(const Utils::ConfigurationManager& config) {
    const auto profile =
        config.get_value<std::string>("dynamics.forcings.sponge_layer.profile", "linear");
    if (profile == "linear") {
        return SpongeProfile::Linear;
    }
    if (profile == "exponential") {
        return SpongeProfile::Exponential;
    }
    throw std::runtime_error(
        "dynamics.forcings.sponge_layer.profile must be 'linear' or 'exponential', got '" +
        profile + "'.");
}

enum class VerticalVelocityProfile { None, SinSquared, ExplicitW, ImplicitW, ImplicitMomentum };

inline VerticalVelocityProfile
vertical_velocity_profile(const Utils::ConfigurationManager& config) {
    using Profile = VerticalVelocityProfile;
    if (!config.get_value<bool>("dynamics.forcings.sponge_layer.enable", false)) {
        return Profile::None;
    }
    const auto name = config.get_value<std::string>(
        "dynamics.forcings.sponge_layer.vertical_velocity_profile", "none");
    if (name == "implicit_w" || name == "gsam_w_implicit") {
        const auto key = "dynamics.forcings.sponge_layer.vertical_velocity_rate_s_inv";
        if (config.has_key(key)) {
            const double rate = config.get_value<double>(key);
            if (!std::isfinite(rate) || rate <= 0.) {
                throw std::runtime_error("vertical_velocity_rate_s_inv must be finite and positive.");
            }
        }
        return Profile::ImplicitW;
    }
    if (name == "none") return Profile::None;
    if (name == "sin_squared") return Profile::SinSquared;
    // Retain the original experimental input names for archived configurations.
    if (name == "explicit_w" || name == "gsam") return Profile::ExplicitW;
    if (name == "implicit_momentum" || name == "gsam_implicit") return Profile::ImplicitMomentum;
    throw std::runtime_error("Unknown sponge_layer.vertical_velocity_profile '" + name + "'.");
}

inline bool
uses_implicit_momentum_sponge(const Utils::ConfigurationManager& config) {
    return vertical_velocity_profile(config) == VerticalVelocityProfile::ImplicitMomentum;
}

} // namespace VVM::Core
