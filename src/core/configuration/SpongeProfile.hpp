#pragma once

#include "utils/ConfigurationManager.hpp"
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

} // namespace VVM::Core
