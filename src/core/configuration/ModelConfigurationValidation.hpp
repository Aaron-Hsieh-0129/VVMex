#ifndef VVM_CORE_MODEL_CONFIGURATION_VALIDATION_HPP
#define VVM_CORE_MODEL_CONFIGURATION_VALIDATION_HPP

#include <stdexcept>

#include "core/grid/GridSpecification.hpp"
#include "core/configuration/RegularLatLonModelConfiguration.hpp"
#include "core/configuration/SpongeProfile.hpp"
#include "utils/ConfigurationManager.hpp"
#include "utils/NumericalConfigurationValidation.hpp"

namespace VVM {
namespace Core {

// Model-startup validation using the same configuration precedence as Grid.
//
// This adapter belongs in core because GridSpecification belongs in core.
// The existing value-level validator remains independent in vvm_utils.
//
// MPI must already be initialized. Kokkos initialization and Grid construction
// are not required.
inline void
validate_model_numerical_configuration(const Utils::ConfigurationManager& config,
    const int compute_ranks) {
    const GridSpecification specification = GridSpecification::from_config(config);
    const auto& horizontal = specification.horizontal;
    const auto& vertical = specification.vertical;

    if (is_rll_idealized(config)) {
        validate_rll_idealized(config, specification);
    }
    else if (config.get_value<bool>("dynamics.forcings.sponge_layer.enable", false)) {
        sponge_profile(config);
        const auto velocity = vertical_velocity_profile(config);
        if (velocity == VerticalVelocityProfile::ImplicitW ||
            velocity == VerticalVelocityProfile::ImplicitMomentum) {
            throw std::runtime_error("Implicit sponge options require a regular latitude-longitude grid.");
        }
    }
    if (horizontal.geometry.kind != Geometry::GeometryKind::Cartesian &&
        horizontal.topology.q1 != HorizontalEdgeTopology::Periodic) {
        throw std::runtime_error("Mapped horizontal execution currently requires periodic q1.");
    }

    const Utils::NumericalConfigurationValues values{horizontal.nx,
        horizontal.ny,
        vertical.nz,
        horizontal.n_halo_cells,
        static_cast<double>(horizontal.geometry.dq1),
        static_cast<double>(horizontal.geometry.dq2),
        static_cast<double>(vertical.dz),
        config.get_value<double>("simulation.dt_s"),
        config.get_value<double>("simulation.total_time_s"),
        config.get_value<double>("simulation.output_interval_s")};

    Utils::validate_numerical_configuration_values(values, compute_ranks);
}

} // namespace Core
} // namespace VVM

#endif // VVM_CORE_MODEL_CONFIGURATION_VALIDATION_HPP
