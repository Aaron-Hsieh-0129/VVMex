#ifndef VVM_CORE_REGULAR_LAT_LON_MODEL_CONFIGURATION_HPP
#define VVM_CORE_REGULAR_LAT_LON_MODEL_CONFIGURATION_HPP

#include "core/configuration/SpongeProfile.hpp"
#include "core/grid/GridSpecification.hpp"
#include "utils/ConfigurationManager.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace VVM::Core {
inline bool
is_barotropic_jet_rll(const Utils::ConfigurationManager& config) {
    return config.get_value<std::string>("simulation.idealized_test", "none") ==
           "barotropic_jet";
}

inline bool
is_rll_mountain(const Utils::ConfigurationManager& config) {
    return config.get_value<std::string>("simulation.idealized_test", "none") == "rll_mountain";
}

inline bool
is_rll_idealized(const Utils::ConfigurationManager& config) {
    return is_barotropic_jet_rll(config) || is_rll_mountain(config);
}

inline bool
is_rll_spatial_terrain(const Utils::ConfigurationManager& config) {
    return is_rll_mountain(config) &&
           config.get_value<std::string>("initial_conditions.rll_mountain.terrain_source",
               "analytic") == "netcdf";
}

inline bool
is_rll_spatial_atmosphere(const Utils::ConfigurationManager& config) {
    return is_rll_spatial_terrain(config) &&
           config.get_value<std::string>("initial_conditions.format", "") == "netcdf";
}

inline bool
is_rll_profile_atmosphere(const Utils::ConfigurationManager& config) {
    return is_rll_mountain(config) && config.has_key("initial_conditions.source_file") &&
           config.get_value<std::string>("initial_conditions.format", "") == "txt";
}

inline bool
valid_rll_terrain_index(double level, int halo, int total_nz) {
    // Same index convention as Cartesian input: zero means flat; nonzero
    // values are absolute vertical indices, not elevations in metres.
    return std::isfinite(level) && level >= 0. && level == std::floor(level) &&
           (level == 0. || level >= halo - 1) && level <= total_nz - 2 * halo - 3;
}

// Limited channel and explicitly experimental periodic mountain configurations.
// A profile-backed moist rll_mountain may
// couple radiation/surface/turbulence/P3 and grid-index spatial terrain;
// horizontal Cartesian forcing remain unsupported.
inline void
validate_rll_idealized(const Utils::ConfigurationManager& config,
    const GridSpecification& specification) {
    const auto& h = specification.horizontal;
    const auto& v = specification.vertical;
    const bool spatial = is_rll_spatial_atmosphere(config);
    const bool profile_atmosphere = is_rll_profile_atmosphere(config) || spatial;
    if (spatial) {
        if (h.topology.q2 != HorizontalEdgeTopology::Bounded ||
            config.has_key("initial_conditions.source_file")) {
            throw std::runtime_error("3D RLL initialization requires bounded latitude and only "
                                     "netcdf_reader.source_file.");
        }
        const auto require_fields = [&](const char* key, std::initializer_list<const char*> names) {
            const auto fields = config.get_value<nlohmann::json>(key, nlohmann::json::array());
            for (const char* name : names) {
                if (std::find(fields.begin(), fields.end(), name) == fields.end()) {
                    throw std::runtime_error(std::string("Missing RLL field in ") + key + ": " + name);
                }
            }
        };
        require_fields("netcdf_reader.variables_to_read.1d", {"thbar", "qvbar"});
        require_fields("netcdf_reader.variables_to_read.3d", {"th", "qv", "u", "v", "w"});
    }
    if (!is_rll_idealized(config) || h.geometry.kind != Geometry::GeometryKind::RegularLatLon ||
        h.topology.q1 != HorizontalEdgeTopology::Periodic ||
        (h.topology.q2 == HorizontalEdgeTopology::Periodic &&
            (!is_rll_mountain(config) || !h.geometry.regular_lat_lon.periodic_latitude)) ||
        h.n_halo_cells < 2 || h.nx < 8 || h.ny < 4 || v.nz < 3 ||
        !(v.uses_uniform_analytic_coordinate() ||
            (profile_atmosphere && is_rll_spatial_terrain(config) &&
                v.uses_default_stretching()))) {
        throw std::runtime_error("Full-model RLL requires a supported barotropic jet or mountain "
                                 "configuration with uniform levels or a profile-backed spatial "
                                 "mountain with default stretching, and periodic longitude.");
    }
    if (h.topology.q2 == HorizontalEdgeTopology::Periodic &&
        (!config.get_value<bool>("initial_conditions.rll_mountain.zonal_flow", false) ||
            config.get_value<double>("initial_conditions.barotropic_jet.perturbation_scale", 1.) != 0.)) {
        throw std::runtime_error("Experimental periodic RLL requires the zonal mountain "
                                 "initializer without jet perturbations.");
    }
    const auto terrain_source =
        config.get_value<std::string>("initial_conditions.rll_mountain.terrain_source", "analytic");
    if (terrain_source != "analytic" && terrain_source != "netcdf") {
        throw std::runtime_error("RLL terrain_source must be analytic or netcdf.");
    }
    if (is_rll_mountain(config) && !is_rll_spatial_terrain(config)) {
        const double height = config.get_value<double>("initial_conditions.rll_mountain.height_m");
        const double width =
            config.get_value<double>("initial_conditions.rll_mountain.half_width_m");
        const double south = h.geometry.regular_lat_lon.latitude_south_edge;
        const double north = south + h.geometry.dq2 * h.ny;
        const double center =
            config.get_value<double>("initial_conditions.rll_mountain.center_latitude_deg",
                (south + north) * 90. / std::acos(-1.)) *
            std::acos(-1.) / 180.;
        const double half_band =
            h.geometry.regular_lat_lon.radius * std::min(center - south, north - center);
        if (v.nz < 8 || !std::isfinite(height) || height < 0. ||
            height > (v.nz - h.n_halo_cells - 3) * v.dz || !std::isfinite(center) ||
            !std::isfinite(width) || width <= 0. || 3. * width >= half_band) {
            throw std::runtime_error(
                "RLL mountain requires nz >= 8, finite nonnegative height below the lid, and "
                "positive width with 3 widths inside the latitude walls.");
        }
    }
    else if (!is_rll_mountain(config) && config.has_key("initial_conditions.rll_mountain")) {
        throw std::runtime_error("Mountain terrain requires simulation.idealized_test = "
                                 "rll_mountain; the barotropic jet case remains flat.");
    }
    if (is_rll_spatial_terrain(config)) {
        const auto fields = config.get_value<nlohmann::json>("netcdf_reader.variables_to_read.2d",
            nlohmann::json::array());
        bool has_topo = false;
        for (const auto& name : fields) {
            has_topo = has_topo || name == "topo";
        }
        if (!profile_atmosphere || v.nz < 8 ||
            config.get_value<std::string>("netcdf_reader.source_file", "").empty() || !has_topo) {
            throw std::runtime_error(
                "RLL NetCDF terrain requires a profile-backed atmosphere, nz >= 8, a spatial "
                "source_file and topo in variables_to_read.2d.");
        }
        if (config.get_value<bool>("initial_conditions.reapply_spatial_initial_conditions",
                false)) {
            throw std::runtime_error(
                "RLL NetCDF terrain cannot be reapplied after terrain masks are initialized.");
        }
    }
    if (!profile_atmosphere &&
        (config.get_value<bool>("physics.rrtmgp.enable_rrtmgp", false) ||
            config.get_value<bool>("dynamics.forcings.sponge_layer.enable", false))) {
        throw std::runtime_error(
            "RLL radiation and sponge require a profile-backed moist mountain atmosphere.");
    }
    const auto velocity = vertical_velocity_profile(config);
    if (velocity == VerticalVelocityProfile::ImplicitW && !spatial) {
        throw std::runtime_error("Implicit w sponge requires a spatial RLL atmosphere.");
    }
    if (velocity == VerticalVelocityProfile::ImplicitMomentum) {
        const double nub = config.get_value<double>("dynamics.forcings.sponge_layer.nub", 0.6);
        if (!(nub >= 0. && nub < 1.)) {
            throw std::runtime_error("Implicit momentum sponge requires 0 <= nub < 1.");
        }
    }
    else if (config.get_value<bool>("dynamics.forcings.sponge_layer.enable", false)) {
        const double base =
            config.get_value<double>("dynamics.forcings.sponge_layer.sponge_layer_base", -1.);
        const double timescale =
            config.get_value<double>("dynamics.forcings.sponge_layer.inv_CRAD", 60.);
        const double base_timescale = sponge_profile(config) == SpongeProfile::Exponential
            ? config.get_value<double>("dynamics.forcings.sponge_layer.base_timescale_s", 1800.)
            : timescale;
        // Stretched-grid physical bounds are checked against initialized heights
        // by SpongeLayer; nz * dz is a computational-coordinate height.
        if (!std::isfinite(base) || base <= v.dz ||
            (v.uses_uniform_analytic_coordinate() && base >= (v.nz - 1.5) * v.dz) ||
            !std::isfinite(timescale) || timescale <= 0. ||
            !std::isfinite(base_timescale) || base_timescale <= 0.) {
            throw std::runtime_error(
                "RLL sponge requires a positive timescale and a base inside the atmosphere.");
        }
    }
    // RandomForcing perturbs potential temperature using global cell indices and
    // physical height; it does not require Cartesian horizontal coordinates.
    // Keep dry prescribed barotropic jet states restricted to their analytic perturbations.
    if (!profile_atmosphere &&
        config.get_value<bool>("dynamics.forcings.random_perturbation.enable", false)) {
        throw std::runtime_error(
            "RLL random perturbation requires a profile-backed moist mountain atmosphere.");
    }
    for (const char* key :
        {"dynamics.forcings.areamn.enable", "dynamics.forcings.lateral_boundary_nudging.enable"}) {
        if (config.get_value<bool>(key, false)) {
            throw std::runtime_error(std::string("Unsupported RLL option: ") + key);
        }
    }

    if ((!profile_atmosphere && (config.has_key("netcdf_reader.source_file") ||
                                    config.has_key("initial_conditions.source_file"))) ||
        config.has_key("dynamics.tracers")) {
        throw std::runtime_error("The RLL barotropic jet uses analytic initial conditions; external input and "
                                 "tracers are not enabled.");
    }
    if (profile_atmosphere && config.has_key("netcdf_reader.variables_to_read")) {
        const auto input = config.get_value<nlohmann::json>("netcdf_reader.variables_to_read");
        for (const auto& group : input.items()) {
            if (spatial && (group.key() == "1d" || group.key() == "3d")) {
                continue;
            }
            if (group.key() != "2d") {
                throw std::runtime_error(
                    "RLL spatial input currently supports surface fields only.");
            }
            for (const auto& name : group.value()) {
                if ((name == "topo" && !is_rll_spatial_terrain(config)) || name == "lon" ||
                    name == "lat") {
                    throw std::runtime_error("RLL mountain terrain and coordinates must remain "
                                             "analytic; exclude topo/lon/lat from spatial input.");
                }
            }
        }
    }
    const auto engine = config.get_value<std::string>("output.engine", "HDF5");
    // The shared HDF5/SST writer exports geometry-derived RLL coordinates.
    const bool supported_engine = engine == "HDF5" ||
                                  (is_rll_mountain(config) && engine == "BP5") ||
                                  (profile_atmosphere && engine == "SST");
    if (!supported_engine) {
        throw std::runtime_error(
            "Unsupported RLL output engine: " + engine +
            ". Use HDF5, BP5 for rll_mountain, or SST for a profile-backed moist rll_mountain.");
    }
    if (h.fix_lonlat) {
        throw std::runtime_error(
            "RLL requires geometry-derived geographic coordinates (fix_lonlat=false).");
    }
    const int experiment = spatial ? 1 : config.get_value<int>("initial_conditions.barotropic_jet.case");
    if (experiment != 1 && experiment != 2) {
        throw std::runtime_error("Barotropic jet case must be 1 or 2.");
    }
    for (const char* key : {"initial_conditions.barotropic_jet.jet_scale",
             "initial_conditions.barotropic_jet.perturbation_scale"}) {
        const double scale = config.get_value<double>(key, 1.0);
        if (!std::isfinite(scale) || (scale != 0.0 && scale != 1.0)) {
            throw std::runtime_error("RLL barotropic jet amplitudes must select the prescribed state (1) or "
                                     "its diagnostic removal (0).");
        }
    }
    if (config.get_value<std::string>("dynamics.solver.w_solver_method") != "tridiagonal" ||
        config.get_value<int>("dynamics.solver.iteration") <= 0 ||
        config.get_value<int>("dynamics.solver.initial_iterations") <= 0 ||
        config.get_value<int>("dynamics.solver.vertical_iterations") <= 0) {
        throw std::runtime_error("RLL requires positive fixed solver iteration counts and the "
                                 "original vertical line solver.");
    }
    const auto variables = config.get_value<nlohmann::json>("dynamics.prognostic_variables");
    if (profile_atmosphere) {
        for (const char* scalar : {"th", "qv"}) {
            if (!variables.contains(scalar) || !variables.at(scalar).contains("tendency_terms") ||
                !variables.at(scalar).at("tendency_terms").contains("advection") ||
                !variables.at(scalar).at("tendency_terms").at("advection").value("enable", true)) {
                throw std::runtime_error(
                    "A profile-backed RLL atmosphere requires th and qv advection.");
            }
        }
    }
    if (is_rll_mountain(config)) {
        const double omega = config.get_value<double>("constants.OMEGA", 0.);
        if (!std::isfinite(omega)) {
            throw std::runtime_error("RLL mountain OMEGA must be finite.");
        }
        for (const char* name : {"xi", "eta", "zeta"}) {
            const std::string key =
                std::string("dynamics.prognostic_variables.") + name + ".tendency_terms.coriolis";
            const bool enabled =
                config.has_key(key) && config.get_value<bool>(key + ".enable", true);
            if (omega != 0. && !enabled) {
                throw std::runtime_error(
                    "Rotating RLL mountain requires Coriolis for all three vorticity components.");
            }
        }
    }
    for (const char* name : {"xi", "eta", "zeta"}) {
        if (!variables.contains(name) || !variables.at(name).contains("tendency_terms")) {
            throw std::runtime_error(
                "RLL idealized configuration requires all three vorticity variables and their shared tendencies.");
        }
        const auto& terms = variables.at(name).at("tendency_terms");
        for (const char* term : {"advection", "stretching", "twisting"}) {
            if (!terms.contains(term) || !terms.at(term).value("enable", true)) {
                throw std::runtime_error("RLL idealized configuration requires enabled advection, stretching and "
                                         "twisting for every vorticity variable.");
            }
        }
    }

    const bool p3_enabled = config.get_value<bool>("physics.p3.enable_p3", false);

    const auto is_vorticity_variable = [](const std::string& name) {
        return name == "xi" || name == "eta" || name == "zeta";
    };

    const auto is_p3_thermodynamic_variable = [](const std::string& name) {
        return name == "th" || name == "qv" || name == "qc" || name == "qr" || name == "qi" ||
               name == "qm" || name == "nc" || name == "nr" || name == "ni" || name == "bm";
    };

    for (const auto& variable : variables.items()) {
        const std::string& name = variable.key();

        const bool is_vorticity = is_vorticity_variable(name);

        const bool is_thermodynamic_scalar =
            (p3_enabled && is_p3_thermodynamic_variable(name)) ||
            (profile_atmosphere && (name == "th" || name == "qv"));

        if (!is_vorticity && !is_thermodynamic_scalar) {
            throw std::runtime_error("Unsupported RLL prognostic variable: " + name);
        }

        if (!variable.value().contains("tendency_terms")) {
            throw std::runtime_error(
                "RLL prognostic variable '" + name + "' requires tendency_terms.");
        }

        const auto& terms = variable.value().at("tendency_terms");

        // ---------------------------------------------------------------------
        // Thermodynamic variables (th/qv do not require P3)
        //
        // RLL currently supports these as transported scalars. Keep this
        // deliberately narrow: advection only, using the validated RLL Takacs
        // scalar operator and the existing AB2 temporal integration.
        // ---------------------------------------------------------------------
        if (is_thermodynamic_scalar) {
            for (const auto& term : terms.items()) {
                if (!term.value().value("enable", true)) {
                    continue;
                }

                if (term.key() != "advection") {
                    throw std::runtime_error("RLL P3 thermodynamic variable '" + name +
                                             "' currently supports advection only.");
                }

                if (term.value().value("spatial_scheme", std::string("")) != "Takacs" ||
                    term.value().value("temporal_scheme", std::string("")) != "AdamsBashforth2") {

                    throw std::runtime_error("RLL P3 scalar transport requires "
                                             "Takacs spatial transport and AdamsBashforth2.");
                }
            }

            continue;
        }

        // ---------------------------------------------------------------------
        // Shared RLL vorticity validation
        // ---------------------------------------------------------------------
        for (const auto& term : terms.items()) {
            if (!term.value().value("enable", true)) {
                continue;
            }

            if (term.key() != "advection" && term.key() != "stretching" &&
                term.key() != "twisting" &&
                !(is_rll_mountain(config) && term.key() == "coriolis") &&
                !(profile_atmosphere && (name == "xi" || name == "eta") &&
                    term.key() == "buoyancy")) {

                throw std::runtime_error("RLL vorticity currently supports "
                                         "advection, stretching and twisting"
                                         " (plus Coriolis for the RLL mountain case).");
            }

            const auto temporal = term.value().value("temporal_scheme", std::string(""));
            const bool forward_buoyancy = profile_atmosphere && term.key() == "buoyancy" &&
                                          (name == "xi" || name == "eta") &&
                                          temporal == "ForwardEuler";
            if (term.value().value("spatial_scheme", std::string("")) != "Takacs" ||
                (temporal != "AdamsBashforth2" && !forward_buoyancy)) {

                throw std::runtime_error(
                    "RLL vorticity requires Takacs transport "
                    "and AdamsBashforth2 (profile buoyancy may use ForwardEuler).");
            }
        }
    }
}
} // namespace VVM::Core
#endif
