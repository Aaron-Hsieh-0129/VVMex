#include "InitializationConfig.hpp"
#include <algorithm>
#include <stdexcept>

namespace VVM::Utils {
namespace {
using Json = nlohmann::json;
using Type = InitializationConfig::Type;

void require(bool ok, const std::string& message) {
    if (!ok) {
        throw std::invalid_argument("Initialization: " + message);
    }
}

bool is_dynamics_test(const std::string& name) {
    return name == "advection_u" || name == "advection_v" || name == "advection_w" ||
           name == "stretching" || name == "twisting";
}

InitializationConfig legacy(const Json& config, const Json& ic) {
    InitializationConfig result;
    const auto mode = config.value(Json::json_pointer("/simulation/idealized_test"), "none");
    if (is_dynamics_test(mode)) {
        result.dynamics_test = mode;
    }
    else {
        result.case_name = mode;
    }
    result.rll = mode == "rll_mountain" || mode == "barotropic_jet";
    result.netcdf_terrain = mode == "rll_mountain" &&
        ic.value(Json::json_pointer("/rll_mountain/terrain_source"), "analytic") == "netcdf";
    const auto format = ic.value("format", "");
    if (result.netcdf_terrain && format == "netcdf") {
        result.type = Type::Spatial;
    }
    else if (mode != "none" && !result.prescribed_winds() &&
             !(mode == "rll_mountain" && format == "txt" && ic.contains("source_file"))) {
        result.type = Type::Analytic;
    }
    return result;
}

void resolve_analytic(InitializationConfig& result, Json& ic) {
    const auto name = ic.value("case", "");
    result.case_name = name == "warm_bubble" ? "2dbubble" : name;
    const bool mapped = name == "barotropic_jet" || name == "rll_mountain";
    require(mapped || name == "gaussian_mountain" || result.case_name == "2dbubble" ||
                name == "3dbubble" || name == "topo",
        "unknown initial_conditions.case '" + name + "'");
    require(mapped == result.rll, "case '" + name + "' is incompatible with grid geometry");
    require(!mapped || (!ic.contains("source_file") && !ic.contains("surface_file")),
        "analytic RLL cases do not read external files");
    require(name != "gaussian_mountain" || ic.contains("source_file"),
        "gaussian_mountain requires a text profile in source_file");
    require(name != "gaussian_mountain" || !ic.contains("surface_file"),
        "gaussian_mountain generates its own terrain");
    const auto parameters = ic.value("parameters", Json::object());
    require(parameters.is_object(), "parameters must be an object");
    for (const auto& entry : parameters.items()) {
        const auto& key = entry.key();
        const bool jet = key == "case" || key == "jet_scale" || key == "perturbation_scale";
        const bool mountain = key == "height_m" || key == "half_width_m";
        require((mapped && jet) ||
                    (name == "rll_mountain" && (mountain || key == "center_latitude_deg" ||
                        key == "center_longitude_deg" || key == "zonal_flow" || key == "u0_m_s" ||
                        key == "jet_center_latitude_deg")) ||
                    (name == "gaussian_mountain" && (mountain || key == "center_x_m")) ||
                    (result.case_name == "2dbubble" &&
                        (key == "radius_m" || key == "temperature_anomaly_K")),
            "unsupported parameter '" + key + "' for " + name);
        if (result.case_name != "2dbubble") {
            ic[jet ? "barotropic_jet" : result.case_name][key] = entry.value();
        }
    }
    if (mapped && !ic["barotropic_jet"].contains("case")) {
        ic["barotropic_jet"]["case"] = 1;
    }
}

void resolve_reader(InitializationConfig& result, Json& config, const Json& ic) {
    const bool spatial = result.type == Type::Spatial;
    const auto path = ic.value(spatial ? "source_file" : "surface_file", "");
    const auto surface = config.value(Json::json_pointer("/physics/surface_process"), Json::object());
    const bool enabled = surface.value("enable", false);
    if (path.empty()) {
        require(result.type == Type::Analytic || result.flat,
            "profile requires surface_file to read topo, or explicit terrain=flat");
        require(!enabled, "surface physics requires a surface_file or spatial input");
        require(!ic.contains("variables_to_read") && !ic.contains("Tg_source"),
            "NetCDF field options require a file");
        return;
    }
    result.netcdf_terrain = !result.flat;
    auto& reader = config["netcdf_reader"];
    reader["source_file"] = path;
    const auto tg = ic.value("Tg_source", enabled ? "netcdf" : "atmosphere");
    require(tg == "netcdf" || tg == "atmosphere", "Tg_source must be netcdf or atmosphere");
    reader["Tg_source"] = tg;
    auto& fields = reader["variables_to_read"];
    result.automatic_fields = !ic.contains("variables_to_read");
    if (result.automatic_fields) {
        if (spatial) {
            fields["1d"] = {"thbar", "qvbar"};
            fields["3d"] = {"th", "qv", "u", "v", "w"};
        }
        auto& vars = fields["2d"];
        vars = Json::array();
        if (!result.flat) vars.push_back("topo");
        if (!result.rll && !config.value(Json::json_pointer("/grid/horizontal/geometry/fix_lonlat"),
                               config.value(Json::json_pointer("/grid/fix_lonlat"), false))) {
            vars.push_back("lon");
            vars.push_back("lat");
        }
        if (tg == "netcdf") vars.push_back("Tg");
        if (enabled) vars.push_back("sea_land_ice_mask");
        const bool land = enabled && surface.value("land_scheme", "none") == "noahlsm";
        if (land || config.value(Json::json_pointer("/physics/rrtmgp/enable_rrtmgp"), false)) {
            vars.push_back("albedo");
        }
        if (land) {
            for (const char* name : {"vegtype", "soiltype", "slopetype", "gvf", "lai", "shdmax",
                     "shdmin", "sm1", "sm2", "sm3", "sm4", "sl1", "sl2", "sl3", "sl4"}) {
                vars.push_back(name);
            }
        }
    }
    else {
        fields = ic.at("variables_to_read");
        require(fields.is_object(), "variables_to_read must be an object");
        for (const auto& group : fields.items()) {
            require((group.key() == "1d" || group.key() == "2d" || group.key() == "3d") &&
                        group.value().is_array() &&
                        std::all_of(group.value().begin(), group.value().end(),
                            [](const Json& name) { return name.is_string(); }),
                "expected a list of field names in variables_to_read." + group.key());
        }
        const auto vars = fields.value("2d", Json::array());
        const auto has = [&](const char* field) {
            return std::find(vars.begin(), vars.end(), field) != vars.end();
        };
        require(has("topo") == !result.flat, "topo selection disagrees with terrain");
        require(tg != "netcdf" || has("Tg"), "Tg_source=netcdf requires Tg in the 2d list");
    }
}
} // namespace

InitializationConfig InitializationConfig::resolve(Json& config) {
    const auto test = config.value(Json::json_pointer("/dynamics/test"), "none");
    if (!config.contains(Json::json_pointer("/initial_conditions/type"))) {
        require(test == "none", "dynamics.test requires initial_conditions.type");
        return legacy(config, config.value("initial_conditions", Json::object()));
    }
    auto& ic = config["initial_conditions"];
    require(!config.contains(Json::json_pointer("/simulation/idealized_test")) &&
                !config.contains("netcdf_reader") && !ic.contains("format") &&
                !ic.contains("rll_mountain") && !ic.contains("barotropic_jet") &&
                !ic.contains("gaussian_mountain") && !ic.contains("2dbubble"),
        "do not combine initial_conditions.type with legacy initialization keys");
    InitializationConfig result;
    result.typed = true;
    const auto geometry = config.value(Json::json_pointer("/grid/horizontal/geometry/kind"), "cartesian");
    result.rll = geometry == "regular_latlon";
    const auto type = ic.at("type").get<std::string>();
    require(type == "spatial" || type == "profile" || type == "analytic",
        "type must be spatial, profile or analytic");
    require(type == "analytic" || (!ic.contains("case") && !ic.contains("parameters")),
        "case and parameters require type=analytic");
    require(test == "none" || (is_dynamics_test(test) && type == "profile" && geometry == "cartesian"),
        "dynamics.test requires a Cartesian profile and a supported prescribed flow");
    result.dynamics_test = test;
    for (const char* key : {"source_file", "surface_file"}) {
        if (ic.contains(key)) {
            require(!ic.at(key).get<std::string>().empty(), std::string("empty ") + key);
        }
    }
    require(type == "analytic" || ic.contains("source_file"), "missing source_file");
    require(!ic.contains("terrain_file") && !ic.contains("terrain_source"),
        "read topo from the surface fields or set terrain=flat");
    const auto terrain = ic.value("terrain", "file");
    require(terrain == "file" || terrain == "flat", "terrain must be file or flat");
    result.flat = terrain == "flat";
    if (type == "analytic") {
        result.type = Type::Analytic;
        require(geometry == "cartesian" || result.rll, "unsupported analytic grid geometry");
        require(!ic.contains("terrain") || ic.contains("surface_file"),
            "analytic terrain is determined by the case");
        resolve_analytic(result, ic);
    }
    else if (type == "spatial") {
        result.type = Type::Spatial;
        require(result.rll, "spatial initialization requires regular_latlon");
        require(!ic.contains("surface_file"), "spatial uses one file for atmosphere and surface");
        ic["format"] = "netcdf";
    }
    else if (result.rll) {
        ic["barotropic_jet"] = {{"case", 1}, {"jet_scale", 0.}, {"perturbation_scale", 0.}};
        ic["rll_mountain"] = {{"zonal_flow", true}, {"u0_m_s", 0.}};
    }
    if (type != "spatial" && ic.contains("source_file")) {
        ic["format"] = "txt";
    }
    resolve_reader(result, config, ic);
    return result;
}
} // namespace VVM::Utils
