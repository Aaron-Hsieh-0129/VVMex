#include "utils/InitializationConfig.hpp"
#include <cstdio>
#include <stdexcept>

using Init = VVM::Utils::InitializationConfig;
using Json = nlohmann::json;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void reject(Json config) {
    try {
        Init::resolve(config);
    }
    catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted invalid initialization: " + config.dump());
}

void run() {
    Json legacy = {{"simulation", {{"idealized_test", "rll_mountain"}}},
        {"initial_conditions", {{"format", "netcdf"}, {"rll_mountain", {{"terrain_source", "netcdf"}}}}}};
    const auto original = legacy;
    auto init = Init::resolve(legacy);
    check(legacy == original && init.rll && init.type == Init::Type::Spatial &&
          init.netcdf_terrain && !init.automatic_fields, "legacy spatial changed");

    Json spatial;
    spatial["grid"]["horizontal"]["geometry"]["kind"] = "regular_latlon";
    spatial["initial_conditions"] = {{"type", "spatial"}, {"source_file", "era.nc"}};
    Json cfg = spatial;
    init = Init::resolve(cfg);
    const auto& reader = cfg.at("netcdf_reader");
    check(init.type == Init::Type::Spatial && init.rll && init.netcdf_terrain &&
          init.automatic_fields && !init.prescribed_winds() && reader["source_file"] == "era.nc",
        "spatial resolution");
    check(reader["variables_to_read"]["2d"] == Json::array({"topo"}) &&
          reader["variables_to_read"]["3d"] == Json::array({"th", "qv", "u", "v", "w"}),
        "core spatial fields");
    cfg = spatial;
    cfg["initial_conditions"]["terrain"] = "flat";
    check(Init::resolve(cfg).flat && cfg["netcdf_reader"]["variables_to_read"]["2d"].empty(),
        "explicit flat terrain");
    cfg = spatial;
    cfg["initial_conditions"]["surface_file"] = "second.nc";
    reject(cfg);
    cfg = spatial;
    cfg["initial_conditions"]["terrain_file"] = "ignored.nc";
    reject(cfg);
    cfg = spatial;
    cfg["simulation"]["idealized_test"] = "none";
    reject(cfg);
    cfg = spatial;
    cfg["netcdf_reader"]["source_file"] = "second.nc";
    reject(cfg);
    cfg = spatial;
    cfg.erase("grid");
    reject(cfg);
    cfg = spatial;
    cfg["initial_conditions"]["variables_to_read"] = {{"2d", {"Tg"}}};
    reject(cfg);

    const Json profile = {{"type", "profile"}, {"source_file", "snd.txt"}, {"surface_file", "s.nc"}};
    cfg = spatial;
    cfg["initial_conditions"] = profile;
    init = Init::resolve(cfg);
    check(init.rll && init.type == Init::Type::Profile && init.netcdf_terrain &&
          cfg["initial_conditions"]["rll_mountain"]["u0_m_s"] == 0. &&
          cfg["netcdf_reader"]["source_file"] == "s.nc", "RLL profile");
    for (const char* name : {"advection_u", "advection_v", "advection_w", "stretching", "twisting"}) {
        cfg = {{"initial_conditions", profile}, {"dynamics", {{"test", name}}}};
        const auto flow = Init::resolve(cfg);
        Json old = {{"simulation", {{"idealized_test", name}}}};
        check(flow.prescribed_winds() && flow.dynamics_test == Init::resolve(old).dynamics_test,
            "prescribed wind mismatch");
    }
    cfg = {{"initial_conditions", profile}};
    cfg["initial_conditions"].erase("surface_file");
    reject(cfg);
    cfg["initial_conditions"]["terrain"] = "flat";
    check(!Init::resolve(cfg).prescribed_winds(), "ordinary profile suppressed solver");
    cfg = {{"initial_conditions", {{"type", "profile"}, {"source_file", "snd.txt"},
              {"terrain", "flat"}}}, {"physics", {{"surface_process", {{"enable", true}}}}}};
    reject(cfg);
    cfg = spatial;
    cfg["initial_conditions"] = {{"type", "analytic"}, {"case", "barotropic_jet"},
        {"parameters", {{"jet_scale", 0}}}};
    check(Init::resolve(cfg).case_name == "barotropic_jet" &&
          cfg["initial_conditions"]["barotropic_jet"]["case"] == 1, "jet defaults");
    cfg = {{"initial_conditions", {{"type", "analytic"}, {"case", "gaussian_mountain"},
        {"source_file", "profile.txt"}, {"parameters", {{"height_m", 400.}}}}}};
    check(Init::resolve(cfg).case_name == "gaussian_mountain" &&
          cfg["initial_conditions"]["gaussian_mountain"]["height_m"] == 400., "mountain parameters");
    for (const char* name : {"warm_bubble", "2dbubble", "3dbubble", "topo", "gaussian_mountain"}) {
        cfg = {{"initial_conditions", {{"type", "analytic"}, {"case", name}}}};
        reject(cfg);
        cfg["initial_conditions"]["source_file"] = "";
        reject(cfg);
        cfg["initial_conditions"]["source_file"] = "snd.txt";
        const auto analytic = Init::resolve(cfg);
        check(analytic.type == Init::Type::Analytic && cfg["initial_conditions"]["format"] == "txt",
            "Cartesian analytic profile");
    }
    reject({{"initial_conditions", {{"type", "analytic"}, {"case", "unknown"}}}});
    reject({{"initial_conditions", {{"type", "analytic"}, {"case", "warm_bubble"},
        {"source_file", "snd.txt"}, {"parameters", {{"raduis", 1000.}}}}}});
}
} // namespace

int main() {
    try {
        run();
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
