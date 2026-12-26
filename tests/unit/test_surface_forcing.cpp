#include "physics/land/LandProcess.hpp"
#include "physics/surface/SurfaceProcess.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <unistd.h>

namespace {
using namespace VVM;
void
require(bool ok, const char* msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}
void
run(const Utils::ConfigurationManager& config,
    Core::Grid& grid,
    Core::State& state,
    Core::HaloExchanger& halo) {
    Core::Parameters params(config, grid);
    Physics::SurfaceProcess surface(config, grid, params, halo, state);
    Physics::LandProcess land(config, grid, params, halo, state, "sflux_2d");
    surface.initialize(state);
    const int h = grid.get_halo_cells();
    const int nx = grid.get_local_total_points_x(), ny = grid.get_local_total_points_y();
    const int x0 = grid.get_local_physical_start_x(), y0 = grid.get_local_physical_start_y();
    auto set = [&](const char* name, double value) {
        Kokkos::deep_copy(state.get_field<2>(name).get_mutable_device_data(), real(value));
    };
    auto get = [&](const char* name, int i) {
        return state.get_field<2>(name).get_host_data()(h, h + i);
    };
    const auto mask = state.get_field<2>("sea_land_ice_mask").get_mutable_device_data();
    Kokkos::parallel_for("TestMask",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) { mask(j, i) = (i - h + x0) % 2 == 0 ? 0 : 1; });
    set("topo", 1);
    set("Tg", 298);
    set("vegtype", 5);
    // One valid land donor forces the two-rank test to cross a partition.
    set("soiltype", 14);
    if (x0 == 0 && y0 == 0) {
        auto soil = state.get_field<2>("soiltype").get_mutable_device_data();
        Kokkos::parallel_for("TestSoilDonor", 1, KOKKOS_LAMBDA(int) { soil(h, h + 1) = 4; });
    }
    set("slopetype", 1);
    set("swdn_sfc", 500);
    set("swup_sfc", 60);
    set("lwdn_sfc", 330);
    set("albedo", 7);
    set("shdmin", 30);
    set("shdmax", 78);
    for (auto name : {"st1", "st2", "st3", "st4"}) {
        set(name, 295);
    }
    for (auto name : {"sm1", "sm2", "sm3", "sm4", "sl1", "sl2", "sl3", "sl4"}) {
        set(name, 0.3);
    }
    for (auto name : {"thbar", "pbar", "pbar_up", "pibar", "pibar_up", "rhobar", "rhobar_up"}) {
        const auto value = name[0] == 't' ? 298 : name[1] == 'b' ? 100000 : 1;
        Kokkos::deep_copy(state.get_field<1>(name).get_mutable_device_data(), real(value));
    }
    Kokkos::deep_copy(params.z_mid.get_mutable_device_data(), real(50));
    Kokkos::deep_copy(params.z_up.get_mutable_device_data(), real(0));
    Kokkos::deep_copy(params.flex_height_coef_mid.get_mutable_device_data(), real(1));
    for (auto name : {"th", "qv", "u"}) {
        const double value = name[0] == 't' ? 298 : name[0] == 'q' ? 0.01 : 8;
        Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), real(value));
    }
    set("gvf", 25);
    set("lai", 3);
    land.init();
    require(get("soiltype", 1) == 4 && get("soiltype", 0) == 14, "coastal soil classification");
    land.accumulate_precipitation(real(1));
    land.run(real(120), true);
    const auto dry_heat = get("hfx", 1), dry_water = get("le", 1);
    for (auto name : {"precip_liq_surf_flux", "precip_ice_surf_flux"}) {
        state.add_field<2>(name, {ny, nx});
        set(name, 0);
    }
    land.run(real(120), true);
    require(get("hfx", 1) == dry_heat && get("le", 1) == dry_water,
            "Noah without P3 must match explicit zero precipitation");
    land.run(real(120));
    require(std::abs(get("zorl", 1) - 0.2) < 1.e-5, "mixed forest minimum roughness");
    require(std::abs(get("sfemis", 1) - 0.93) < 1.e-5, "mixed forest minimum emissivity");
    const auto soil = get("sm1", 1), ground = get("Tg", 1);
    require(std::isfinite(soil) && soil > 0 && soil < 1 && std::isfinite(ground),
        "Noah soil state");
    set("gvf", 36);
    land.load_land_state();
    land.run(real(120));
    const double fraction = (36. - 30.) / (78. - 30.);
    require(std::abs(get("sfemis", 1) - (0.93 + fraction * 0.04)) < 1.e-5, "Noah GVF to emissivity");
    require(std::abs(get("zorl", 1) - (0.2 + fraction * 0.3)) < 1.e-5, "Noah GVF to roughness");
    require(std::isfinite(get("hfx", 1)) && std::isfinite(get("le", 1)), "invalid Noah flux");
    set("gvf", 85);
    land.load_land_state();
    land.run(real(120));
    require(std::abs(get("zorl", 1) - 0.5) < 1.e-5, "mixed forest maximum roughness");
    require(std::abs(get("sfemis", 1) - 0.97) < 1.e-5, "mixed forest maximum emissivity");
    set("lai", 0);
    land.load_land_state();
    land.run(real(120));
    require(get("lai", 1) == 0 && std::abs(get("zorl", 1) - 0.2) < 1.e-5,
        "leafless land must keep zero LAI and use the minimum roughness");
    require(std::isfinite(get("le", 1)) && std::isfinite(get("sm1", 1)), "leafless land flux");

    const auto set_air = [&](const char* name, double value) {
        Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), real(value));
    };
    set_air("u", 2);
    set_air("qv", 0.012 / (1. - 0.012));
    set("Tg", 298);
    set("lai", 3);
    set("gvf", 30);
    set("sneqv", 0);
    set("snwdph", 0);
    land.load_land_state();
    land.run(real(1), true);
    const double neutral = get("chx", 1);
    const double moisture_flux = get("le", 1);
    land.run(real(1), true);
    require(neutral > 0 && get("chx", 1) == neutral && get("le", 1) == moisture_flux,
            "repeated flux diagnostics must not feed surface humidity back into stability");

    set("sneqv", 200);
    set("snwdph", 1500);
    land.load_land_state();
    land.run(real(1));
    require(std::abs(get("zorl", 1) - .001) < 1.e-6 && get("chx", 1) < neutral,
            "snow burial must reduce drag before the exchange calculation");

    set("sneqv", 0);
    set("snwdph", 0);
    set("swdn_sfc", 0);
    set("lwdn_sfc", 315);
    set("Tg", 273.16);
    set("st1", 273.16);
    set_air("th", 274);
    set_air("qv", .004);
    land.load_land_state();
    set("precip_liq_surf_flux", .01);
    set("precip_ice_surf_flux", 0);
    land.accumulate_precipitation(real(6));
    set("precip_liq_surf_flux", 0);
    set("precip_ice_surf_flux", .01);
    land.accumulate_precipitation(real(4));
    require(std::abs(get("noah_rain_mass", 1) - .06) < 1.e-6 &&
            std::abs(get("noah_snow_mass", 1) - .04) < 1.e-6, "separate P3 integrals");
    land.run(real(10));
    require(get("noah_rain_mass", 1) == 0 && get("noah_snow_mass", 1) == 0,
            "Noah precipitation consumed exactly once");
    require(get("sneqv", 1) == 0, "Noah treats 40% frozen precipitation as rain on warm land");
    set("Tg", 273.16);
    set("st1", 273.16);
    land.load_land_state();
    set("precip_liq_surf_flux", .004);
    set("precip_ice_surf_flux", .006);
    land.accumulate_precipitation(real(10));
    land.run(real(10));
    require(get("sneqv", 1) > .09 && get("sneqv", 1) < .11,
            "Noah treats 60% frozen precipitation as snow");

    set("precip_liq_surf_flux", 0);
    set("precip_ice_surf_flux", 0);
    set_air("u", 8);
    set_air("th", 260);
    for (bool frost : {false, true}) {
        const double q = frost ? .003 : .00025;
        set_air("qv", q / (1 - q));
        for (auto name : {"Tg", "st1", "st2", "st3", "st4"}) set(name, 260);
        for (auto name : {"sl1", "sl2", "sl3", "sl4"}) set(name, .1);
        set("swdn_sfc", frost ? 0 : 50);
        set("swup_sfc", frost ? 0 : 10);
        set("lwdn_sfc", frost ? 120 : 220);
        set("sneqv", 100);
        set("snwdph", 500);
        land.load_land_state();
        land.run(real(120));
        const double mass = 120 * get("le", 1);
        require(frost ? mass < 0 : mass > 0, "snow vapor flux direction");
        require(std::abs(100 - get("sneqv", 1) - mass) < (sizeof(Real) == 4 ? 2.e-5 : 1.e-10),
                "vapor flux must balance snow water loss over full snow cover");
    }
    land.finalize();
}
} // namespace

int
main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    Kokkos::initialize(argc, argv);
    try {
        int rank, ranks, pid = getpid();
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        const auto path = "surface_test_" + std::to_string(pid);
        if (!rank) {
            std::ofstream(path + ".json") << R"({
              "grid":{"horizontal":{"nx":8,"ny":8,"n_halo_cells":2,
                "geometry":{"kind":"regular_latlon","earth_radius_m":6371220,
                  "longitude_bounds_deg":[-180,180],"latitude_bounds_deg":[-40,40]},
                "topology":{"q1":"periodic","q2":"bounded"}},
                "vertical":{"nz":8,"type":"default","dz":100,"dz1":100}},
              "physics":{"surface_process":{"enable":true,
                "ocean_scheme":"sflux_2d","land_scheme":"noahlsm"}},
              "constants":{"gravity":9.806,"Rd":287.04,"P0":100000,"Cp":1004.5},
              "simulation":{"dt_s":20,"total_time_s":120},
              "dynamics":{"solver":{"WRXMU":0,"iteration":50}}
            })";
        }
        MPI_Barrier(MPI_COMM_WORLD);
        Utils::ConfigurationManager config(path + ".json");
        Core::Grid grid(config);
#if defined(ENABLE_NCCL)
        ncclUniqueId id;
        if (!rank) {
            require(ncclGetUniqueId(&id) == ncclSuccess, "ncclGetUniqueId");
        }
        MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
        ncclComm_t comm;
        require(ncclCommInitRank(&comm, ranks, id, rank) == ncclSuccess, "ncclCommInitRank");
        {
            auto stream = Kokkos::Cuda().cuda_stream();
            Core::State state(config, grid, comm, stream);
            Core::HaloExchanger halo(config, grid, comm, stream);
            run(config, grid, state, halo);
        }
        ncclCommDestroy(comm);
#else
        Core::State state(config, grid);
        Core::HaloExchanger halo(grid);
        run(config, grid, state, halo);
#endif
        MPI_Barrier(MPI_COMM_WORLD);
        if (!rank) {
            std::remove((path + ".json").c_str());
        }
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "Surface test failed: %s\n", e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    Kokkos::finalize();
    MPI_Finalize();
}
