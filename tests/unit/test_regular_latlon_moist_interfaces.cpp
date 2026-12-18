#include "core/boundary/BoundaryConditionManager.hpp"
#include "core/configuration/ModelConfigurationValidation.hpp"
#include "core/state/State.hpp"
#include "core/initialization/Initializer.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "dynamics/numerical_methods/NumericalMethodFactory.hpp"
#include "dynamics/operators/GeneralizedScalarTransport.hpp"
#include "dynamics/spatial_schemes/GeneralizedTakacs.hpp"
#include <algorithm>
#include <limits>
#include "core/geometry/HorizontalLocation.hpp"

#include <filesystem>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include <unistd.h>

using namespace VVM;
using Json = nlohmann::json;

void
require(bool value, const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

int
main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    Kokkos::initialize(Kokkos::InitializationSettings().set_device_id(0));

    int result = 0;

    const auto directory = std::filesystem::temp_directory_path() /
                           ("vvm_rll_moist_interfaces_" + std::to_string(getpid()));

    std::filesystem::create_directory(directory);

#if defined(ENABLE_NCCL)
    ncclComm_t comm = nullptr;
#endif

    try {
        Json base = Json::parse(R"({
          "grid":{
            "horizontal":{
              "nx":16,
              "ny":8,
              "n_halo_cells":2,
              "geometry":{
                "kind":"regular_latlon",
                "earth_radius_m":6371220,
                "longitude_bounds_deg":[-1,1],
                "latitude_bounds_deg":[-1,1]
              },
              "topology":{
                "q1":"periodic",
                "q2":"bounded"
              }
            },
            "vertical":{
              "nz":8,
              "type":"default",
              "dz":250,
              "dz1":250
            }
          },
          "simulation":{
            "idealized_test":"barotropic_jet",
            "dt_s":1,
            "total_time_s":2,
            "output_interval_s":1
          },
          "initial_conditions":{
            "barotropic_jet":{
              "case":1
            }
          },
          "dynamics":{
            "solver":{
              "w_solver_method":"tridiagonal",
              "iteration":10,
              "initial_iterations":10,
              "vertical_iterations":10,
              "WRXMU":100
            }
          },
          "constants":{
            "gravity":9.806,
            "Rd":287.04,
            "Cp":1004.5,
            "P0":100000
          },
          "physics":{},
          "output":{
            "engine":"HDF5"
          }
        })");

        for (const auto* name : {"xi", "eta", "zeta"}) {
            for (const auto* term : {"advection", "stretching", "twisting"}) {

                base["dynamics"]["prognostic_variables"][name]["tendency_terms"][term] = {
                    {"enable", true},
                    {"spatial_scheme", "Takacs"},
                    {"temporal_scheme", "AdamsBashforth2"}};
            }
        }

        const auto save = [&](const char* name, const Json& data) {
            const auto path = directory / name;
            std::ofstream(path) << data.dump(2);
            return path.string();
        };

        Utils::ConfigurationManager config(save("base.json", base));

        Core::Grid grid(config, MPI_COMM_WORLD);

        Core::Parameters params(config, grid);

#if defined(ENABLE_NCCL)
        ncclUniqueId id;

        require(ncclGetUniqueId(&id) == ncclSuccess, "NCCL id");

        require(ncclCommInitRank(&comm, 1, id, 0) == ncclSuccess, "NCCL init");

        const auto stream = Kokkos::Cuda().cuda_stream();

        Core::State state(config, params, grid, comm, stream);

        Core::HaloExchanger halo(config, grid, comm, stream);
#else
        Core::State state(config, params, grid);

        Core::HaloExchanger halo(grid);
#endif

        Core::BoundaryConditionManager boundary(grid, true);

        const int h = grid.get_halo_cells();

        const int nz = grid.get_local_total_points_z();

        const int ny = grid.get_local_total_points_y();

        const int nx = grid.get_local_total_points_x();

        const std::array<int, 3> dims{nz, ny, nx};

        Core::Initializer initializer(config, grid, params, state, halo);

        Kokkos::deep_copy(state.get_field<2>("lon").get_mutable_device_data(), real(-999.));

        Kokkos::deep_copy(state.get_field<2>("lat").get_mutable_device_data(), real(-999.));

        initializer.initialize_geographic_coordinates();

        const auto longitude = state.get_field<2>("lon").get_host_data();

        const auto latitude = state.get_field<2>("lat").get_host_data();

        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {

                require(std::abs(longitude(j, i) - (-1. + (i - h + .5) * 2. / 16.)) < 1e-12,
                    "RLL longitude in degrees, including halos");

                require(std::abs(latitude(j, i) - (-1. + (j - h + .5) * 2. / 8.)) < 1e-12,
                    "RLL latitude in degrees, including halos");
            }
        }

        const auto fill = [&](const char* name, Real value) {
            Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), value);
        };

        for (const char* name : {"qp", "qc", "qr", "qi", "qm", "nc", "nr", "ni", "bm"}) {

            if (!state.has_field(name)) {
                state.add_field<3>(name, dims);
            }
        }

        for (const char* name : {"ITYPEU", "ITYPEV", "ITYPEW"}) {

            fill(name, real(1.));
        }

        fill("th", real(300.));

        fill("qp", real(0.));

        // Keep physical compatibility winds deliberately unrelated to the
        // canonical dynamical-core components. Scalar advection must consume
        // u_con/v_con directly.
        fill("u", real(37.));

        fill("v", real(-41.));

        fill("w", real(0.));

        {
            const auto inverse_h1_at_u = grid.geometry()
                                             .device_view(Core::Geometry::HorizontalLocation::U)
                                             .physical_to_contravariant.a11;

            const auto inverse_h2_at_v = grid.geometry()
                                             .device_view(Core::Geometry::HorizontalLocation::V)
                                             .physical_to_contravariant.a22;

            auto u_con = state.get_field<3>("u_con").get_mutable_device_data();

            auto v_con = state.get_field<3>("v_con").get_mutable_device_data();

            Kokkos::parallel_for("InitializeCanonicalScalarAdvectionWind",
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nz, ny, nx}),
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                    u_con(k, j, i) = inverse_h1_at_u(j, i) * real(3.0);

                    v_con(k, j, i) = inverse_h2_at_v(j, i) * real(1.0);
                });
        }

        for (const char* name : {"rhobar", "rhobar_up"}) {

            Kokkos::deep_copy(state.get_field<1>(name).get_mutable_device_data(), real(2.));
        }

        Kokkos::deep_copy(state.get_field<1>("thbar").get_mutable_device_data(), real(300.));

        Kokkos::deep_copy(params.dz_mid.get_mutable_device_data(), real(250.));

        params.max_topo_idx = h + 1;

        auto mask = state.get_field<3>("ITYPEU").get_host_data();

        mask(h, h + 2, h + 3) = real(0.);

        Kokkos::deep_copy(state.get_field<3>("ITYPEU").get_mutable_device_data(), mask);

        // --------------------------------------------------------------------
        // Controlled moist/RLL interface fixture.
        //
        // P3 is now an admitted RLL physics option. This test directly
        // exercises moist scalar transport and moist buoyancy through the
        // NumericalMethodFactory. Full-model P3 execution is covered by the
        // dedicated RLL P3 integration tests.
        // --------------------------------------------------------------------

        auto moist = base;

        moist["physics"]["p3"]["enable_p3"] = true;

        Utils::ConfigurationManager moist_config(save("moist.json", moist));

        Dynamics::NumericalMethodFactory factory(moist_config, grid, halo, boundary, nullptr);

        const Json advection = {{"tendency_terms",
            {
                {"advection",
                    {
                        {"enable", true},
                        {"spatial_scheme", "Takacs"},
                        {"temporal_scheme", "ForwardEuler"},
                    }},
            }}};

        Dynamics::Operators::GeneralizedScalarTransport transport(grid.geometry());

        Core::Field<3> expected("expected", dims);

        // qp is a diagnostic condensate quantity and must not be
        // independently transported.
        bool rejected = false;

        try {
            (void)factory.create("qp", advection, false, true, dims);
        }
        catch (const std::exception&) {
            rejected = true;
        }

        require(rejected, "diagnostic condensate qp must not be independently advected");

        // --------------------------------------------------------------------
        // Moist scalar transport
        // --------------------------------------------------------------------

        std::cout << "Checking moist scalar transport and graph replay" << std::endl;

        for (const char* name : {"qv", "qc", "qr", "qi", "qm", "nc", "nr", "ni", "bm"}) {

            fill(name, real(.01));

            const std::string tendency = "fe_tendency_" + std::string(name);

            if (!state.has_field(tendency)) {
                state.add_field<3>(tendency, dims);
            }

            auto method = factory.create(name, advection, false, true, dims);

            method->calculate_tendencies(state, grid, params);

#if defined(ENABLE_NCCL)
            // First ordinary execution initializes the shared tendency/halo
            // caches; capture and replay must then use the same live fields.
            if (std::string(name) == "qv") {

                Kokkos::fence();

                cudaGraph_t graph = nullptr;

                cudaGraphExec_t executable = nullptr;

                require(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess,
                    "begin moist transport capture");

                try {
                    method->calculate_tendencies(state, grid, params);
                }
                catch (...) {
                    // End capture before destructing Kokkos allocations, so
                    // cleanup does not conceal the original exception.
                    cudaStreamEndCapture(stream, &graph);

                    if (graph) {
                        cudaGraphDestroy(graph);
                    }

                    throw;
                }

                require(cudaStreamEndCapture(stream, &graph) == cudaSuccess,
                    "end moist transport capture");

                require(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0) ==
                            cudaSuccess,
                    "instantiate moist transport graph");

                for (const Real mixing_ratio : {real(.02), real(0.), real(.01)}) {

                    fill(name, mixing_ratio);

                    require(cudaGraphLaunch(executable, stream) == cudaSuccess,
                        "replay moist transport graph");

                    require(cudaStreamSynchronize(stream) == cudaSuccess,
                        "complete moist transport graph");

                    const auto replay = state.get_field<3>(tendency).get_host_data();

                    // Independent snapshot: get_host_data may alias host
                    // storage.
                    std::vector<Real> snapshot(replay.data(), replay.data() + replay.size());

                    method->calculate_tendencies(state, grid, params);

                    const auto direct = state.get_field<3>(tendency).get_host_data();

                    for (std::size_t n = 0; n < snapshot.size(); ++n) {

                        require(snapshot[n] == direct.data()[n],
                            "changed-input graph replay parity");
                    }
                }

                cudaGraphExecDestroy(executable);

                cudaGraphDestroy(graph);
            }
#endif

            Kokkos::deep_copy(expected.get_mutable_device_data(), real(0.));

            transport.add_flux_convergence(state.get_field<3>(name),
                state.get_field<3>("u_mean"),
                state.get_field<3>("v_mean"),
                state.get_field<3>("w_mean"),
                params.dz_mid,
                expected,
                h,
                nz - h);

            const auto actual = state.get_field<3>(tendency).get_host_data();

            const auto reference = expected.get_host_data();

            for (int k = h; k < nz - h; ++k) {

                for (int j = h; j < ny - h; ++j) {

                    for (int i = h; i < nx - h; ++i) {

                        require(std::abs(actual(k, j, i) - reference(k, j, i) / real(2.)) <
                                    real(1e-14),
                            "moist scalar density normalization");
                    }
                }
            }
        }

        const auto mass_u = state.get_field<3>("u_mean").get_host_data();

        const auto mass_v = state.get_field<3>("v_mean").get_host_data();

        // RLL Takacs transports the diagnosed canonical mass flux. Reapplying
        // the terrain mask here would break continuity at the marked face.
        const auto canonical_u = state.get_field<3>("u_con").get_host_data();
        const auto canonical_v = state.get_field<3>("v_con").get_host_data();

        const Real expected_active_u = real(2.0) * canonical_u(h, h + 1, h + 1);

        const Real expected_active_v = real(2.0) * canonical_v(h, h + 1, h + 1);

        const Real expected_terrain_u = real(2.0) * canonical_u(h, h + 2, h + 3);

        require(expected_terrain_u != real(0.0) && mass_u(h, h + 2, h + 3) == expected_terrain_u &&
                    mass_u(h, h + 1, h + 1) == expected_active_u &&
                    mass_v(h, h + 1, h + 1) == expected_active_v,
            "RLL Takacs preserves diagnosed canonical mass flux across terrain");

        require(mass_v(h, h - 1, h) == real(0.0) && mass_v(h, ny - h - 1, h) == real(0.0),
            "no normal canonical scalar wall flux");

        // The bounded-q2 q1 halo must preserve the historical physical
        // zero-gradient wall condition even though storage is now canonical.
        const auto h1_at_u_device = grid.geometry()
                                        .device_view(Core::Geometry::HorizontalLocation::U)
                                        .contravariant_to_physical.a11.one_dimensional;

        const auto h1_at_u =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), h1_at_u_device);

        const Real expected_south_q1_halo = mass_u(h, h, h + 1) * h1_at_u(h) / h1_at_u(h - 1);

        const Real boundary_tolerance = real(64.0) * std::numeric_limits<Real>::epsilon() *
                                        std::max(real(1.0), std::abs(expected_south_q1_halo));

        require(std::abs(mass_u(h, h - 1, h + 1) - expected_south_q1_halo) <= boundary_tolerance,
            "canonical q1 mass-flux halo preserves physical wall condition");

        // --------------------------------------------------------------------
        // Moist buoyancy
        // --------------------------------------------------------------------

        std::cout << "Checking moist buoyancy" << std::endl;

        auto vapor = state.get_field<3>("qv").get_host_data();

        for (int k = 0; k < nz; ++k) {

            for (int j = 0; j < ny; ++j) {

                for (int i = 0; i < nx; ++i) {

                    vapor(k, j, i) = real(.01) + real(.0001) * j;
                }
            }
        }

        Kokkos::deep_copy(state.get_field<3>("qv").get_mutable_device_data(), vapor);

        const Json buoyancy = {{"tendency_terms",
            {
                {"buoyancy",
                    {
                        {"enable", true},
                        {"spatial_scheme", "Takacs"},
                        {"temporal_scheme", "ForwardEuler"},
                    }},
            }}};

        for (const char* name : {"xi", "eta"}) {

            const std::string tendency = "fe_tendency_" + std::string(name);

            if (!state.has_field(tendency)) {
                state.add_field<3>(tendency, dims);
            }

            // Moist=true is required here. Otherwise the factory selects
            // generalized dry buoyancy, which intentionally rejects
            // a State containing moist fields.
            auto method = factory.create(name, buoyancy, false, false, dims);

            method->calculate_tendencies(state, grid, params);

            const auto value = state.get_field<3>(tendency).get_host_data();

            const Real physical_ref =
                std::string(name) == "xi"
                    ? real(9.806 * .608 * .0001) /
                          (real(6371220.) * grid.horizontal_specification().geometry.dq2)
                    : real(0.);
            const auto& spec = grid.horizontal_specification().geometry;
            const Real scale =
                std::string(name) == "xi"
                    ? spec.regular_lat_lon.radius *
                          std::cos(spec.regular_lat_lon.latitude_south_edge + real(2) * spec.dq2)
                    : spec.regular_lat_lon.radius;
            require(std::isfinite(value(h, h + 1, h + 1)) &&
                        std::abs(scale * value(h, h + 1, h + 1) - physical_ref) <=
                            real(256) * std::numeric_limits<Real>::epsilon() *
                                std::max(std::abs(physical_ref), real(1e-20)),
                "factory moist buoyancy produces canonical increments");

            require(value(nz - h - 1, h + 1, h + 1) == 0, "buoyancy upper level excluded");
        }

        // Assembly/boundary tests. Component tests own the independent
        // numerical oracles; this checks routing, representation, accumulation,
        // and factory guards against the already-tested component interfaces.
        using Scheme = Dynamics::GeneralizedTakacs;
        using Vorticity = Dynamics::Operators::GeneralizedVorticityTendency;
        using Term = Vorticity::Term;
        using Location = Core::Geometry::HorizontalLocation;

        Scheme canonical(grid.geometry(), Scheme::BuoyancyMode::Moist);
        require(canonical.produces_canonical_vorticity_tendency(),
            "generalized scheme declares its canonical output contract");
        Dynamics::SpatialScheme legacy_contract;
        require(!legacy_contract.produces_canonical_vorticity_tendency(),
            "legacy scheme default must not advertise canonical output");
        require(canonical.vorticity_advection_uses_state() &&
                    !legacy_contract.vorticity_advection_uses_state(),
            "state-based vorticity advection is an explicit scheme capability");
        Vorticity vorticity_reference(grid.geometry());
        Dynamics::Operators::GeneralizedBuoyancy buoyancy_reference(grid.geometry());

        params.max_topo_idx = h;
        for (auto* profile : {&params.fact1_xi_eta,
                 &params.fact2_xi_eta,
                 &params.flex_height_coef_up,
                 &params.flex_height_coef_mid}) {
            Kokkos::deep_copy(profile->get_mutable_device_data(), real(1.0));
        }
        Kokkos::deep_copy(params.rdz, real(1.0 / 250.0));

        for (const char* name : {"u_con", "v_con", "xi_con", "eta_con", "zeta"}) {
            auto values = state.get_field<3>(name).get_host_data();
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const std::string n(name);
                        values(k, j, i) =
                            n == "u_con"     ? real(1e-6) * (1 + .02 * i + .03 * j + .04 * k)
                            : n == "v_con"   ? real(-2e-6) * (1 + .04 * i + .05 * j - .01 * k)
                            : n == "xi_con"  ? real(2e-8) * (1 + .01 * i + .02 * j)
                            : n == "eta_con" ? real(-3e-8) * (1 + .03 * i - .01 * j)
                                             : real(1e-4) * (1 + .04 * i + .02 * j + .03 * k);
                    }
                }
            }
            Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), values);
        }
        Kokkos::deep_copy(state.get_field<2>("f_2d").get_mutable_device_data(), real(1e-4));
        fill("w", real(0.0));
        // Deliberately unrelated physical compatibility fields: these kernels
        // must consume canonical State, not silently fall back to physical data.
        fill("u", real(71.0));
        fill("v", real(-93.0));
        fill("xi", real(123.0));
        fill("eta", real(-456.0));
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    vapor(k, j, i) = real(.01) + real(.0001) * j + real(.0002) * i;
                }
            }
        }
        Kokkos::deep_copy(state.get_field<3>("qv").get_mutable_device_data(), vapor);

        Core::Field<3> ref("assembly_reference", dims);
        Core::Field<3> con("assembly_canonical", dims);
        const Real con_seed = real(2e-15);
        const Real tol = real(256) * std::numeric_limits<Real>::epsilon();
        const auto close = [&](Real actual, Real expected) {
            return std::isfinite(actual) && std::isfinite(expected) &&
                   std::abs(actual - expected) <=
                       tol * std::max({std::abs(actual), std::abs(expected), real(1e-25)});
        };

        for (const std::string name : {"xi", "eta", "zeta"}) {
            std::cout << "Checking canonical vorticity assembly: " << name << std::endl;
            const std::string history = "fe_tendency_" + name;
            if (!state.has_field(history)) {
                state.add_field<3>(history, dims);
            }
            const auto mask_host =
                state.get_field<3>(name == "xi" ? "ITYPEV" : "ITYPEU").get_host_data();

            for (int term_index = 0; term_index < (name == "zeta" ? 4 : 5); ++term_index) {
                const char* labels[] = {"advection",
                    "stretching",
                    "twisting",
                    "coriolis",
                    "buoyancy"};
                const Term terms[] = {Term::Transport,
                    Term::Stretching,
                    Term::Twisting,
                    Term::Planetary};
                ref.set_to_zero();
                Kokkos::deep_copy(con.get_mutable_device_data(), con_seed);

                if (term_index < 4) {
                    vorticity_reference.add_from_canonical_state(state,
                        grid,
                        params,
                        ref,
                        name,
                        terms[term_index]);
                }
                else {
                    buoyancy_reference.add_moist_tendency(state.get_field<3>("th"),
                        state.get_field<1>("thbar"),
                        params.gravity,
                        state.get_field<3>("qv"),
                        state.get_field<3>("qp"),
                        state.get_field<3>(name == "xi" ? "ITYPEV" : "ITYPEU"),
                        ref,
                        h,
                        nz - h - 1,
                        params.max_topo_idx,
                        name == "xi");
                }

                const auto invoke = [&](const Scheme& scheme, Core::Field<3>& output) {
                    if (term_index == 0) {
                        scheme.calculate_advection_tendency(state,
                            state.get_field<3>(name),
                            state.get_field<3>("u_mean"),
                            state.get_field<3>("v_mean"),
                            state.get_field<3>("w_mean"),
                            grid,
                            params,
                            output,
                            name,
                            real(0));
                    }
                    else if (term_index == 1) {
                        if (name == "xi") {
                            scheme.calculate_stretching_tendency_x(state,
                                grid,
                                params,
                                output,
                                name);
                        }
                        else if (name == "eta") {
                            scheme.calculate_stretching_tendency_y(state,
                                grid,
                                params,
                                output,
                                name);
                        }
                        else {
                            scheme.calculate_stretching_tendency_z(state,
                                grid,
                                params,
                                output,
                                name);
                        }
                    }
                    else if (term_index == 2) {
                        if (name == "xi") {
                            scheme.calculate_twisting_tendency_x(state, grid, params, output, name);
                        }
                        else if (name == "eta") {
                            scheme.calculate_twisting_tendency_y(state, grid, params, output, name);
                        }
                        else {
                            scheme.calculate_twisting_tendency_z(state, grid, params, output, name);
                        }
                    }
                    else if (term_index == 3) {
                        if (name == "xi") {
                            scheme.calculate_coriolis_tendency_x(state, grid, params, output);
                        }
                        else if (name == "eta") {
                            scheme.calculate_coriolis_tendency_y(state, grid, params, output);
                        }
                        else {
                            scheme.calculate_coriolis_tendency_z(state, grid, params, output);
                        }
                    }
                    else {
                        if (name == "xi") {
                            scheme.calculate_buoyancy_tendency_x(state, grid, params, output);
                        }
                        else {
                            scheme.calculate_buoyancy_tendency_y(state, grid, params, output);
                        }
                    }
                };
                invoke(canonical, con);
                Json config_for_term;
                config_for_term["tendency_terms"][labels[term_index]] = {{"enable", true},
                    {"spatial_scheme", "Takacs"},
                    {"temporal_scheme", "ForwardEuler"}};
                auto method = factory.create(name, config_for_term, false, false, dims);
                method->calculate_tendencies(state, grid, params);

                const auto r = ref.get_host_data();
                const auto c = con.get_host_data();
                const auto f = state.get_field<3>(history).get_host_data();
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        for (int i = 0; i < nx; ++i) {
                            const bool masked = term_index == 4 && k >= h && k < nz - h - 1 &&
                                                j >= h && j < ny - h && i >= h && i < nx - h &&
                                                k <= params.max_topo_idx &&
                                                mask_host(k, j, i) == real(0);
                            require(close(c(k, j, i), masked ? real(0) : con_seed + r(k, j, i)),
                                "generalized scheme canonical routing/accumulation");
                            require(close(f(k, j, i), r(k, j, i)),
                                "factory history contains canonical tendency without physical "
                                "rescaling");
                        }
                    }
                }
                {
                    const std::string target_name = name == "xi"    ? "xi_con"
                                                    : name == "eta" ? "eta_con"
                                                                    : "zeta";
                    auto& target = state.get_field<3>(target_name);
                    // Allocate an independent host mirror: on CPU get_host_data
                    // aliases storage and cannot serve as a saved pre-update state.
                    auto saved = Kokkos::create_mirror(target.get_device_data());
                    Kokkos::deep_copy(saved, target.get_device_data());
                    const Real dt = real(0.5);
                    method->advance(state, grid, params, dt, target, nullptr);
                    const auto advanced = target.get_host_data();
                    for (int k = h; k < (name == "zeta" ? nz - h : nz - h - 1); ++k) {
                        for (int j = h; j < ny - h; ++j) {
                            for (int i = h; i < nx - h; ++i) {
                                require(close(advanced(k, j, i), saved(k, j, i) + dt * r(k, j, i)),
                                    "pure FE updates the canonical prognostic target directly");
                            }
                        }
                    }
                    Kokkos::deep_copy(target.get_mutable_device_data(), saved);
                }
                if (name == "xi" && term_index == 1) {
                    const int saved_top = params.max_topo_idx;
                    params.max_topo_idx = nz - h - 1;
                    bool rejected_terrain = false;
                    try {
                        method->calculate_tendencies(state, grid, params);
                    }
                    catch (const std::invalid_argument&) {
                        rejected_terrain = true;
                    }
                    params.max_topo_idx = saved_top;
                    require(rejected_terrain, "factory retains RLL terrain guard");
                }
            }
        }

        for (const auto mode : {Scheme::BuoyancyMode::Disabled, Scheme::BuoyancyMode::Dry}) {
            Scheme guarded(grid.geometry(), mode);
            bool rejected_mode = false;
            try {
                guarded.calculate_buoyancy_tendency_x(state, grid, params, con);
            }
            catch (const std::runtime_error&) {
                rejected_mode = true;
            }
            require(rejected_mode, "disabled/dry mode rejects moist buoyancy call");
        }

        std::cout << "PASS: RLL moist factory, scalar normalization, "
                     "diagnosed mass flux, wall fluxes, buoyancy and generalized assembly\n";
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';

        result = 1;
    }

#if defined(ENABLE_NCCL)
    if (comm) {
        ncclCommDestroy(comm);
    }
#endif

    std::filesystem::remove_all(directory);

    Kokkos::finalize();
    MPI_Finalize();

    return result;
}
