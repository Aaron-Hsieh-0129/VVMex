#include "core/boundary/BoundaryConditionManager.hpp"
#include "core/grid/Grid.hpp"
#include "core/Parameters.hpp"
#include "core/state/State.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "dynamics/DynamicalCore.hpp"
#include "dynamics/operators/GeneralizedVorticityTendency.hpp"
#include "dynamics/operators/GeneralizedBuoyancy.hpp"
#include "dynamics/temporal_schemes/TimeIntegrator.hpp"
#include "utils/ConfigurationManager.hpp"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif
#if defined(ENABLE_NCCL)
#include <nccl.h>
#endif

namespace {

using namespace VVM;
using Json = nlohmann::json;
using Values = std::vector<Real>;
using Vorticity = Dynamics::Operators::GeneralizedVorticityTendency;

void
require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Own the config directory, including cleanup on an exception. There are no
// external sounding, restart or P3 lookup-table dependencies in this test.
struct TemporaryConfig {
    std::filesystem::path directory;

    TemporaryConfig() {
        const auto pattern =
            (std::filesystem::temp_directory_path() / "vvm_tendency_state_XXXXXX").string();
        std::vector<char> path(pattern.begin(), pattern.end());
        path.push_back('\0');
        const char* created = ::mkdtemp(path.data());
        require(created != nullptr, "could not create test configuration directory");
        directory = created;
    }

    ~TemporaryConfig() {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
    }

    std::string
    write(bool affine = false) const {
        Json config = Json::parse(R"({
          "grid": {
            "horizontal": {
              "nx": 16, "ny": 8, "n_halo_cells": 2,
              "geometry": {
                "kind": "regular_latlon", "earth_radius_m": 6371220,
                "longitude_bounds_deg": [-1,1], "latitude_bounds_deg": [-1,1]
              },
              "topology": {"q1": "periodic", "q2": "bounded"}
            },
            "vertical": {"nz": 8, "type": "default", "dz": 250, "dz1": 250}
          },
          "simulation": {
            "idealized_test": "barotropic_jet", "dt_s": 1,
            "total_time_s": 2, "output_interval_s": 1
          },
          "initial_conditions": {"barotropic_jet": {"case": 1}},
          "dynamics": {"solver": {
            "w_solver_method": "tridiagonal", "iteration": 10,
            "initial_iterations": 10, "vertical_iterations": 10, "WRXMU": 100
          }},
          "constants": {"gravity": 9.806, "Rd": 287.04, "Cp": 1004.5, "P0": 100000},
          "physics": {}, "output": {"engine": "HDF5"}
        })");
        for (const char* name : {"xi", "eta", "zeta"}) {
            for (const char* term : {"advection", "stretching", "twisting"}) {
                config["dynamics"]["prognostic_variables"][name]["tendency_terms"][term] = {
                    {"enable", true},
                    {"spatial_scheme", "Takacs"},
                    {"temporal_scheme", "AdamsBashforth2"}};
            }
        }
        // Keep this a valid RLL barotropic jet production configuration. Forward-Euler
        // consumption is tested independently below with TimeIntegrator; the barotropic jet
        // itself intentionally permits only the three AB2 vorticity terms above.
        if (affine) {
            config["simulation"]["idealized_test"] = "none";
            config["grid"]["horizontal"]["geometry"] = {{"kind", "affine"}, {"dq1", 2},
                {"dq2", 4}, {"basis", {1.0, 0.5, 0.25, 1.125}}};
            config["physics"]["turbulence"]["enable_turbulence"] = true;
        }
        const auto path = directory / "config.json";
        std::ofstream output(path);
        output << config.dump(2);
        output.close();
        require(static_cast<bool>(output), "could not write test configuration");
        return path.string();
    }
};

// Copy by logical indices. Host mirrors can alias CPU storage, and a View's
// allocation can include padding. Neither may hide a later input mutation.
Values
snapshot(const Core::Field<3>& field) {
    const auto values = field.get_host_data();
    Values result;
    result.reserve(values.size());
    for (std::size_t k = 0; k < values.extent(0); ++k) {
        for (std::size_t j = 0; j < values.extent(1); ++j) {
            for (std::size_t i = 0; i < values.extent(2); ++i) {
                result.push_back(values(k, j, i));
            }
        }
    }
    return result;
}

bool
bitwise_equal(const Values& first, const Values& second) {
    return first.size() == second.size() &&
           (first.empty() ||
               std::memcmp(first.data(), second.data(), first.size() * sizeof(Real)) == 0);
}

void
fill_inputs(
    Core::State& state, const Core::Grid& grid, const Core::Parameters& params, int version) {
    const int h = grid.get_halo_cells();
    const int nz = grid.get_local_total_points_z();
    const int ny = grid.get_local_total_points_y();
    const int nx = grid.get_local_total_points_x();
    const int top = nz - h - 1;
    const Real amplitude = real(1.0) + real(0.137) * version;

    // Non-binary, non-unit density is deliberate: unit density and zero
    // vorticity would fail to expose the removed divide/multiply round-trip.
    for (const char* name : {"rhobar", "rhobar_up"}) {
        auto data = state.get_field<1>(name).get_host_data();
        for (int k = 0; k < nz; ++k) {
            data(k) = std::string(name) == "rhobar" ? real(1.07) + real(0.013) * k
                                                    : real(1.11) + real(0.017) * k;
        }
        Kokkos::deep_copy(state.get_field<1>(name).get_mutable_device_data(), data);
    }
    Kokkos::deep_copy(params.fact1_xi_eta.get_device_data(), real(0.9));
    Kokkos::deep_copy(params.fact2_xi_eta.get_device_data(), real(1.1));
    Kokkos::deep_copy(params.flex_height_coef_up.get_device_data(), real(1.0));
    Kokkos::deep_copy(params.flex_height_coef_mid.get_device_data(), real(1.0));
    Kokkos::deep_copy(state.get_field<2>("f_2d").get_mutable_device_data(), real(8.1e-5));

    for (const char* name : {"u_con", "v_con", "w", "xi_con", "eta_con", "zeta", "zeta_con"}) {
        auto data = state.get_field<3>(name).get_host_data();
        const std::string n(name);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    Real value = real(0.0);
                    if (n == "u_con") {
                        value = real(8.731e-7) *
                                (real(1) + real(.019) * i + real(.027) * j + real(.043) * k);
                    }
                    else if (n == "v_con") {
                        value = -real(5.123e-7) *
                                (real(1) - real(.031) * i + real(.011) * j + real(.037) * k);
                    }
                    else if (n == "xi_con") {
                        value = real(1.23456789e-8) *
                                (real(1) + real(.017) * i + real(.021) * j + real(.019) * k);
                    }
                    else if (n == "eta_con") {
                        value = -real(2.7182818e-8) *
                                (real(1) + real(.023) * i - real(.017) * j + real(.013) * k);
                    }
                    else if (n == "w") {
                        value = real(.00025) * (k - h + 1) * (top - k) *
                                (real(1) + real(.01) * i + real(.02) * j);
                    }
                    else {
                        value = real(3.14159265e-4) *
                                (real(1) - real(.007) * i + real(.009) * j + real(.023) * k);
                    }
                    data(k, j, i) = amplitude * value;
                }
            }
        }
        Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), data);
    }
    Kokkos::deep_copy(state.get_field<1>("thbar").get_mutable_device_data(), real(300));
    Kokkos::deep_copy(params.gravity, real(9.806));
    auto theta = state.get_field<3>("th").get_host_data();
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                theta(k, j, i) =
                    real(300) + amplitude * (real(.0625) * i + real(.125) * j + real(.03125) * k);
            }
        }
    }
    Kokkos::deep_copy(state.get_field<3>("th").get_mutable_device_data(), theta);

    // In this tendency-only fixture, deliberately unrelated physical caches
    // detect an accidental import/export of prognostic horizontal vorticity.
    for (const char* name : {"u", "v", "xi", "eta"}) {
        const Real value = std::string(name) == "u"    ? real(71)
                           : std::string(name) == "v"  ? real(-93)
                           : std::string(name) == "xi" ? real(123)
                                                       : real(-456);
        Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), value);
    }
    for (const char* name : {"ITYPEU", "ITYPEV", "ITYPEW"}) {
        Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), real(1));
    }
}

#if defined(KOKKOS_ENABLE_CUDA)
void
check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct CapturedTendency {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaStream_t stream = Kokkos::Cuda().cuda_stream();

    ~CapturedTendency() {
        if (executable) {
            cudaGraphExecDestroy(executable);
        }
        if (graph) {
            cudaGraphDestroy(graph);
        }
    }

    void
    capture(Dynamics::DynamicalCore& core) {
        Kokkos::fence();
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        try {
            core.calculate_vorticity_tendencies();
        }
        catch (...) {
            cudaStreamEndCapture(stream, &graph);
            throw;
        }
        check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
        check_cuda(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
            "instantiate graph");
    }

    void
    run() const {
        check_cuda(cudaGraphLaunch(executable, stream), "launch graph");
        check_cuda(cudaStreamSynchronize(stream), "complete graph");
    }
};
#endif

void
run_test(const std::string& path
#if defined(ENABLE_NCCL)
    ,
    ncclComm_t comm,
    cudaStream_t stream
#endif
) {
    Utils::ConfigurationManager config(path);
    Core::Grid grid(config, MPI_COMM_WORLD);
    Core::Parameters params(config, grid);
#if defined(ENABLE_NCCL)
    Core::State state(config, params, grid, comm, stream);
    Core::HaloExchanger halo(config, grid, comm, stream);
#else
    Core::State state(config, params, grid);
    Core::HaloExchanger halo(grid);
#endif
    Core::BoundaryConditionManager boundary(grid, true);
    params.max_topo_idx = grid.get_halo_cells();
    fill_inputs(state, grid, params, 1);

    const std::array<int, 3> dims{grid.get_local_total_points_z(),
        grid.get_local_total_points_y(),
        grid.get_local_total_points_x()};

    // The barotropic jet has no Forward-Euler vorticity terms, so State correctly does
    // not allocate these buffers from configuration. Add explicit scratch only
    // for the isolated mixed AB2/FE TimeIntegrator contract tested below.
    for (const char* name : {"xi", "eta", "zeta"}) {
        const std::string field_name = "fe_tendency_" + std::string(name);
        if (!state.has_field(field_name)) {
            state.add_field<3>(field_name, dims);
        }
    }

    Dynamics::DynamicalCore core(config, grid, params, state, halo, boundary);
    if (grid.geometry().kind() == Core::Geometry::GeometryKind::Affine) {
        const int h = grid.get_halo_cells();
        const int top = dims[0] - h - 1;
        const auto xi = state.get_field<3>("xi_con").get_mutable_device_data();
        const auto eta = state.get_field<3>("eta_con").get_mutable_device_data();
        Kokkos::deep_copy(params.dz_up.get_mutable_device_data(), real(4));
        Kokkos::deep_copy(state.get_field<3>("zeta").get_mutable_device_data(), real(7));
        Kokkos::parallel_for("AffineSubtopVorticity",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {dims[1] - h, dims[2] - h}),
            KOKKOS_LAMBDA(int j, int i) {
                xi(top - 1, j, i) = i;
                eta(top - 1, j, i) = j;
            });
        core.calculate_vorticity_tendencies();
        core.update_vorticity(real(0));
        // Constant J, omega^2 = -eta_con. The current layer must be ready
        // before top diffusion reads it, even with no time advance.
        const Real expected = real(7) + real(4) * (real(1) / 2 - real(1) / 4);
        for (const char* name : {"zeta", "zeta_con"}) {
            const auto zeta = state.get_field<3>(name).get_host_data();
            require(zeta(top - 1, h + 2, h + 2) == expected,
                "stale subtop zeta before turbulence on the affine grid");
        }

        // u^1 = 2 q2 + z, u^2 = q1 + 2 z, w = q1 + q2/4.
        for (auto name : {"rhobar", "rhobar_up"}) {
            Kokkos::deep_copy(state.get_field<1>(name).get_mutable_device_data(), real(1));
        }
        Kokkos::deep_copy(params.fact1_xi_eta.get_mutable_device_data(), real(1));
        Kokkos::deep_copy(params.fact2_xi_eta.get_mutable_device_data(), real(1));
        Kokkos::deep_copy(params.rdz, real(1));
        Kokkos::deep_copy(state.get_field<3>("xi_con").get_mutable_device_data(), real(1));
        Kokkos::deep_copy(state.get_field<3>("eta_con").get_mutable_device_data(), real(2));
        Kokkos::deep_copy(state.get_field<3>("zeta").get_mutable_device_data(), real(1));
        const auto u = state.get_field<3>("u_con").get_mutable_device_data();
        const auto v = state.get_field<3>("v_con").get_mutable_device_data();
        const auto w = state.get_field<3>("w").get_mutable_device_data();
        Kokkos::parallel_for("AffineTwistingWind",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {dims[0], dims[1], dims[2]}),
            KOKKOS_LAMBDA(int k, int y, int x) {
                u(k, y, x) = 8 * y + k;
                v(k, y, x) = 2 * x + 2 * k;
                w(k, y, x) = k == top ? real(0) : Real(2 * x + y);
            });
        // The stored eta is minus the second contravariant curl component.
        const Real ref[] = {
            -real(2) * 2 + real(1),
            -(real(1) + real(2)),
            // Rigid lid: only the lower interface contributes, with half weight.
            (real(1) - 2 * real(0.25)) / 2};
        Vorticity operation(grid.geometry());
        Core::Field<3> term("affine_twisting", dims);
        const char* names[] = {"xi", "eta", "zeta"};
        for (int n = 0; n < 3; ++n) {
            term.set_to_zero();
            operation.add_from_canonical_state(
                state, grid, params, term, names[n], Vorticity::Term::Twisting);
            const Real actual = term.get_host_data()(n == 2 ? top : h + 2, h + 2, h + 2);
            require(std::abs(actual - ref[n]) < 32 * std::numeric_limits<Real>::epsilon(),
                std::string("wrong affine twisting for ") + names[n] + ", expected " +
                    std::to_string(ref[n]) + ", got " + std::to_string(actual));
        }
        return;
    }
    Vorticity reference(grid.geometry());
    Dynamics::Operators::GeneralizedBuoyancy buoyancy(grid.geometry());
    Core::Field<3> part("canonical_term_reference",
        {grid.get_local_total_points_z(),
            grid.get_local_total_points_y(),
            grid.get_local_total_points_x()});

    const std::array<const char*, 3> equations = {"xi", "eta", "zeta"};
    const std::array<const char*, 12> protected_fields = {"xi_con",
        "eta_con",
        "zeta",
        "zeta_con",
        "xi",
        "eta",
        "u_con",
        "v_con",
        "u",
        "v",
        "w",
        "th"};

    // This reference checks orchestration/representation, not a second
    // independent discretization of the already-tested numerical operators.
    const auto verify = [&](const auto& evaluate, const std::string& label) {
        const std::size_t slot = state.get_step() % 2;
        std::array<Values, 12> before;
        for (std::size_t n = 0; n < protected_fields.size(); ++n) {
            before[n] = snapshot(state.get_field<3>(protected_fields[n]));
        }

        std::array<Values, 3> expected, magnitudes, inactive;
        for (std::size_t n = 0; n < equations.size(); ++n) {
            const std::string name(equations[n]);
            for (const auto term : {Vorticity::Term::Transport,
                     Vorticity::Term::Stretching,
                     Vorticity::Term::Twisting}) {
                part.set_to_zero();
                reference.add_from_canonical_state(state, grid, params, part, name, term);
                const auto values = snapshot(part);
                if (expected[n].empty()) {
                    expected[n].assign(values.size(), real(0));
                    magnitudes[n].assign(values.size(), real(0));
                }
                for (std::size_t p = 0; p < values.size(); ++p) {
                    require(std::isfinite(values[p]), label + ": nonfinite reference");
                    expected[n][p] += values[p];
                    magnitudes[n][p] += std::abs(values[p]);
                }
            }
            require(*std::max_element(magnitudes[n].begin(), magnitudes[n].end()) > real(1e-20),
                label + ": ineffective zero tendency fixture for " + name);
            // Active history must be replaced, while the other AB2 slot must
            // stay bitwise intact. Sentinels also detect whole-array rescaling.
            for (std::size_t history = 0; history < 2; ++history) {
                Kokkos::deep_copy(state.get_field<3>("d_" + name + "_" + std::to_string(history))
                                      .get_mutable_device_data(),
                    real(1e-9) * real(17 + n + 3 * history));
            }
            inactive[n] =
                snapshot(state.get_field<3>("d_" + name + "_" + std::to_string(1 - slot)));
        }
        evaluate();
        Kokkos::fence();

        for (std::size_t n = 0; n < protected_fields.size(); ++n) {
            require(bitwise_equal(before[n], snapshot(state.get_field<3>(protected_fields[n]))),
                label + ": tendency evaluation modified " + protected_fields[n]);
        }

        const Real tolerance = real(256) * std::numeric_limits<Real>::epsilon();
        std::array<Values, 3> active;
        for (std::size_t n = 0; n < equations.size(); ++n) {
            const std::string name(equations[n]);
            active[n] = snapshot(state.get_field<3>("d_" + name + "_" + std::to_string(slot)));
            require(bitwise_equal(inactive[n],
                        snapshot(state.get_field<3>("d_" + name + "_" + std::to_string(1 - slot)))),
                label + ": inactive AB2 history was changed for " + name);
            for (std::size_t p = 0; p < active[n].size(); ++p) {
                const Real scale = std::max(magnitudes[n][p], real(1e-30));
                require(std::isfinite(active[n][p]) &&
                            std::abs(active[n][p] - expected[n][p]) <= tolerance * scale,
                    label + ": incorrect canonical AB2 tendency for " + name);
            }
        }
        return active;
    };

    const auto fill_canonical_fe = [&](std::size_t component) {
        const std::string name(equations[component]);
        auto& fe = state.get_field<3>("fe_tendency_" + name);
        fe.set_to_zero();

        // These are valid generalized canonical sources even though the dry
        // barotropic jet production configuration intentionally does not enable them.
        reference
            .add_from_canonical_state(state, grid, params, fe, name, Vorticity::Term::Planetary);

        if (component < 2) {
            const int h = grid.get_halo_cells();
            const int end = grid.get_local_total_points_z() - h - 1;
            if (component == 0) {
                buoyancy.add_xi_tendency(state.get_field<3>("th"),
                    state.get_field<1>("thbar"),
                    params.gravity,
                    fe,
                    h,
                    end);
            }
            else {
                buoyancy.add_eta_tendency(state.get_field<3>("th"),
                    state.get_field<1>("thbar"),
                    params.gravity,
                    fe,
                    h,
                    end);
            }
        }
    };

    for (std::size_t slot = 0; slot < 3; ++slot) {
        state.set_step(slot);
        fill_inputs(state, grid, params, 1);
        const std::string label = "AB2 slot " + std::to_string(slot);
        const auto direct = [&]() {
            core.calculate_vorticity_tendencies();
        };
        verify(direct, label + " warmup");
        verify(direct, label + " repeat");
        {
#if defined(KOKKOS_ENABLE_CUDA)
            // Host-selected AB2 parity is fixed in a captured graph. Capture one
            // graph for each parity; do not claim replay dynamically reads step_.
            CapturedTendency graph;
            graph.capture(core);
#endif
            for (int version : {2, 3}) {
                fill_inputs(state, grid, params, version);
#if defined(KOKKOS_ENABLE_CUDA)
                const auto replay = verify([&]() {
                    graph.run();
                }, label + " replay");
                const auto ordinary = verify(direct, label + " changed-input direct");
                for (std::size_t n = 0; n < replay.size(); ++n) {
                    require(bitwise_equal(replay[n], ordinary[n]),
                        label + ": graph/direct tendency mismatch");
                }
#else
                verify(direct, label + " changed-input direct");
#endif
            }
        } // Destroy parity graph before AB2 swaps prognostic storage.

        // Test the real NumericalMethod/TimeIntegrator consumer. Physics caches
        // are deliberately unrelated and must not be used as update targets.
        verify(direct, label + " before mixed AB2/FE advance");
        const int h = grid.get_halo_cells(), nz = dims[0], ny = dims[1], nx = dims[2];
        const int top = nz - h - 1;
        const Real dt = real(0.5), tolerance = real(256) * std::numeric_limits<Real>::epsilon();
        const auto physical_xi = snapshot(state.get_field<3>("xi"));
        const auto physical_eta = snapshot(state.get_field<3>("eta"));
        for (std::size_t n = 0; n < equations.size(); ++n) {
            const std::string name(equations[n]);
            const std::string target_name = n == 0 ? "xi_con" : n == 1 ? "eta_con" : "zeta";
            auto& target = state.get_field<3>(target_name);
            auto& previous = state.get_field<3>(target_name + "_m");
            const auto old = snapshot(target);
            const auto now =
                snapshot(state.get_field<3>("d_" + name + "_" + std::to_string(slot % 2)));
            const auto prev =
                snapshot(state.get_field<3>("d_" + name + "_" + std::to_string(1 - slot % 2)));
            fill_canonical_fe(n);
            const auto fe = snapshot(state.get_field<3>("fe_tendency_" + name));

            // Production configuration remains legal AB2-only barotropic jet. This
            // isolated integrator verifies that an additional canonical FE
            // group is consumed without touching physical compatibility fields.
            Dynamics::TimeIntegrator mixed_integrator(name, true, true);
            mixed_integrator.step(state, grid, params, dt, target, &previous);
            const auto advanced = snapshot(target);
            require(bitwise_equal(old, snapshot(previous)),
                label + ": AB2 previous state lost canonical storage ownership");
            for (int k = (n == 2 ? top : h); k < (n == 2 ? top + 1 : top); ++k) {
                for (int j = h; j < ny - h; ++j) {
                    for (int i = h; i < nx - h; ++i) {
                        const std::size_t p = (static_cast<std::size_t>(k) * ny + j) * nx + i;
                        const Real ab =
                            slot == 0 ? now[p] : real(1.5) * now[p] - real(.5) * prev[p];
                        const Real expected_value = (old[p] + dt * ab) + dt * fe[p];
                        const Real scale = std::max({std::abs(old[p]),
                            std::abs(dt * ab),
                            std::abs(dt * fe[p]),
                            real(1e-30)});
                        require(std::isfinite(advanced[p]) &&
                                    std::abs(advanced[p] - expected_value) <= tolerance * scale,
                            label + ": mixed AB2/FE update is not canonical");
                    }
                }
            }
        }
        require(bitwise_equal(physical_xi, snapshot(state.get_field<3>("xi"))) &&
                    bitwise_equal(physical_eta, snapshot(state.get_field<3>("eta"))),
            label + ": integration wrote physical compatibility fields");
    }

    // Exercise the representation boundary with real periodic/wall halos.
    // Poison the destination before each conversion: a round trip through
    // interior-only transforms otherwise hides stale values in both caches.
    for (int version : {1, 2}) {
        const int nz = dims[0], ny = dims[1], nx = dims[2];
        const auto xi = state.get_field<3>("xi").get_mutable_device_data();
        const auto eta = state.get_field<3>("eta").get_mutable_device_data();
        Kokkos::parallel_for("SetPhysicalVorticityForHaloRoundTrip",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                xi(k, j, i) =
                    real(1e-4) * version * (real(1) + real(.1) * k + real(.02) * j + real(.03) * i);
                eta(k, j, i) = -real(2e-4) * version *
                               (real(1) + real(.03) * k + real(.01) * j + real(.02) * i);
            });
        auto& xi_field = state.get_field<3>("xi");
        auto& eta_field = state.get_field<3>("eta");
        halo.exchange_multiple_halos(std::vector<Core::Field<3>*>{&xi_field, &eta_field});
        for (auto* field : {&xi_field, &eta_field}) {
            boundary.apply_horizontal_bcs(*field);
            boundary.apply_vorticity_bc(*field);
        }
        const auto expected_xi = snapshot(xi_field);
        const auto expected_eta = snapshot(eta_field);
        for (const char* name : {"xi_con", "eta_con", "zeta_con"}) {
            Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), real(-999));
        }
        core.sync_contravariant_vorticity_from_physical();
        require(bitwise_equal(snapshot(state.get_field<3>("zeta")),
                    snapshot(state.get_field<3>("zeta_con"))),
            "vertical component synchronization omitted halos");
        const auto canonical_xi = snapshot(state.get_field<3>("xi_con"));
        const auto canonical_eta = snapshot(state.get_field<3>("eta_con"));
        Kokkos::deep_copy(xi, real(-999));
        Kokkos::deep_copy(eta, real(-999));
        core.sync_physical_horizontal_vorticity_from_contravariant();
        const auto actual_xi = snapshot(xi_field);
        const auto actual_eta = snapshot(eta_field);
        const Real tolerance = real(8) * std::numeric_limits<Real>::epsilon();
        for (std::size_t p = 0; p < expected_xi.size(); ++p) {
            require(std::abs(actual_xi[p] - expected_xi[p]) <=
                            tolerance * std::abs(expected_xi[p]) &&
                        std::abs(actual_eta[p] - expected_eta[p]) <=
                            tolerance * std::abs(expected_eta[p]),
                "physical/canonical vorticity round trip left stale interior or halo values");
        }
        require(bitwise_equal(canonical_xi, snapshot(state.get_field<3>("xi_con"))) &&
                    bitwise_equal(canonical_eta, snapshot(state.get_field<3>("eta_con"))),
            "physical export modified canonical prognostic storage");
    }

    {
        const int h = grid.get_halo_cells();
        const int top = dims[0] - h - 1;
        const int j = h + 2, i = h + 2;
        const auto& geom = grid.geometry();
        const Real dx = geom.dq1(), dy = geom.dq2();
        const auto gu = geom.device_view(Core::Geometry::HorizontalLocation::U);
        const auto gv = geom.device_view(Core::Geometry::HorizontalLocation::V);
        for (auto name : {"rhobar", "rhobar_up"}) {
            Kokkos::deep_copy(state.get_field<1>(name).get_mutable_device_data(), real(1));
        }
        for (auto name : {"u_con", "v_con"}) {
            state.get_field<3>(name).set_to_zero();
        }
        Kokkos::deep_copy(params.rdz, real(1));
        Kokkos::deep_copy(state.get_field<3>("zeta").get_mutable_device_data(), real(0.25));
        Kokkos::deep_copy(state.get_field<3>("xi_con").get_mutable_device_data(), real(0.125));
        Kokkos::deep_copy(state.get_field<3>("eta_con").get_mutable_device_data(), real(0.0625));
        const auto w = state.get_field<3>("w").get_mutable_device_data();
        Kokkos::parallel_for("SetTwistingW",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {dims[0], dims[1], dims[2]}),
            KOKKOS_LAMBDA(int k, int y, int x) {
                w(k, y, x) = k < top ? Real(2 * x + y) : real(0);
            });
        const Real ref[] = {real(0), real(0),
            real(0.5) * (real(0.125) * real(2) / dx - std::cos(dy / 2) * real(0.0625) / dy)};
        for (int n = 0; n < 3; ++n) {
            part.set_to_zero();
            reference.add_from_canonical_state(
                state, grid, params, part, equations[n], Vorticity::Term::Twisting);
            const Real value = part.get_host_data()(n == 2 ? top : h + 1, j, i);
            require(std::abs(value - ref[n]) <= real(128) * std::numeric_limits<Real>::epsilon() *
                        std::abs(ref[n]), "wrong RLL twisting with zero horizontal velocity");
        }

        // With unit density, constant vorticity and no horizontal flow,
        // vertical transport and stretching must cancel locally at the lid.
        Kokkos::deep_copy(state.get_field<2>("f_2d").get_mutable_device_data(), real(0.25));
        for (bool planetary : {false, true}) {
            part.set_to_zero();
            if (!planetary) {
                reference.add_from_canonical_state(
                    state, grid, params, part, "zeta", Vorticity::Term::Transport);
            }
            reference.add_from_canonical_state(state, grid, params, part, "zeta",
                planetary ? Vorticity::Term::Planetary : Vorticity::Term::Stretching);
            const auto residual = part.get_host_data();
            for (int y = h; y < dims[1] - h; ++y) {
                for (int x = h; x < dims[2] - h; ++x) {
                    const Real scale = real(0.25) * (2 * x + y + real(1.5));
                    require(std::abs(residual(top, y, x)) <=
                            32 * std::numeric_limits<Real>::epsilon() * scale,
                        "top vertical transport and stretching are inconsistent");
                }
            }
        }

        const auto u = state.get_field<3>("u_con").get_mutable_device_data();
        const auto v = state.get_field<3>("v_con").get_mutable_device_data();
        const auto xi = state.get_field<3>("xi_con").get_mutable_device_data();
        const auto eta = state.get_field<3>("eta_con").get_mutable_device_data();
        const auto zeta = state.get_field<3>("zeta").get_mutable_device_data();
        // In the interior, J v is independent of latitude and w is independent of z.
        // With u = 0, even a nonzero curl must give exactly zero xi twisting.
        Kokkos::parallel_for("RLLMeridionalFlow",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {dims[0], dims[1], dims[2]}),
            KOKKOS_LAMBDA(int k, int y, int x) {
                const Real inv_j = gv.inv_sqrt_g(y, x);
                v(k, y, x) = x * inv_j;
                xi(k, y, x) = inv_j / dy;
                eta(k, y, x) = 2 * gu.inv_sqrt_g(y, x) / dx;
                zeta(k, y, x) = gv.g_cov.a22(y, x) * inv_j * inv_j / dx;
            });
        part.set_to_zero();
        reference.add_from_canonical_state(
            state, grid, params, part, "xi", Vorticity::Term::Twisting);
        const auto twist = part.get_host_data();
        for (int y = h; y < dims[1] - h; ++y) {
            require(twist(h + 1, y, i) == real(0), "spurious xi twisting with u = 0");
        }

        // Test the staggered product rule with curl-consistent shear, including w = 0.
        for (int scale : {0, 1}) {
            Kokkos::parallel_for("RLLVerticalShear",
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {dims[0], dims[1], dims[2]}),
                KOKKOS_LAMBDA(int k, int y, int x) {
                    const Real du = (y + 1) / dx, dv = (3 * x + 1) / dy;
                    u(k, y, x) = k * du / gu.g_cov.a11(y, x);
                    v(k, y, x) = k * dv / gv.g_cov.a22(y, x);
                    w(k, y, x) = k < top ? Real(scale * (2 * x + y)) : real(0);
                    xi(k, y, x) = (scale / dy - dv) * gv.inv_sqrt_g(y, x);
                    eta(k, y, x) = (2 * scale / dx - du) * gu.inv_sqrt_g(y, x);
                });
            part.set_to_zero();
            reference.add_from_canonical_state(
                state, grid, params, part, "zeta", Vorticity::Term::Twisting);
            const auto result = part.get_host_data();
            for (int y = h; y < dims[1] - h; ++y) {
                const Real radius = real(6371220);
                const Real phi = (y - h + 1 - (dims[1] - 2 * h) / 2) * dy;
                const Real jac = radius * radius * std::cos(phi);
                for (int x = h; x < dims[2] - h; ++x) {
                    const Real xw = (scale - 3 * x - 1) / dy, xe = xw - 3 / dy;
                    const Real ys = (2 * scale - y - 1) / dx, yn = ys - 1 / dx;
                    const Real wz = scale * (2 * x + y + real(1.5));
                    const Real div = (xe - xw) / dx - (yn - ys) / dy;
                    const Real flux = (xe * (wz + scale) - xw * (wz - scale)) / dx -
                        (yn * (wz + real(0.5) * scale) - ys * (wz - real(0.5) * scale)) / dy;
                    const Real actual = 2 * jac * result(top, y, x) + wz * div;
                    require(std::abs(actual - flux) <= 128 * std::numeric_limits<Real>::epsilon() *
                                (std::abs(flux) + std::abs(wz * div)),
                        "RLL lid twisting violates the vorticity flux product rule");
                }
            }
        }

        // With stratified density, f/rho varies vertically even though f does not.
        // Both signs of w must leave only the horizontal flux of f at the lid.
        auto rho = state.get_field<1>("rhobar").get_host_data();
        auto rho_up = state.get_field<1>("rhobar_up").get_host_data();
        for (int k = 0; k < dims[0]; ++k) {
            rho(k) = real(1) / (k + real(1));
            rho_up(k) = real(1) / (k + real(1.5));
        }
        Kokkos::deep_copy(state.get_field<1>("rhobar").get_mutable_device_data(), rho);
        Kokkos::deep_copy(state.get_field<1>("rhobar_up").get_mutable_device_data(), rho_up);
        Kokkos::deep_copy(u, real(0));
        const auto f = state.get_field<2>("f_2d").get_mutable_device_data();
        for (int flow : {0, 1}) {
            Kokkos::parallel_for("LidPlanetaryFlux",
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {dims[1], dims[2]}),
                KOKKOS_LAMBDA(int y, int x) {
                    f(y, x) = Real(y);
                    v(top, y, x) = flow * gv.inv_sqrt_g(y, x);
                    w(top - 2, y, x) = real(0);
                    w(top - 1, y, x) = x % 4 < 2 ? real(1) : real(-1);
                });
            part.set_to_zero();
            reference.add_from_canonical_state(
                state, grid, params, part, "zeta", Vorticity::Term::Planetary);
            const auto actual = part.get_host_data();
            for (int y = h; y < dims[1] - h; ++y) {
                const Real phi = (y - h + 1 - (dims[1] - 2 * h) / 2) * dy;
                const Real jac = real(6371220) * real(6371220) * std::cos(phi);
                const Real expected = -flow / (jac * dy);
                for (int x = h; x < dims[2] - h; ++x) {
                    require(std::abs(actual(top, y, x) - expected) <=
                                128 * std::numeric_limits<Real>::epsilon() * std::abs(expected),
                        "top planetary tendency must equal the horizontal flux divergence alone");
                }
            }
        }
    }

    {
        const int h = grid.get_halo_cells(), k = h + 1;
        params.max_topo_idx = k;
        Kokkos::deep_copy(params.rdz, real(1));
        Kokkos::deep_copy(params.flex_height_coef_up.get_mutable_device_data(), real(1));
        for (auto name : {"rhobar", "rhobar_up"}) {
            Kokkos::deep_copy(state.get_field<1>(name).get_mutable_device_data(), real(1));
        }
        Kokkos::deep_copy(state.get_field<3>("zeta").get_mutable_device_data(), real(1));
        for (auto name : {"xi_con", "eta_con"}) {
            state.get_field<3>(name).set_to_zero();
        }

        // Unit zeta gives each of the four adjacent wind differences weight 1/4.
        for (bool first : {true, false}) {
            auto& wind = state.get_field<3>(first ? "u_con" : "v_con");
            auto& mask = state.get_field<3>(first ? "ITYPEU" : "ITYPEV");
            const auto values = wind.get_mutable_device_data();
            const auto open = mask.get_mutable_device_data();
            for (int blocked = 0; blocked < 4; ++blocked) {
                Kokkos::deep_copy(open, real(1));
                Kokkos::deep_copy(values, real(0));
                Kokkos::parallel_for("SetTerrainShear", 2, KOKKOS_LAMBDA(int n) {
                    const int y = first ? h + n : h - 1;
                    const int x = first ? h - 1 : h + n;
                    const bool solid = (blocked & (1 << n)) != 0;
                    open(k, y, x) = solid ? real(0) : real(1);
                    values(k, y, x) = solid ? real(99) : real(0);
                    values(k + 1, y, x) = real(4) * (n + 1);
                    values(k + 2, y, x) = real(8) * (n + 1);
                });
                part.set_to_zero();
                reference.add_from_canonical_state(state, grid, params, part,
                    first ? "xi" : "eta", Vorticity::Term::Twisting);
                const auto result = part.get_host_data();
                const Real sign = first ? real(1) : real(-1);
                require(result(k, h, h) == sign * (3 - blocked),
                    "terrain twisting must exclude only the blocked wind differences");
                require(result(k + 1, h, h) == sign * 3,
                    "terrain twisting must retain the first open shear above a step");
            }
            Kokkos::deep_copy(open, real(1));
        }
    }

    std::cout << "PASS: RLL tendency evaluation preserves prognostic state; "
                 "AB2 histories and isolated mixed AB2/FE explicit-target updates are canonical; "
                 "physical/canonical halo round trips passed";
#if defined(KOKKOS_ENABLE_CUDA)
    std::cout << "; changed-input graph replay passed";
#endif
    std::cout << '\n';
}

} // namespace

int
main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 1) {
        std::cerr << "test_rll_vorticity_tendency_state requires exactly one MPI rank\n";
        MPI_Finalize();
        return 2;
    }
    Kokkos::initialize(Kokkos::InitializationSettings().set_device_id(0));
    int result = 0;
#if defined(ENABLE_NCCL)
    ncclComm_t comm = nullptr;
#endif
    try {
        TemporaryConfig temporary;
#if defined(ENABLE_NCCL)
        ncclUniqueId id;
        require(ncclGetUniqueId(&id) == ncclSuccess, "NCCL unique id failed");
        require(ncclCommInitRank(&comm, 1, id, 0) == ncclSuccess, "NCCL initialization failed");
        run_test(temporary.write(), comm, Kokkos::Cuda().cuda_stream());
        run_test(temporary.write(true), comm, Kokkos::Cuda().cuda_stream());
#else
        run_test(temporary.write());
        run_test(temporary.write(true));
#endif
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
#if defined(ENABLE_NCCL)
    if (comm) {
        ncclCommDestroy(comm);
    }
#endif
    Kokkos::finalize();
    MPI_Finalize();
    return result;
}
