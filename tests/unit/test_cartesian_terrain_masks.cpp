#include "core/initialization/Initializer.hpp"
#include "physics/turbulence/TurbulenceProcess.hpp"

#include <array>
#include <cstdio>

namespace {
using namespace VVM;

int
check_bottom_diffusion(Core::State& state,
    const Core::Grid& grid,
    Core::Parameters& params,
    const Utils::ConfigurationManager& config,
    Core::HaloExchanger& halo) {
    const int h = grid.get_halo_cells();
    Physics::TurbulenceProcess turbulence(config, grid, params, halo, state);
    turbulence.initialize(state);
    for (const auto* name : {"rhobar", "rhobar_up"}) {
        Kokkos::deep_copy(state.get_field<1>(name).get_mutable_device_data(), real(1));
    }
    for (const auto* name : {"RKM", "RKH", "RKZ", "RKQ"}) {
        Kokkos::deep_copy(state.get_field<3>(name).get_mutable_device_data(), real(1));
    }
    Kokkos::deep_copy(params.flex_height_coef_mid.get_mutable_device_data(), real(1));
    Kokkos::deep_copy(params.flex_height_coef_up.get_mutable_device_data(), real(1));

    // A pulse at h-1 isolates the downward stencil at the first physical level.
    int bad = 0;
    for (const std::string name : {"th", "xi", "eta"}) {
        auto field = state.get_field<3>(name).get_mutable_device_data();
        Kokkos::deep_copy(field, real(0));
        Kokkos::deep_copy(Kokkos::subview(field, h - 1, Kokkos::ALL(), Kokkos::ALL()), real(1));
        auto& tendency = state.get_field<3>("fe_tendency_" + name);
        turbulence.calculate_tendencies<3>(state, name, tendency);
        const auto result = tendency.get_host_data();
        const auto mask =
            state.get_field<3>(name == "th"   ? "ITYPEW"
                               : name == "xi" ? "ITYPEV"
                                              : "ITYPEU")
                .get_host_data();
        for (int j = h; j < grid.get_local_total_points_y() - h; ++j) {
            for (int i = h; i < grid.get_local_total_points_x() - h; ++i) {
                bad += mask(h, j, i) ? !(result(h, j, i) > 0) : result(h, j, i) != 0;
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, grid.get_comm());
    if (grid.get_mpi_rank() == 0) {
        std::printf("Cartesian bottom diffusion mismatches (h=%d): %d\n", h, bad);
    }
    return bad != 0;
}

int
check_faces(Core::State& state,
    const Core::Grid& grid,
    Core::Initializer& init,
    Core::HaloExchanger& halo) {
    const int h = grid.get_halo_cells();
    const int nx = grid.get_local_total_points_x();
    const int ny = grid.get_local_total_points_y();
    const int nz = grid.get_local_total_points_z();
    const int x0 = grid.get_local_physical_start_x();
    const int y0 = grid.get_local_physical_start_y();
    const int gx = grid.get_global_points_x();
    const int gy = grid.get_global_points_y();

    const bool cartesian = grid.geometry().kind() == Core::Geometry::GeometryKind::Cartesian;
    const bool bounded =
        grid.horizontal_specification().topology.q2 == Core::HorizontalEdgeTopology::Bounded;
    const auto row = [=](int y) {
        if (!bounded) {
            return (y + gy) % gy;
        }
        return y < 0 ? -1 - y : (y >= gy ? 2 * gy - 1 - y : y);
    };

    // Steps rise across both periodic seams and internal partitions.
    const auto height = [=](int x, int y) {
        const int step = bounded && (y == 1 || y == gy - 2) ? 4 : (y % 4 == 0 ? 2 : 0);
        const int level = (x % 4 == 0 ? 1 : 0) + step;
        return level == 0 ? 0 : h - 1 + level;
    };
    auto& terrain = state.get_field<2>("topo");
    auto z = terrain.get_host_data();
    for (int j = h; j < ny - h; ++j) {
        for (int i = h; i < nx - h; ++i) {
            const int level = height(x0 + i - h, y0 + j - h);
            z(j, i) = cartesian && level == 0 && (i + j) % 2 ? h - 1 : level;
        }
    }
    Kokkos::deep_copy(terrain.get_mutable_device_data(), z);
    halo.exchange_halos(terrain);
    if (bounded) {
        Core::Boundary::HorizontalBoundaryStencils(grid).fill_centered_q2_neumann_halos(terrain);
    }
    init.initialize_topo();
    init.finalize_mapped_terrain_masks();

    const auto w = state.get_field<3>("ITYPEW").get_host_data();
    const auto u = state.get_field<3>("ITYPEU").get_host_data();
    const auto v = state.get_field<3>("ITYPEV").get_host_data();
    const auto zu = state.get_field<2>("topou").get_host_data();
    const auto zv = state.get_field<2>("topov").get_host_data();
    std::array<int, 5> bad{};
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int x = (x0 + i - h + gx) % gx;
            const int y = row(y0 + j - h);
            const int here = height(x, y);
            const int east = height((x + 1) % gx, y);
            const int north = height(x, row(y0 + j - h + 1));
            if (i >= h && i < nx - h && j >= h && j < ny - h) {
                bad[3] += zu(j, i) != (east > here ? east : 0);
                bad[4] += zv(j, i) != (north > here ? north : 0);
            }
            if (cartesian) {
                bad[0] += w(h - 1, j, i) != 1;
                bad[1] += u(h - 1, j, i) != 1;
                bad[2] += v(h - 1, j, i) != 1;
            }
            for (int k = h; k < nz - h; ++k) {
                bad[0] += w(k, j, i) != (k > here);
                bad[1] += u(k, j, i) != (k > here && k > east);
                bad[2] += v(k, j, i) != (k > here && k > north);
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, bad.data(), 5, MPI_INT, MPI_SUM, grid.get_comm());
    if (grid.get_mpi_rank() == 0) {
        std::printf("Terrain mismatches including halos: W=%d U=%d V=%d topou=%d topov=%d\n",
            bad[0],
            bad[1],
            bad[2],
            bad[3],
            bad[4]);
    }
    return bad != std::array<int, 5>{};
}

int
check_reapplied_terrain(Core::State& state, const Core::Grid& grid, Core::Initializer& init) {
    init.initialize_state();
    const auto topo = state.get_field<2>("topo").get_host_data();
    const auto w = state.get_field<3>("ITYPEW").get_host_data();
    const int h = grid.get_halo_cells();
    const auto p = state.get_field<1>("pbar").get_host_data();
    const auto pu = state.get_field<1>("pbar_up").get_host_data();
    int bad = pu(h - 1) != p(h - 1);
    for (int j = h; j < grid.get_local_total_points_y() - h; ++j) {
        for (int i = h; i < grid.get_local_total_points_x() - h; ++i) {
            int k = h;
            while (k < grid.get_local_total_points_z() - h && !w(k, j, i)) {
                ++k;
            }
            bad += topo(j, i) + 1 != k;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, grid.get_comm());
    if (grid.get_mpi_rank() == 0) {
        std::printf("Terrain mismatches after reapplying spatial fields: %d\n", bad);
    }
    return bad != 0;
}
} // namespace

int
main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <config.json>\n", argv[0]);
        return 2;
    }
    MPI_Init(&argc, &argv);
    Kokkos::initialize(Kokkos::InitializationSettings().set_device_id(0));
    int result = 0;
    for (int arg = 1; arg < argc; ++arg) {
        VVM::Utils::ConfigurationManager config(argv[arg]);
        VVM::Core::Grid grid(config, MPI_COMM_WORLD);
        VVM::Core::Parameters params(config, grid);
#if defined(ENABLE_NCCL)
        int size;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        ncclUniqueId id;
        if (grid.get_mpi_rank() == 0) {
            ncclGetUniqueId(&id);
        }
        MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
        ncclComm_t comm;
        ncclCommInitRank(&comm, size, id, grid.get_mpi_rank());
        const auto stream = Kokkos::Cuda().cuda_stream();
        VVM::Core::State state(config, params, grid, comm, stream);
        VVM::Core::HaloExchanger halo(config, grid, comm, stream);
#else
        VVM::Core::State state(config, params, grid);
        VVM::Core::HaloExchanger halo(grid);
#endif
        VVM::Core::Initializer init(config, grid, params, state, halo);
        if (config.get_value<bool>("initial_conditions.reapply_spatial_initial_conditions",
                false)) {
            result |= check_reapplied_terrain(state, grid, init);
        }
        else {
            result |= check_faces(state, grid, init, halo);
            if (grid.geometry().kind() == VVM::Core::Geometry::GeometryKind::Cartesian) {
                result |= check_bottom_diffusion(state, grid, params, config, halo);
            }
        }
#if defined(ENABLE_NCCL)
        ncclCommDestroy(comm);
#endif
    }
    Kokkos::finalize();
    MPI_Finalize();
    return result;
}
