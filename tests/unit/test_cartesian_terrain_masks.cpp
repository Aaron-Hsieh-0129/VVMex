#include "core/initialization/Initializer.hpp"

#include <array>
#include <cstdio>

namespace {
using namespace VVM;

int
check_faces(Core::State& state, const Core::Grid& grid, Core::Initializer& init,
    Core::HaloExchanger& halo) {
    const int h = grid.get_halo_cells();
    const int nx = grid.get_local_total_points_x();
    const int ny = grid.get_local_total_points_y();
    const int nz = grid.get_local_total_points_z();
    const int x0 = grid.get_local_physical_start_x();
    const int y0 = grid.get_local_physical_start_y();
    const int gx = grid.get_global_points_x();
    const int gy = grid.get_global_points_y();

    // Steps rise across both periodic seams and internal partitions.
    const auto height = [=](int x, int y) {
        const int level = (x % 4 == 0 ? 1 : 0) + (y % 4 == 0 ? 2 : 0);
        return level == 0 ? 0 : h - 1 + level;
    };
    auto& terrain = state.get_field<2>("topo");
    auto z = terrain.get_host_data();
    for (int j = h; j < ny - h; ++j) {
        for (int i = h; i < nx - h; ++i) {
            z(j, i) = height(x0 + i - h, y0 + j - h);
        }
    }
    Kokkos::deep_copy(terrain.get_mutable_device_data(), z);
    halo.exchange_halos(terrain);
    init.initialize_topo();

    const auto w = state.get_field<3>("ITYPEW").get_host_data();
    const auto u = state.get_field<3>("ITYPEU").get_host_data();
    const auto v = state.get_field<3>("ITYPEV").get_host_data();
    const auto zu = state.get_field<2>("topou").get_host_data();
    const auto zv = state.get_field<2>("topov").get_host_data();
    std::array<int, 5> bad{};
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int x = (x0 + i - h + gx) % gx;
            const int y = (y0 + j - h + gy) % gy;
            const int here = height(x, y);
            const int east = height((x + 1) % gx, y);
            const int north = height(x, (y + 1) % gy);
            if (i >= h && i < nx - h && j >= h && j < ny - h) {
                bad[3] += zu(j, i) != (east > here ? east : 0);
                bad[4] += zv(j, i) != (north > here ? north : 0);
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
            bad[0], bad[1], bad[2], bad[3], bad[4]);
    }
    return bad != std::array<int, 5>{};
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
    int result;
    {
        VVM::Utils::ConfigurationManager config(argv[1]);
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
        result = check_faces(state, grid, init, halo);
#if defined(ENABLE_NCCL)
        ncclCommDestroy(comm);
#endif
    }
    Kokkos::finalize();
    MPI_Finalize();
    return result;
}
