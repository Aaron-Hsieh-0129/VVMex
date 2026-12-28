#pragma once

#include "core/haloexchange/HaloExchanger.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>

namespace VVM::Dynamics {

// A symmetric geometric V-cycle for periodic Cartesian and bounded regular-latlon grids.
// Corrections have homogeneous boundary data even when the physical walls do not.
struct HorizontalMultigrid {
    using Field = Core::Field<2>;
    using Plane = Field::ViewType;
    using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<2>>;

    struct Views {
        Plane psi, chi;

        KOKKOS_INLINE_FUNCTION Real&
        operator()(int k, int j, int i) const {
            return k == 0 ? psi(j, i) : chi(j, i);
        }
    };

    struct Fields {
        Field psi, chi;

        Fields(int ny, int nx) : psi("mg_psi", {ny, nx}), chi("mg_chi", {ny, nx}) {}

        Views
        views() const {
            return {psi.get_device_data(), chi.get_device_data()};
        }
    };

    struct Tile {
        int h, nx, ny, x0, y0, global_y;
        bool local, periodic_y;

        KOKKOS_INLINE_FUNCTION int
        wrap(int index, int size) const {
            return index < h ? index + size : (index >= h + size ? index - size : index);
        }

        KOKKOS_INLINE_FUNCTION Real
        read(const Views& v, int k, int j, int i) const {
            if (!periodic_y) {
                const int y = y0 + j - h;
                // Psi sits on positive faces. Chi sits at centers and reflects at walls.
                if (k == 0 && (y < 0 || y >= global_y - 1)) {
                    return real(0);
                }
                if (y < 0) {
                    ++j;
                }
                if (y >= global_y) {
                    --j;
                }
            }
            // Distributed levels already have periodic faces and corners in their halos.
            if (local) {
                i = wrap(i, nx);
                if (periodic_y) {
                    j = wrap(j, ny);
                }
            }
            return v(k, j, i);
        }
    };

    struct Row {
        Real x, south, north, inverse;
    };

    Core::HaloExchanger& halo;
    MPI_Comm comm;
    Tile tile;
    bool use_cuda_graph = false;
    Policy cells;
    Fields rhs, first, second;
    Fields *u = &first, *tmp = &second;
    Kokkos::View<Row* [2]> rows;
    std::unique_ptr<HorizontalMultigrid> coarse;
    Kokkos::View<double***> assembled;

    HorizontalMultigrid(const Core::Grid& grid,
        Core::HaloExchanger& exchanger,
        int scale = 1,
        bool replicated = false)
        : halo(exchanger), comm(grid.get_comm()),
          tile{grid.get_halo_cells(),
              (replicated ? grid.get_global_points_x() : grid.get_local_physical_points_x()) /
                  scale,
              (replicated ? grid.get_global_points_y() : grid.get_local_physical_points_y()) /
                  scale,
              replicated ? 0 : grid.get_local_physical_start_x() / scale,
              replicated ? 0 : grid.get_local_physical_start_y() / scale,
              grid.get_global_points_y() / scale,
              replicated || grid.get_mpi_size() == 1,
              grid.horizontal_specification().topology.q2 == Core::HorizontalEdgeTopology::Periodic},
          cells({tile.h, tile.h}, {tile.h + tile.ny, tile.h + tile.nx}),
          rhs(tile.ny + 2 * tile.h, tile.nx + 2 * tile.h),
          first(tile.ny + 2 * tile.h, tile.nx + 2 * tile.h),
          second(tile.ny + 2 * tile.h, tile.nx + 2 * tile.h), rows("mg_rows", tile.ny) {
        const auto& geom = grid.horizontal_specification().geometry;
        const double dy = double(geom.dq2) * scale, ratio = double(geom.dq2) / geom.dq1;
        auto host = Kokkos::create_mirror_view(rows);
        for (int j = 0; j < tile.ny; ++j) {
            const int y = tile.y0 + j;
            for (int k = 0; k < 2; ++k) {
                auto& a = host(j, k);
                if (geom.kind == Core::Geometry::GeometryKind::Cartesian) {
                    // -L scaled by dy^2 has the same coefficients on both staggered grids.
                    a.x = real(ratio * ratio);
                    a.south = a.north = real(1);
                }
                else {
                    const double lat =
                        geom.regular_lat_lon.latitude_south_edge + (y + (k ? 0.5 : 1.0)) * dy;
                    a.x = real(ratio * ratio / std::cos(lat));
                    a.south = k && y == 0 ? real(0) : real(std::cos(lat - 0.5 * dy));
                    a.north = k && y == tile.global_y - 1 ? real(0) : real(std::cos(lat + 0.5 * dy));
                }
                a.inverse = real(1) / (2 * a.x + a.south + a.north);
            }
        }
        Kokkos::deep_copy(rows, host);

        const int gx = grid.get_global_points_x() / scale, gy = tile.global_y;
        if (!tile.local) {
            int dims[2], periods[2], coords[2];
            MPI_Cart_get(grid.get_cart_comm(), 2, dims, periods, coords);
            // Decide identically on every rank. Assemble before halving would
            // split a local tile, or once a replicated solve is inexpensive.
            const bool uneven = gx % (2 * dims[1]) || gy % (2 * dims[0]);
            const auto size = static_cast<size_t>(gx) * gy;
            if (uneven || (scale > 1 && size <= 32768)) {
                if (size > 262144) {
                    throw std::invalid_argument("Horizontal multigrid needs evenly coarsenable "
                                                "rank tiles until the grid has <= 262144 cells.");
                }
                assembled = decltype(assembled)("mg_global_rhs", 2, gy, gx);
                coarse = std::make_unique<HorizontalMultigrid>(grid, halo, scale, true);
                return;
            }
        }
        if (gx % 2 == 0 && gy % 2 == 0 && gx >= 4 && gy >= 4) {
            coarse = std::make_unique<HorizontalMultigrid>(grid, halo, scale * 2, tile.local);
        }
    }

    void
    exchange(Fields& v) const {
        if (!tile.local) {
            halo.exchange_multiple_halos({&v.psi, &v.chi}, 1);
        }
    }

    // Zero weight forms the residual for restriction. The initial sweep
    // starts from zero so no correction or ghost value survives reuse.
    void
    sweep(Real weight, bool initial = false) {
        if (!initial) {
#if defined(ENABLE_NCCL)
            // The five-point smoother only reads faces. Exchange both axes
            // in one group. Transfers between levels still need the corners.
            if (use_cuda_graph && !tile.local) {
                halo.exchange_face_halos(u->psi, u->chi, 1);
            }
            else
#endif
            {
                exchange(*u);
            }
        }
        const auto t = tile;
        const auto a = rows;
        const auto src = u->views(), dst = tmp->views(), b = rhs.views();
        Kokkos::parallel_for("HorizontalMGSweep", cells, KOKKOS_LAMBDA(int j, int i) {
            for (int k = 0; k < 2; ++k) {
                if (!t.periodic_y && k == 0 && t.y0 + j - t.h == t.global_y - 1) {
                    dst(k, j, i) = real(0);
                    continue;
                }
                const auto& c = a(j - t.h, k);
                Real v = 0, r = b(k, j, i);
                if (!initial) {
                    v = src(k, j, i);
                    r -= c.x * ((v - t.read(src, k, j, i - 1)) + (v - t.read(src, k, j, i + 1))) +
                         c.south * (v - t.read(src, k, j - 1, i)) +
                         c.north * (v - t.read(src, k, j + 1, i));
                }
                dst(k, j, i) = weight == 0 ? r : v + weight * c.inverse * r;
            }
        });
        if (weight != 0) {
            std::swap(u, tmp);
        }
    }

    // P^T with linear, periodic x interpolation. The usual 1/4 factor
    // cancels the change of scale in the rediscretized -J L * dq2^2.
    void
    restrict_residual() {
        exchange(*tmp);
        const auto t = tile;
        const auto src = tmp->views(), dst = coarse->rhs.views();
        Kokkos::parallel_for("HorizontalMGRestrict", coarse->cells, KOKKOS_LAMBDA(int j, int i) {
            const int y = 2 * j - t.h, x = 2 * i - t.h;
            for (int k = 0; k < 2; ++k) {
                Real value = 0;
                for (int d = -1; d <= 1; ++d) {
                    const int col = x + d;
                    const Real line =
                        k == 0
                            ? t.read(src, k, y + 1, col) +
                                  real(0.5) * (t.read(src, k, y, col) + t.read(src, k, y + 2, col))
                            : real(0.75) * (t.read(src, k, y, col) + t.read(src, k, y + 1, col)) +
                                  real(0.25) *
                                      (t.read(src, k, y - 1, col) + t.read(src, k, y + 2, col));
                    value += (d == 0 ? real(1) : real(0.5)) * line;
                }
                dst(k, j, i) = value;
            }
        });
    }

    void
    prolong() {
        coarse->exchange(*coarse->u);
        const auto c = coarse->tile;
        const auto src = coarse->u->views(), dst = u->views();
        Kokkos::parallel_for("HorizontalMGProlong", cells, KOKKOS_LAMBDA(int j, int i) {
            const int x = (i - c.h) / 2 + c.h, y = (j - c.h) / 2 + c.h;
            const bool odd = (j - c.h) % 2;
            for (int k = 0; k < 2; ++k) {
                const Real w = k ? real(0.75) : (odd ? real(1) : real(0.5));
                const int other = y + (odd ? 1 : -1);
                const Real left = w * c.read(src, k, y, x) + (1 - w) * c.read(src, k, other, x);
                const Real right =
                    w * c.read(src, k, y, x + 1) + (1 - w) * c.read(src, k, other, x + 1);
                dst(k, j, i) += (i - c.h) % 2 ? real(0.5) * (left + right) : left;
            }
        });
    }

    void
    replicated_cycle() {
        const auto all = assembled;
        const auto t = tile;
        const auto b = rhs.views(), global = coarse->rhs.views();
        Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), all, 0.0);
        Kokkos::parallel_for("HorizontalMGPack", cells, KOKKOS_LAMBDA(int j, int i) {
            for (int k = 0; k < 2; ++k) {
                all(k, t.y0 + j - t.h, t.x0 + i - t.h) = b(k, j, i);
            }
        });
#if defined(ENABLE_NCCL)
        halo.sum_device_doubles(all.data(), all.size());
#else
        Kokkos::fence();
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), all);
        if (MPI_Allreduce(MPI_IN_PLACE, host.data(), int(all.size()), MPI_DOUBLE, MPI_SUM, comm) !=
            MPI_SUCCESS) {
            throw std::runtime_error("Horizontal multigrid coarse-grid MPI_Allreduce failed.");
        }
        if (host.data() != all.data()) {
            Kokkos::deep_copy(all, host);
        }
#endif
        Kokkos::parallel_for("HorizontalMGAssemble", coarse->cells, KOKKOS_LAMBDA(int j, int i) {
            for (int k = 0; k < 2; ++k) {
                global(k, j, i) = real(all(k, j - t.h, i - t.h));
            }
        });
        coarse->cycle();
        const auto src = coarse->u->views(), dst = u->views();
        Kokkos::parallel_for("HorizontalMGScatter", cells, KOKKOS_LAMBDA(int j, int i) {
            for (int k = 0; k < 2; ++k) {
                dst(k, j, i) = src(k, t.y0 + j, t.x0 + i);
            }
        });
    }

    void
    cycle() {
        if (assembled.data()) {
            replicated_cycle();
            return;
        }
        // Fixed linear coarse approximation, symmetric on the Neumann quotient.
        if (!coarse) {
            for (int i = 0; i < 36; ++i) {
                sweep(real(0.75), i == 0);
            }
            return;
        }
        // Three Chebyshev-Jacobi weights on [0.1,2], reversed after correction.
        const Real w1 = real(1 / (1.05 + 0.95 * std::sqrt(0.75))), w2 = real(1 / 1.05),
                   w3 = real(1 / (1.05 - 0.95 * std::sqrt(0.75)));
        sweep(w1, true);
        sweep(w2);
        sweep(w3);
        sweep(0);
        restrict_residual();
        coarse->cycle();
        prolong();
        sweep(w3);
        sweep(w2);
        sweep(w1);
    }
};
} // namespace VVM::Dynamics
