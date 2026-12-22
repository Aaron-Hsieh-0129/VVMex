#pragma once

#include "core/Parameters.hpp"
#include "core/state/State.hpp"
#include <cstdio>
#include <stdexcept>

namespace VVM::Driver {

struct CourantMetric {
    Real rdx, rdy;
    Core::Geometry::GeometryField2D sec_lat;
    Core::ScalarView rdz;
    Kokkos::View<Real*> flex;

    CourantMetric(const Core::Grid& grid, const Core::Parameters& params)
        : rdz(params.rdz), flex(params.flex_height_coef_mid.get_device_data()) {
        const auto& geom = grid.horizontal_specification().geometry;
        if (geom.kind != Core::Geometry::GeometryKind::Cartesian &&
            geom.kind != Core::Geometry::GeometryKind::RegularLatLon) {
            throw std::invalid_argument("CFL estimates require a Cartesian or regular latitude-longitude grid.");
        }
        const Real radius = geom.kind == Core::Geometry::GeometryKind::Cartesian
            ? real(1) : geom.regular_lat_lon.radius;
        rdx = grid.get_global_points_x() > 1 ? real(1) / (radius * geom.dq1) : real(0);
        rdy = grid.get_global_points_y() > 1 ? real(1) / (radius * geom.dq2) : real(0);
        sec_lat = grid.geometry().device_view(Core::Geometry::HorizontalLocation::U)
                      .sqrt_g_g_contra.a11;
    }

    KOKKOS_INLINE_FUNCTION
    Real rate(int k, int j, int i, Real u, Real v, Real w) const {
        return Kokkos::abs(u) * rdx * sec_lat(j, i) + Kokkos::abs(v) * rdy +
               Kokkos::abs(w) * rdz() * flex(k);
    }
};

class StabilityDiagnostics {
public:
    enum class Stage { BeforeP3, AfterP3, BeforeWind, AfterWind };

private:
    enum Metric { Tmin, CFL, U, V, W, DU, DV, DW, Count };
    struct Peaks {
        Real value[Count];
        long long index[Count];

        // Keep an actual invalid sample in preference to any finite extremum.
        // Break ties by global cell so results are independent of reduction order.
        KOKKOS_INLINE_FUNCTION
        bool
        better(int m, Real x, long long cell) const {
            if (index[m] < 0) {
                return true;
            }
            const bool valid = Kokkos::isfinite(x), old_valid = Kokkos::isfinite(value[m]);
            if (valid != old_valid) {
                return !valid;
            }
            if (!valid || x == value[m]) {
                return cell < index[m];
            }
            return m == Tmin ? x < value[m] : x > value[m];
        }

        KOKKOS_INLINE_FUNCTION
        void
        add(int m, Real x, long long cell) {
            if (better(m, x, cell)) {
                value[m] = x;
                index[m] = cell;
            }
        }
    };

    using Snapshot = Kokkos::View<Real*** [3]>;
    struct Scan {
        using value_type = Peaks;
        Stage stage;
        int h, x0, y0, nx, ny;
        Real dt;
        CourantMetric metric;
        Kokkos::View<Real*> pi;
        Kokkos::View<Real***> th, u, v, w;
        Snapshot previous;

        KOKKOS_INLINE_FUNCTION
        void
        init(Peaks& result) const {
            for (int m = 0; m < Count; ++m) {
                result.index[m] = -1;
                result.value[m] = 0;
            }
        }

        KOKKOS_INLINE_FUNCTION
        void
        join(Peaks& result, const Peaks& src) const {
            for (int m = 0; m < Count; ++m) {
                if (src.index[m] >= 0) {
                    result.add(m, src.value[m], src.index[m]);
                }
            }
        }

        KOKKOS_INLINE_FUNCTION
        void
        operator()(int k, int j, int i, Peaks& result) const {
            const long long cell =
                (static_cast<long long>(k - h) * ny + y0 + j - h) * nx + x0 + i - h;
            // P3 packs all physical levels, including terrain-filled values.
            result.add(Tmin, th(k, j, i) * pi(k), cell);
            if (stage == Stage::BeforeP3 || stage == Stage::AfterP3) {
                return;
            }

            const Real wind[3] = {u(k, j, i), v(k, j, i), w(k, j, i)};
            const Real c = dt * metric.rate(k, j, i, wind[0], wind[1], wind[2]);
            result.add(CFL, c, cell);
            for (int a = 0; a < 3; ++a) {
                result.add(U + a, Kokkos::abs(wind[a]), cell);
                auto& old = previous(k - h, j - h, i - h, a);
                if (stage == Stage::BeforeWind) {
                    old = wind[a];
                }
                else {
                    result.add(DU + a, Kokkos::abs(wind[a] - old), cell);
                }
            }
        }
    };

    Snapshot previous_;
    Kokkos::View<Peaks> local_;
    Kokkos::View<Peaks*> all_;
    Kokkos::View<Peaks*>::HostMirror host_;

public:
    explicit StabilityDiagnostics(const Core::Grid& grid)
        : previous_(Kokkos::view_alloc(Kokkos::WithoutInitializing, "wind_before_recovery"),
              grid.get_local_physical_points_z(),
              grid.get_local_physical_points_y(),
              grid.get_local_physical_points_x()),
          local_("local_stability"), all_("rank_stability", grid.get_mpi_size()),
          host_(Kokkos::create_mirror_view(all_)) {}

    void
    report(Stage stage, const Core::State& state, const Core::Parameters& params, Real dt) {
        const auto& grid = state.get_grid();
        const int h = grid.get_halo_cells();
        const int nx = grid.get_global_points_x(), ny = grid.get_global_points_y();
        const Scan scan{stage,
            h,
            grid.get_local_physical_start_x(),
            grid.get_local_physical_start_y(),
            nx,
            ny,
            dt,
            CourantMetric(grid, params),
            state.get_field<1>("pibar").get_device_data(),
            state.get_field<3>("th").get_device_data(),
            state.get_field<3>("u").get_device_data(),
            state.get_field<3>("v").get_device_data(),
            state.get_field<3>("w").get_device_data(),
            previous_};
        Kokkos::parallel_reduce("StabilityExtrema",
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h, h, h},
                {grid.get_local_total_points_z() - h,
                    grid.get_local_total_points_y() - h,
                    grid.get_local_total_points_x() - h}),
            scan,
            local_);

        // Gather one small record per compute rank so rank zero can print
        // values and locations together, including when a sample is NaN.
#if defined(ENABLE_NCCL)
        Kokkos::fence();
        const auto status = ncclAllGather(local_.data(),
            all_.data(),
            sizeof(Peaks),
            ncclUint8,
            state.get_nccl_comm(),
            state.get_cuda_stream());
        if (status != ncclSuccess) {
            throw std::runtime_error(
                std::string("Stability gather: ") + ncclGetErrorString(status));
        }
        if (cudaStreamSynchronize(state.get_cuda_stream()) != cudaSuccess) {
            throw std::runtime_error("Stability gather synchronization failed.");
        }
        if (grid.get_mpi_rank() != 0) {
            return;
        }
        Kokkos::deep_copy(host_, all_);
#else
        Peaks local;
        Kokkos::deep_copy(local, local_);
        if (MPI_Gather(&local,
                sizeof(Peaks),
                MPI_BYTE,
                host_.data(),
                sizeof(Peaks),
                MPI_BYTE,
                0,
                grid.get_comm()) != MPI_SUCCESS) {
            throw std::runtime_error("Stability gather failed.");
        }
        if (grid.get_mpi_rank() != 0) {
            return;
        }
#endif
        const char* stages[] = {"before_p3", "after_p3", "before_wind", "after_wind"};
        const char* labels[] = {"Tmin_K", "CFL", "absU", "absV", "absW", "absDU", "absDV", "absDW"};
        std::printf("[Stability] step=%zu target_s=%.6g stage=%s",
            static_cast<size_t>(state.get_step()) + 1,
            double(state.get_time() + dt),
            stages[int(stage)]);
        for (int m = 0; m < Count; ++m) {
            int rank = 0;
            for (int r = 1; r < grid.get_mpi_size(); ++r) {
                if (host_(r).index[m] >= 0 &&
                    host_(rank).better(m, host_(r).value[m], host_(r).index[m])) {
                    rank = r;
                }
            }
            const auto id = host_(rank).index[m];
            if (id >= 0) {
                std::printf(" %s=%.7g@r%d(%lld,%lld,%lld)",
                    labels[m],
                    double(host_(rank).value[m]),
                    rank,
                    id / nx / ny,
                    id / nx % ny,
                    id % nx);
            }
        }
        std::printf("\n");
        std::fflush(stdout);
    }
};
} // namespace VVM::Driver
