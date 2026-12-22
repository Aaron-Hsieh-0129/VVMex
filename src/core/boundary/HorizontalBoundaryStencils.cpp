#include <cmath>
#include <stdexcept>

#include "core/boundary/HorizontalBoundaryStencils.hpp"

namespace VVM {
namespace Core {
namespace Boundary {

HorizontalBoundaryStencils::HorizontalBoundaryStencils(const Grid& grid) : grid_(grid) {

    const auto& horizontal = grid_.horizontal_specification();

    if (horizontal.ny > 1 && horizontal.topology.q2 != HorizontalEdgeTopology::Bounded) {
        throw std::invalid_argument("HorizontalBoundaryStencils requires bounded q2 topology.");
    }
}

void
HorizontalBoundaryStencils::fill_free_slip_zeta_halos(Field<3>& zeta,
    const Field<3>& u) const {
    if (grid_.geometry().kind() != Geometry::GeometryKind::RegularLatLon) {
        fill_positive_face_q2_homogeneous_dirichlet_halos(zeta);
        return;
    }
    const int h = grid_.get_halo_cells();
    if (h == 0 || grid_.get_global_points_y() == 1) return;
    const auto z = zeta.get_mutable_device_data();
    const auto wind = u.get_device_data();
    const int nz = z.extent(0), ny = z.extent(1), nx = z.extent(2);
    const auto gu = grid_.geometry().device_view(Geometry::HorizontalLocation::U);
    const auto gz = grid_.geometry().device_view(Geometry::HorizontalLocation::Z);
    const auto scale = gu.contravariant_to_physical.a11, g11 = gu.g_cov.a11;
    const auto jac = gz.sqrt_g, inv_jac = gz.inv_sqrt_g;
    const Real dy = grid_.geometry().dq2(), twice_cos = real(2) * std::cos(dy);
    for (int side = 0; side < 2; ++side) {
        if ((side == 0 && grid_.get_local_physical_start_y() != 0) ||
            (side == 1 && grid_.get_local_physical_end_y() != grid_.get_global_points_y() - 1)) {
            continue;
        }
        const int wall = side == 0 ? h - 1 : ny - h - 1;
        const int dir = side == 0 ? -1 : 1;
        // Keep metric views in kernel arguments during CUDA graph capture.
        Kokkos::parallel_for("FreeSlipWallCurl",
            Kokkos::Experimental::require(
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nz, h + side, nx}),
                Kokkos::Experimental::WorkItemProperty::HintLightWeight),
            KOKKOS_LAMBDA(int k, int d, int i) {
                // J zeta = d_lambda(v_cov) - d_phi(g11 u^1). Only u^1 is even.
                if (d == 0) {
                    const int j = side == 0 ? h : wall;
                    z(k, wall, i) = (g11(wall, i) - g11(wall + 1, i)) *
                        (wind(k, j, i) / scale(j, i)) * inv_jac(wall, i) / dy;
                    return;
                }
                const int in = wall - dir * d, out = wall + dir * d;
                // The last north Z halo extends half a cell past the final U row.
                const Real next = out + 1 < ny ? scale(out + 1, i)
                                                : twice_cos * scale(out, i) - scale(out - 1, i);
                const Real lower = wind(k, in, i) / scale(in, i);
                const Real upper = wind(k, in + 1, i) / scale(in + 1, i);
                const Real metric = (g11(in, i) - next * next) * lower +
                                    (g11(out, i) - g11(in + 1, i)) * upper;
                z(k, out, i) = (metric / dy - jac(in, i) * z(k, in, i)) * inv_jac(out, i);
            });
    }
}

void
HorizontalBoundaryStencils::fill_rll_eta_halos(Field<3>& eta,
    const Field<3>& w, Field<3>* physical) const {
    const int h = grid_.get_halo_cells();
    if (h == 0 || grid_.get_global_points_y() == 1) return;
    const auto e = eta.get_mutable_device_data(), wd = w.get_device_data();
    const auto shadow = physical ? physical->get_mutable_device_data() : Field<3>::ViewType();
    const auto gu = grid_.geometry().device_view(Geometry::HorizontalLocation::U);
    const auto jac = gu.sqrt_g, inv_jac = gu.inv_sqrt_g, g11 = gu.g_cov.a11;
    const auto scale = gu.contravariant_to_physical.a22;
    const Real rdx = real(1) / grid_.geometry().dq1();
    const int nz = e.extent(0), ny = e.extent(1), nx = e.extent(2);
    for (int side = 0; side < 2; ++side) {
        if ((side == 0 && grid_.get_local_physical_start_y() != 0) ||
            (side == 1 && grid_.get_local_physical_end_y() != grid_.get_global_points_y() - 1)) {
            continue;
        }
        Kokkos::parallel_for("FreeSlipWallEta",
            Kokkos::Experimental::require(
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nz, h, nx}),
                Kokkos::Experimental::WorkItemProperty::HintLightWeight),
            KOKKOS_LAMBDA(int k, int d, int i) {
                const int out = side == 0 ? h - 1 - d : ny - h + d;
                const int in = side == 0 ? h + d : ny - h - 1 - d;
                // J eta_con = d_lambda(w) - g11 d_z(u^1), with w and u^1 both even.
                const Real dw = i + 1 < nx ? (wd(k, in, i + 1) - wd(k, in, i)) * rdx : real(0);
                const Real ratio = g11(out, i) / g11(in, i);
                const Real value = (dw + ratio * (jac(in, i) * e(k, in, i) - dw)) * inv_jac(out, i);
                e(k, out, i) = value;
                if (shadow.data()) shadow(k, out, i) = scale(out, i) * value;
            });
    }
}

} // namespace Boundary
} // namespace Core
} // namespace VVM
