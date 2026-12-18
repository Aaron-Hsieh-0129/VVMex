#ifndef VVM_PHYSICS_UNIT_HORIZONTAL_DIFFUSION_RATE_HPP
#define VVM_PHYSICS_UNIT_HORIZONTAL_DIFFUSION_RATE_HPP

#include "dynamics/operators/HorizontalFluxDivergence.hpp"

namespace VVM::Physics::detail {

// Bound half the absolute row sum by adding the face contributions.
// A normal difference has two weights of magnitude 1/dq. A transverse
// difference has four weights of magnitude 1/(4*dq).
struct UnitHorizontalDiffusionRate {
    using Geometry = Core::Geometry::HorizontalGeometryDeviceView;
    Kokkos::View<Dynamics::Operators::HorizontalFluxDivergenceDeviceView> divergence;
    int h, nx;

    KOKKOS_INLINE_FUNCTION static Real
    q1(const Geometry& g, int j, int i) {
        return g.g_contra_11(j, i) * g.rdq1 + real(0.5) * Kokkos::abs(g.g_contra_12(j, i)) * g.rdq2;
    }

    KOKKOS_INLINE_FUNCTION static Real
    q2(const Geometry& g, int j, int i) {
        return g.g_contra_22(j, i) * g.rdq2 + real(0.5) * Kokkos::abs(g.g_contra_21(j, i)) * g.rdq1;
    }

    KOKKOS_INLINE_FUNCTION void
    operator()(const int index, Real& maximum) const {
        const int i = h + index % nx;
        const int j = h + index / nx;
        const auto& d = divergence();
        const Real rates[4] = {
            d.at_t(j, i, q1(d.u, j, i), -q1(d.u, j, i - 1),
                q2(d.v, j, i), -q2(d.v, j - 1, i)),
            d.at_z(j, i, q1(d.v, j, i + 1), -q1(d.v, j, i),
                q2(d.u, j + 1, i), -q2(d.u, j, i)),
            d.at_u(j, i, q1(d.t, j, i + 1), -q1(d.t, j, i),
                q2(d.z, j, i), -q2(d.z, j - 1, i)),
            d.at_v(j, i, q1(d.z, j, i), -q1(d.z, j, i - 1),
                q2(d.t, j + 1, i), -q2(d.t, j, i))};
        for (int n = 0; n < 4; ++n) {
            const Real rate = !Kokkos::isfinite(rates[n]) || rates[n] < real(0.0)
                                  ? Kokkos::Experimental::infinity_v<Real> : rates[n];
            maximum = Kokkos::max(maximum, rate);
        }
    }
};

} // namespace VVM::Physics::detail

#endif
