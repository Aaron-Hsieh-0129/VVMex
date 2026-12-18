#ifndef VVM_DYNAMICS_SPONGE_COEFFICIENT_HPP
#define VVM_DYNAMICS_SPONGE_COEFFICIENT_HPP

#include "core/vvm_types.hpp"

namespace VVM {
namespace Dynamics {

// Physical-height reference curve in sam_paper_sponge_reference.svg.
// The nonzero rate at the base is intentional; the rate is zero below it.
KOKKOS_INLINE_FUNCTION VVM::Real
sponge_damping_rate(const VVM::Real z,
    const VVM::Real base,
    const VVM::Real top,
    const VVM::Real base_timescale,
    const VVM::Real top_timescale) {
    if (z < base) {
        return real(0.);
    }
    if (z >= top) {
        return real(1.) / top_timescale;
    }
    const VVM::Real fraction = (z - base) / (top - base);
    return Kokkos::exp(fraction * Kokkos::log(base_timescale / top_timescale)) / base_timescale;
}

} // namespace Dynamics
} // namespace VVM

#endif // VVM_DYNAMICS_SPONGE_COEFFICIENT_HPP
