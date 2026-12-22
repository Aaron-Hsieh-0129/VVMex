#ifndef VVM_UTILS_PROCESS_SCHEDULING_HPP
#define VVM_UTILS_PROCESS_SCHEDULING_HPP

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace VVM {
namespace Utils {

// Scheduling for processes that are called less often than every time step
// (radiation, surface). The intended convention is:
//
//     a process with an interval of N steps runs at absolute steps 0, N, 2N, ...
//
// Step 0 is always a compute step. That is not cosmetic: these processes own
// fields (surface fluxes, radiative heating) that the tendency code reads on
// every step, including the first. Phasing them to start at step 1 leaves those
// fields at their zero-initialised values for the whole first step.
//
// The phase is on the absolute step counter, so a restart at step S resumes the
// same schedule the run would have had without the restart.
//
inline bool
is_process_step(std::size_t step, int interval_in_steps) {
    // An interval that is not strictly positive must never reach the modulo:
    // 0 is a division by zero, and a negative int converts to a huge value in
    // the unsigned arithmetic below. interval_steps_from_frequency() already
    // rejects both at construction, so this guard only matters if a process is
    // ever scheduled without going through it. Falling back to "every step" is
    // the safe direction -- it can cost time, but it cannot skip physics.
    //
    // Interval 1 takes the same branch because every step is a compute step.
    if (interval_in_steps <= 1) {
        return true;
    }
    return step % static_cast<std::size_t>(interval_in_steps) == 0;
}

// Convert a calling frequency in seconds into a whole number of time steps.
// Rejects frequencies that are not a positive whole multiple of dt, so the
// interval handed to is_process_step() is always >= 1.
inline int
interval_steps_from_frequency(double frequency_s, double dt_s, const std::string& process_name) {
    const double epsilon = 1e-6;

    if (!(frequency_s > 0.0)) {
        throw std::runtime_error("Error: " + process_name +
                                 " calling frequency must be positive, got " +
                                 std::to_string(frequency_s) + " s.");
    }

    const double remainder = std::fmod(frequency_s, dt_s);
    if (remainder > epsilon && (dt_s - remainder) > epsilon) {
        throw std::runtime_error(
            "Error: " + process_name + " calling frequency can't be evenly divided by dt.");
    }

    const int steps = static_cast<int>(std::round(frequency_s / dt_s));
    if (steps < 1) {
        // frequency_s > 0 but under half a time step: it divides dt to within
        // epsilon yet rounds to zero.
        throw std::runtime_error(
            "Error: " + process_name + " calling frequency (" + std::to_string(frequency_s) +
            " s) is shorter than one time step (" + std::to_string(dt_s) + " s).");
    }
    return steps;
}

} // namespace Utils
} // namespace VVM

#endif // VVM_UTILS_PROCESS_SCHEDULING_HPP
