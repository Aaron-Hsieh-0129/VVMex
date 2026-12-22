// Unit tests for VVM::Utils process scheduling (src/utils/ProcessScheduling.hpp).
//
// Header-only and free of Kokkos/MPI, so this runs on any machine -- no GPU,
// no ranks, no simulation.
//
// Reporting goes through <cstdio> rather than <iostream> on purpose. The NVHPC
// build compiles against the system GCC 13 headers while LD_LIBRARY_PATH puts
// GCC 11's libstdc++ first at run time, and that mismatch faults inside the
// ostream sentry. C stdio does not touch it.

#include "utils/ProcessScheduling.hpp"

#include <cstddef>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

int failures = 0;

void
check(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void
check_throws(void (*fn)(), const std::string& what) {
    try {
        fn();
    }
    catch (const std::runtime_error&) {
        return;
    }
    std::fprintf(stderr, "FAIL: %s (expected a runtime_error)\n", what.c_str());
    ++failures;
}

using VVM::Utils::interval_steps_from_frequency;
using VVM::Utils::is_process_step;

const std::vector<int> kIntervals = {1, 2, 3, 5, 15, 24, 120};

// ---------------------------------------------------------------------------
// The correct convention: 0, N, 2N, ...
// ---------------------------------------------------------------------------

void
test_step_zero_always_computes() {
    for (int n : kIntervals) {
        check(is_process_step(0, n),
            "step 0 must be a compute step for interval " + std::to_string(n));
    }
    // The reported configuration: dt_s 1.0, frequency_s 120.
    const int n = interval_steps_from_frequency(120.0, 1.0, "surface process");
    check(n == 120, "120 s at dt 1 s is 120 steps");
    check(is_process_step(0, n), "step 0 computes at a 120-step interval");
}

// Interval 1 means every step, including step 1.
void
test_interval_one_runs_every_step() {
    for (std::size_t step = 0; step < 10; ++step) {
        check(is_process_step(step, 1), "interval 1 computes at step " + std::to_string(step));
    }
    check(is_process_step(1, 1), "step 1 computes at a 1-step interval");
}

// The convention itself: compute at 0, N, 2N, ... and nowhere else.
void
test_multiples_only() {
    for (int n : kIntervals) {
        for (std::size_t step = 0; step < 500; ++step) {
            const bool expected = (step % static_cast<std::size_t>(n) == 0);
            check(is_process_step(step, n) == expected,
                "interval " + std::to_string(n) + " at step " + std::to_string(step) +
                    ": expected " + (expected ? "compute" : "skip"));
        }
        // ... and far from the origin, where an int/size_t mix-up would show.
        for (std::size_t k = 1; k <= 4; ++k) {
            const std::size_t big = 1000000 * k;
            check(is_process_step(big * static_cast<std::size_t>(n), n),
                "interval " + std::to_string(n) + " computes at a large multiple");
        }
    }

    // Nothing wraps at the top of the step counter either.
    check(is_process_step(std::numeric_limits<std::size_t>::max(), 1),
        "interval 1 computes at the maximum step");
}

// ---------------------------------------------------------------------------
// Interval validation.
// ---------------------------------------------------------------------------

// A zero or negative interval must never reach the modulo.
// Configuration validation rejects both, and the helper falls back to
// "every step" rather than dividing by zero if ever handed one anyway.
void
test_no_modulo_by_zero() {
    check(is_process_step(0, 0), "interval 0 falls back to every step");
    check(is_process_step(7, 0), "interval 0 falls back to every step (nonzero step)");
    check(is_process_step(7, -1), "negative interval falls back to every step");
    check(is_process_step(7, -120), "negative interval falls back to every step");
    check(is_process_step(std::numeric_limits<std::size_t>::max(), 0),
        "interval 0 is safe at the maximum step");
}

// interval_steps_from_frequency() is the only path that produces an interval,
// and it never returns anything below 1.
void
test_frequency_conversion() {
    struct Case {
        double freq_s;
        double dt_s;
        int steps;
    };
    const std::vector<Case> ok = {
        {1.0, 1.0, 1},
        {120.0, 1.0, 120},
        {3.0, 1.0, 3},
        {15.0, 1.0, 15},
        {120.0, 5.0, 24},
        {120.0, 8.0, 15},
        {600.0, 5.0, 120},
        {0.5, 0.5, 1},
    };
    for (const auto& c : ok) {
        const int steps = interval_steps_from_frequency(c.freq_s, c.dt_s, "test process");
        check(steps == c.steps,
            "frequency " + std::to_string(c.freq_s) + " s at dt " + std::to_string(c.dt_s) +
                " s is " + std::to_string(c.steps) + " steps, got " + std::to_string(steps));
        check(steps >= 1, "a converted interval is never below 1");
    }

    // frequency 0 used to pass the divisibility check (fmod(0, dt) == 0) and
    // round to 0 steps -- a modulo by zero on the first step.
    check_throws([] {
        interval_steps_from_frequency(0.0, 1.0, "test process");
    }, "frequency 0 s is rejected");
    check_throws([] {
        interval_steps_from_frequency(-120.0, 1.0, "test process");
    }, "a negative frequency is rejected");
    // Positive but under half a step: divides dt to within epsilon, rounds to 0.
    check_throws([] {
        interval_steps_from_frequency(1e-9, 1.0, "test process");
    }, "a frequency shorter than one step is rejected");
    // Unchanged from v1.0.0: not a whole multiple of dt.
    check_throws([] {
        interval_steps_from_frequency(1.5, 1.0, "test process");
    }, "a frequency that does not divide dt is rejected");
}

} // namespace

int
main() {
    test_step_zero_always_computes();
    test_interval_one_runs_every_step();
    test_multiples_only();
    test_no_modulo_by_zero();
    test_frequency_conversion();

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("process scheduling: all checks passed\n");
    return 0;
}
