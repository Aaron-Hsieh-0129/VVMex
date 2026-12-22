#include "utils/AdaptiveTimeStep.hpp"

#include <cstdio>
#include <limits>

using VVM::Utils::AdaptiveTimeStep;
using VVM::Utils::next_physics_time;

namespace {
void
check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template <class F>
void
reject(F f) {
    try {
        f();
    }
    catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected invalid step to be rejected");
}
} // namespace

int
main() {
    constexpr double end = 153 * 86400;
    const AdaptiveTimeStep step(20, 0.6, 5, end, 53);
    check(step.select(0, 10, 0, 0, 120) == 10.5, "growth");
    check(step.select(0, 20, 0, 0, 120) == 20, "maximum");
    check(step.select(0, 20, 0.075, 0, 120) == 8, "immediate Courant reduction");
    check(step.select(0, 20, 0.01, 0.1, 180) == 9, "explicit diffusion limit");
    check(step.select(0, 10, 0.01, 0.08, 120) == 10.5, "recovery with capped K");
    check(step.select(0, 20, 0.48, 0, 120) == 1.25, "minimum");
    check(step.select(99, 20, 0.01, 0, 120) >= 10, "avoid short tail");
    // CFL alone permits a 6 s step, but 5% growth from 5 s leaves a 0.75 s tail.
    check(step.select(114, 5, 0.06, 0, 120) == 3, "growth-limited interval needs two steps");
    reject([&] {
        step.select(0, 20, 0.5, 0, 120);
    });
    reject([&] {
        step.select(0, 20, 0, 1, 120);
    });
    reject([&] {
        step.select(0, 20, std::numeric_limits<double>::quiet_NaN(), 0, 120);
    });
    reject([&] {
        step.select(0, 20, 0, std::numeric_limits<double>::infinity(), 120);
    });
    reject([&] {
        AdaptiveTimeStep bad(20, 0.6, 0, end, 53);
    });
    reject([&] {
        AdaptiveTimeStep bad(20, 0.6, 5, end, 24);
    });
    check(std::isinf(next_physics_time(0, 20, 0, 0)), "physics off");
    check(next_physics_time(0, 20, 0, 1) == 20, "surface every base step");
    check(next_physics_time(20, 20, 0, 6) == 120, "aligned surface phase");
    check(next_physics_time(20, 20, 6, 0) == 120, "radiation phase");

    double t = 0, dt = 5;
    while (t < 600) {
        dt = step.select(t, dt, 0, 0.8 / dt, next_physics_time(t, 20, 6, 6));
        t += dt;
    }
    check(dt == 20 && t == 600, "recover to maximum across repeated physics events");

    t = 0;
    dt = 6;
    while (t < 600) {
        dt = step.select(t, dt, 0.6 / 5.95, 0.8 / dt, next_physics_time(t, 20, 6, 6));
        check(dt > 5 && dt <= 5.95, "the changing coefficient cap must not ratchet dt down");
        t += dt;
    }
    check(next_physics_time(120, 20, 6, 9) == 180, "different physics frequencies");

    t = 0;
    dt = 20;
    double output = 10800;
    int radiation = 0, surface = 0, records = 0;
    while (t < end) {
        if (std::fmod(t, 120) == 0) {
            ++radiation;
            ++surface;
        }
        const double event = std::min(output, next_physics_time(t, 20, 6, 6));
        const double adv = std::fmod(t, 7200) < 3600 ? 0.019 : 0.0467;
        const double diff = std::fmod(t, 1200) < 120 ? 0.094 : 0.021;
        const double next = step.select(t, dt, adv, diff, event);
        check(next >= 1.25 && next <= dt * 1.05 && next <= 20, "step bounds");
        check(next * adv <= 0.6 && next * diff <= 0.9, "stability bounds");
        dt = next;
        t += dt;
        check(t <= event, "missed scheduled time");
        if (t == output) {
            ++records;
            output += 10800;
        }
    }
    check(t == end && records == end / 10800, "output clock");
    check(radiation == end / 120 && surface == radiation, "physics clock");
    std::printf("PASS: %d outputs, %d radiation and %d surface updates\n",
        records,
        radiation,
        surface);
}
