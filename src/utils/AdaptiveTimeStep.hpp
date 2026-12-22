#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace VVM::Utils {

inline double
next_physics_time(double time, double base, int radiation_steps, int surface_steps) {
    const auto next = [=](int steps) {
        if (steps == 0) {
            return std::numeric_limits<double>::infinity();
        }
        const double period = base * steps;
        return time + (period - std::fmod(time, period));
    };
    return std::min(next(radiation_steps), next(surface_steps));
}

class AdaptiveTimeStep {
public:
    AdaptiveTimeStep(double base, double target, double growth_pct, double end_time, int digits)
        : base_(base), target_(target), growth_(1 + growth_pct / 100),
          tick_(std::max(1.0 / 1024,
              std::ldexp(1.0, std::ilogb(std::max(end_time, base)) + 1 - digits))) {
        if (!(growth_pct > 0 && growth_pct <= 100)) {
            throw std::invalid_argument("variable_dt.max_step_increase_pct must be in (0, 100].");
        }
        if (tick_ > base_ / 16 * (growth_ - 1) || std::fmod(base_ / 16, tick_) != 0) {
            throw std::invalid_argument("Insufficient clock precision for gradual step growth.");
        }
    }

    double
    select(
        double time, double previous, double adv_rate, double diffusion_rate, double event) const {
        if (!std::isfinite(adv_rate) || adv_rate < 0 || !std::isfinite(diffusion_rate) ||
            diffusion_rate < 0) {
            throw std::runtime_error("Invalid wind or diffusivity at t=" + std::to_string(time));
        }
        const double adv = adv_rate > 0 ? target_ / adv_rate : base_;
        const double diff = diffusion_rate > 0 ? diffusion_target / diffusion_rate : base_;
        const double ceiling = std::min(base_, adv);
        const double request = std::min(previous * growth_, ceiling);
        const double remaining = event - time;
        // Check diffusion on every step. A cap proportional to 1/dt changes
        // as we grow, so do not extrapolate a nonbinding limit to future steps.
        const double step =
            diff < request ? align(diff, diff, remaining) : align(request, ceiling, remaining);
        if (!(step >= base_ / 16)) {
            throw std::runtime_error("Adaptive step below dt_s/16 at t=" + std::to_string(time) +
                                     ", advection limit=" + std::to_string(adv) +
                                     ", diffusion limit=" + std::to_string(diff) +
                                     ", time to event=" + std::to_string(remaining));
        }
        return step;
    }

    static constexpr double diffusion_target = 0.9;

private:
    double base_, target_, growth_, tick_;

    // Use binary ticks so P3, physics and output agree exactly on the clock.
    // Plan the last few steps as a ramp. Splitting only the last step in two
    // repeatedly resets dt at each output and can prevent recovery to dt_s.
    double
    align(double limit, double ceiling, double remaining) const {
        const auto round_down = [this](double dt) {
            return std::floor(dt / tick_) * tick_;
        };
        const double first = round_down(limit);
        if (remaining <= first) {
            return remaining;
        }
        if (first < base_ / 16 || remaining > 8 * ceiling) {
            return first;
        }

        if (ceiling < base_) {
            const double count = std::max(2.0, std::ceil(remaining / round_down(ceiling)));
            const double even = std::ceil(remaining / (count * tick_)) * tick_;
            return std::min(first, std::max(base_ / 16, even));
        }
        const auto advance = [&](double dt) {
            return round_down(std::min(dt * growth_, ceiling));
        };
        double dt = first, span = first;
        int count = 1;
        while (span < remaining && count < 8) {
            dt = advance(dt);
            span += dt;
            ++count;
        }
        if (span <= remaining) {
            return first;
        }

        // Smallest first step that can still reach the event in 'count' steps.
        double lo = base_ / 16, hi = first;
        while (lo < hi) {
            const double mid = round_down((lo + hi) / 2);
            double sum = mid;
            dt = mid;
            for (int i = 1; i < count; ++i) {
                dt = advance(dt);
                sum += dt;
            }
            if (sum >= remaining) {
                hi = mid;
            }
            else {
                lo = mid + tick_;
            }
        }
        return lo;
    }
};

} // namespace VVM::Utils
