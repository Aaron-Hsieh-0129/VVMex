#pragma once
#include "core/state/State.hpp"
#include "core/grid/Grid.hpp"
#include "core/Parameters.hpp"
#include "core/vvm_types.hpp"
#include "utils/ConfigurationManager.hpp"

namespace VVM {
namespace Dynamics {

class RandomForcing {
public:
    RandomForcing(const Utils::ConfigurationManager& config,
        const Core::Grid& grid,
        const Core::Parameters& params);

    void initialize(Core::State& state);
    bool apply(Core::State& state, size_t base_step);
    Real end_time() const { return end_time_; }

private:
    const Utils::ConfigurationManager& config_;
    const Core::Grid& grid_;
    const Core::Parameters& params_;
    bool enabled_;
    VVM::Real end_time_;
    VVM::Real amplitude_;
    int k_start_;
    int k_end_;
    int seed_;

    Core::FieldRef<3> th_ref_;
};

} // namespace Dynamics
} // namespace VVM
