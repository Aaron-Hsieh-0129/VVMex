#ifndef VVM_PHYSICS_SPONGE_LAYER_HPP
#define VVM_PHYSICS_SPONGE_LAYER_HPP

#include <memory>
#include <vector>
#include <string>
#include <Kokkos_Core.hpp>

#include "ImplicitMomentumSponge.hpp"
#include "core/configuration/SpongeProfile.hpp"
#include "core/state/State.hpp"
#include "core/grid/Grid.hpp"
#include "core/Parameters.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "core/state/Field.hpp"
#include "core/vvm_types.hpp"
#include "utils/ConfigurationManager.hpp"

namespace VVM {
namespace Dynamics {

class SpongeLayer {
public:
    SpongeLayer(const Utils::ConfigurationManager& config,
        const Core::Grid& grid,
        const Core::Parameters& params,
        Core::HaloExchanger& halo_exchanger,
        Core::State& state);

    template <size_t Dim>
    void calculate_tendencies(
        Core::State& state, const std::string& var_name, Core::Field<Dim>& out_tendency, Real dt);

    void initialize(Core::State& state);

    bool uses_implicit_momentum() const { return momentum_ != nullptr; }
    void apply_implicit_momentum(DynamicalCore& core, const Core::BoundaryConditionManager& bc, Real dt) {
        if (momentum_) {
            momentum_->apply(core, bc, dt);
        }
    }

    const std::vector<std::string>&
    get_thermodynamics_vars() const {
        return thermodynamics_vars_;
    }
    const std::vector<std::string>&
    get_dynamics_vars() const {
        return dynamics_vars_;
    }

private:
    const Utils::ConfigurationManager& config_;
    const Core::Grid& grid_;
    const Core::Parameters& params_;
    Core::HaloExchanger& halo_exchanger_;

    std::vector<std::string> dynamics_vars_;
    std::vector<std::string> thermodynamics_vars_;

    VVM::Real CRAD_;
    int k_start_thermo_;
    int k_start_vort_;
    Kokkos::View<const VVM::Real*> ref_profile_;
    VVM::Real sponge_base_height_;
    VVM::Real max_damping_coeff_;

    bool damp_thermo_ = false;
    bool damp_horizontal_vort_ = false;
    bool damp_top_zeta_ = false;
    bool preserve_zonal_mean_eta_ = false;
    Core::VerticalVelocityProfile velocity_profile_;
    std::unique_ptr<ImplicitMomentumSponge> momentum_;
    VVM::Real theta_mean_timescale_ = real(0.);
    Kokkos::View<double*> eta_row_sums_;

    Core::FieldRef<1> CGR_thermo_ref_;
    Core::FieldRef<1> CGR_vort_ref_;
    Core::FieldRef<1> thbar_ref_;
    Core::FieldRef<1> qvbar_ref_;
};

} // namespace Dynamics
} // namespace VVM

#endif // VVM_PHYSICS_SPONGE_LAYER_HPP
