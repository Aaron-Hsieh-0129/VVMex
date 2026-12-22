#pragma once
#include "driver/StabilityDiagnostics.hpp"
#include "dynamics/DynamicalCore.hpp"
#include "physics/p3/VVM_p3_process_interface.hpp"
#include "physics/cleo/VVM_cleo_process_interface.hpp"
#include "physics/rrtmgp/VVM_rrtmgp_process_interface.hpp"
#include "physics/turbulence/TurbulenceProcess.hpp"
#include "physics/surface/SurfaceProcess.hpp"
#include "physics/land/LandProcess.hpp"
#include "core/initialization/Initializer.hpp"
#include "core/boundary/BoundaryConditionManager.hpp"
#include "core/vvm_types.hpp"
#include "dynamics/temporal_schemes/TimeIntegrator.hpp"
#include "dynamics/forcings/SpongeLayer.hpp"
#include "dynamics/forcings/RandomForcing.hpp"
#include "dynamics/forcings/TracerSource.hpp"
#include "dynamics/forcings/LateralBoundaryNudging.hpp"
#include "dynamics/forcings/AreaMeanNudging.hpp"
#include <set>

namespace VVM {
namespace Driver {

class Model {
public:
    Model(const Utils::ConfigurationManager& config,
        Core::Parameters& params,
        const Core::Grid& grid,
        Core::State& state,
        Core::HaloExchanger& halo_exchanger);

    void init();
    void run_step(VVM::Real dt);
    double next_physics_time(double time, double base) const;
    Real enable_gradual_steps(Real dt);
    void finalize();

private:
    const Utils::ConfigurationManager& config_;
    Core::Parameters& params_;
    const Core::Grid& grid_;
    Core::HaloExchanger& halo_exchanger_;
    Core::BoundaryConditionManager bc_manager_;
    std::vector<std::string> dynamics_vars_;
    std::vector<std::string> thermodynamics_vars_;
    std::vector<std::string> sfc_thermodynamics_vars_;
    std::vector<std::string> sfc_dynamics_vars_;

    Core::State& state_;
    std::unique_ptr<StabilityDiagnostics> stability_;

    std::unique_ptr<Dynamics::DynamicalCore> dycore_;
    std::unique_ptr<Physics::VVM_P3_Interface> p3_;
    std::unique_ptr<Physics::VVM_CLEO_Interface> cleo_;
    std::unique_ptr<Physics::TurbulenceProcess> turbulence_;
    std::unique_ptr<Physics::SurfaceProcess> surface_;
    std::unique_ptr<Physics::RRTMGP::RRTMGPRadiation> radiation_;
    std::unique_ptr<Dynamics::SpongeLayer> sponge_layer_;
    std::unique_ptr<Dynamics::RandomForcing> random_forcing_;
    std::unique_ptr<Dynamics::TracerSource> tracer_source_;
    std::unique_ptr<Dynamics::LateralBoundaryNudging> lateral_boundary_nudging_;
    std::unique_ptr<Physics::LandProcess> land_;
    std::unique_ptr<Dynamics::AreaMeanNudging> area_mean_nudging_;

    // Only read when the matching process is enabled; 1 (every step) is the
    // harmless value if that ever stops being true.
    int rad_freq_in_steps_ = 1;
    int surface_process_steps_ = 1;
    double surface_process_s_;
    // int surface_freq_in_steps_;
    // int land_freq_in_steps_;

    bool gradual_steps_ = false;
    bool wind_solver_ = true;
    bool enable_surface_process_ = false;

    VVM::Real uvtau_;
    bool predict_uvtopmn_ = true;

    struct FeTarget {
        std::string name;
        Core::Field<3>* field = nullptr;
        Core::Field<3>* fe_3d = nullptr;
        Core::Field<2>* fe_2d = nullptr;
        bool zero_gradient_top = false;
    };

    std::vector<FeTarget> tracer_source_targets_;
    std::vector<FeTarget> turbulence_thermo_targets_;
    std::vector<FeTarget> surface_thermo_targets_;
    std::vector<FeTarget> integrate_thermo_targets_;
    std::vector<FeTarget> sponge_thermo_targets_;
    std::vector<FeTarget> lateral_nudging_targets_;
    std::vector<FeTarget> thermo_boundary_targets_;
    std::vector<FeTarget> turbulence_dynamics_targets_;
    std::vector<FeTarget> surface_dynamics_targets_;
    std::vector<FeTarget> integrate_dynamics_targets_;
    std::vector<FeTarget> sponge_dynamics_targets_;
    std::vector<FeTarget> dynamics_boundary_targets_;

    std::vector<Core::Field<3>*> tracer_source_fields_;
    std::vector<Core::Field<3>*> thermo_boundary_fields_;
    std::vector<Core::Field<3>*> dynamics_boundary_fields_;

    bool field_cache_ready_ = false;
    void ensure_field_cache();
    void apply_physical_vorticity_boundaries();
};

}
}
