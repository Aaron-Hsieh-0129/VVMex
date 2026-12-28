#ifndef VVM_CORE_INITIALIZER_HPP
#define VVM_CORE_INITIALIZER_HPP

#include <memory>
#include "core/grid/Grid.hpp"
#include "core/Parameters.hpp"
#include "core/state/State.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "core/configuration/RegularLatLonModelConfiguration.hpp"
#include "core/boundary/HorizontalBoundaryStencils.hpp"
#include "utils/ConfigurationManager.hpp"
#include "io/Reader.hpp"

namespace VVM {
namespace IO {
class PnetcdfReader;
}
namespace Core {

class Initializer {
public:
    Initializer(const Utils::ConfigurationManager& config,
        const Grid& grid,
        Parameters& parameters,
        State& state,
        HaloExchanger& halo_exchanger);

    ~Initializer();
    void initialize_state() const;
    bool
    has_canonical_horizontal_vorticity() const {
        return canonical_horizontal_vorticity_initialized_;
    }
    bool
    restored_canonical_horizontal_state() const {
        return restart_reader_ && restart_reader_->restored_canonical_horizontal_state();
    }
    void initialize_barotropic_jet() const;
    void initialize_grid() const;
    void initialize_topo() const;
    void initialize_poisson() const;
    void assign_vars() const;
    void initialize_background_state() const;
    void initialize_case_terrain() const;
    void finalize_mapped_terrain_masks() const;
    void initialize_prognostic_state() const;
    void initialize_surface_temperature() const;
    void initialize_geographic_coordinates() const;
    void initialize_perturbation() const;
    void initialize_zeta_factor_for_twisting() const;
    void apply_tracer_boundary_conditions() const;
    void load_restart() const;

    void initialize_spatial_reference() const;
    void initialize_spatial_wind() const;
    void initialize_spatial_wind_boundaries() const;
    void initialize_mapped_curl() const;

private:
    mutable bool canonical_horizontal_vorticity_initialized_ = false;

    // Restart-clock policy assembled from the "restart" configuration block.
    Utils::RestartTimePolicy restart_time_policy() const;

    // Force every rank onto rank 0's reading of the file metadata.
    void broadcast_restart_metadata(Utils::RestartFileMetadata& metadata) const;

    std::unique_ptr<VVM::IO::Reader> reader_;
    std::unique_ptr<VVM::IO::PnetcdfReader> pnetcdf_reader_;
    std::unique_ptr<VVM::IO::Reader> restart_reader_;

    const Utils::ConfigurationManager& config_;
    const Grid& grid_;
    Parameters& parameters_;
    State& state_;
    Core::HaloExchanger& halo_exchanger_;
};

} // namespace Core
} // namespace VVM

#endif // VVM_CORE_INITIALIZER_HPP
