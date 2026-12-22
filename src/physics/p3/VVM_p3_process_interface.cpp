#include "p3_functions.hpp"
#include "physics/p3/VVM_p3_process_interface.hpp"
#include "core/boundary/BoundaryConditionManager.hpp"
#include "core/configuration/RegularLatLonModelConfiguration.hpp"

#include <ekat_assert.hpp>
#include <ekat_units.hpp>

#include <algorithm>
#include <array>
#include <exception>
#include <stdexcept>
#include "physics_functions.hpp" // for ETI only but harmless for GPU

using Real = scream::Real;
using Constants = scream::physics::Constants<Real>;
namespace VVM {
namespace Physics {

namespace {
#ifdef SCREAM_P3_SMALL_KERNELS
constexpr int P3_NUM_WSM_VARS = 6;
#else
constexpr int P3_NUM_WSM_VARS = 64;
#endif
// Use one workspace slot per column on GPUs. EKAT's shared-slot fallback
// indexes a default RNG pool by league_rank(), which can exceed that pool on
// large domains. A factor equal to the league size makes EKAT cap the slot
// count at the league size, disabling sharing without changing external code.
double p3_wsm_overprovision(const TeamPolicy& policy) {
    return ekat::OnGpu<KT::ExeSpace>::value
        ? static_cast<double>(std::max(1, policy.league_size()))
        : WSM::GPU_DEFAULT_OVERPROVISION_FACTOR();
}

// Same formula as ekat's WorkspaceManager::get_total_bytes_needed, in 64-bit
// arithmetic: the ekat version returns int and overflows for large domains.
size_t p3_wsm_bytes(const TeamPolicy& policy, int nk_pack_p1, int num_wsm_vars) {
    ekat::TeamUtils<Spack, KT::ExeSpace> tu(policy, p3_wsm_overprovision(policy));
    const size_t reserve_slots = (sizeof(Spack) > 2*sizeof(int))
                                 ? 1 : (2*sizeof(int) + sizeof(Spack) - 1) / sizeof(Spack);
    return static_cast<size_t>(tu.get_num_ws_slots()) * (static_cast<size_t>(nk_pack_p1) + reserve_slots)
           * static_cast<size_t>(num_wsm_vars) * sizeof(Spack);
}

void initialize_spatial_cloud_numbers(Core::State& state, const Utils::ConfigurationManager& config,
                                      const Core::Grid& grid, const Real max_total_ni) {
    const auto fields = config.get_value<std::vector<std::string>>("netcdf_reader.variables_to_read.3d");
    const bool derive_nc = std::find(fields.begin(), fields.end(), "nc") == fields.end();
    const bool derive_ni = std::find(fields.begin(), fields.end(), "ni") == fields.end();
    if (!derive_nc && !derive_ni) return;

    const auto qc = state.get_field<3>("qc").get_device_data();
    const auto qi = state.get_field<3>("qi").get_device_data();
    const auto th = state.get_field<3>("th").get_device_data();
    const auto pi = state.get_field<1>("pibar").get_device_data();
    const auto p = state.get_field<1>("pbar").get_device_data();
    const auto nc = state.get_field<3>("nc").get_mutable_device_data();
    const auto ni = state.get_field<3>("ni").get_mutable_device_data();
    const int h = grid.get_halo_cells();
    // Assume radii of 10 microns for liquid drops and 50 microns for solid ice.
    Kokkos::parallel_for("SpatialCloudNumbers",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h, 0, 0},
            {grid.get_local_total_points_z() - h, grid.get_local_total_points_y(),
                grid.get_local_total_points_x()}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            if (derive_nc) nc(k, j, i) = qc(k, j, i) / real(4.1887902e-12);
            if (derive_ni) {
                // P3 limits particles per m^3; the prognostic field is per kg.
                const Real inv_rho = Constants::Rair * (th(k, j, i) * pi(k)) / p(k);
                ni(k, j, i) = Kokkos::min(max_total_ni * inv_rho, qi(k, j, i) / real(4.8014008e-10));
            }
        });
    Core::BoundaryConditionManager boundary(grid);
    if (derive_nc) boundary.apply_zero_gradient_bottom_zero_top(state.get_field<3>("nc"));
    if (derive_ni) boundary.apply_zero_gradient_bottom_zero_top(state.get_field<3>("ni"));
}
} // namespace

VVM_P3_Interface::VVM_P3_Interface(const VVM::Utils::ConfigurationManager &config, const VVM::Core::Grid &grid, const VVM::Core::Parameters &params, Core::HaloExchanger& halo_exchanger, Core::State& state)
    : config_(config), grid_(grid), params_(params), halo_exchanger_(halo_exchanger),
    m_num_cols(grid_.get_local_physical_points_x() * grid_.get_local_physical_points_y()),
    m_num_levs(grid_.get_local_physical_points_z()),
    m_num_lev_packs(ekat::npack<Spack>(m_num_levs))
{
    // Infrastructure initialization
    // dt is passed as an argument to run

    // Note that users can use runtime)options to load some configuration related to p3
    // runtime_options.load_runtime_options_from_file(m_params);
    // If someone wants to call this function, the VVM version should be written in p3_function.

    m_output_interval_s = config_.get_value<VVM::Real>("simulation.output_interval_s", 600.0);

    const int requested_cols = config_.get_value<int>("physics.p3.column_chunk_size", m_num_cols);
    if (requested_cols <= 0) {
        throw std::invalid_argument("physics.p3.column_chunk_size must be positive.");
    }
    m_buffer_cols = std::min(m_num_cols, requested_cols);
    m_active_cols = m_buffer_cols;

    // Checkpoints hold the completed output interval's mean, not the next integral.
    m_need_reset_precip = config_.get_value<bool>("restart.enable", false);
    m_infrastructure.it = 0;
    m_infrastructure.its = 0;
    m_infrastructure.ite = m_buffer_cols - 1;
    m_infrastructure.kts = 0;
    m_infrastructure.kte = m_num_levs - 1;
    // Get runtime options from config (mimicking m_params.get)
    m_infrastructure.predictNc = config_.get_value<bool>("physics.p3.do_predict_nc", true);
    m_infrastructure.prescribedCCN = config_.get_value<bool>("physics.p3.do_prescribed_ccn", false);

    // Set Kokkos execution policy
    using TPF = ekat::TeamPolicyFactory<KT::ExeSpace>;
    const auto default_policy = TPF::get_default_team_policy(m_buffer_cols, m_num_lev_packs);
    m_policy = TeamPolicy(m_buffer_cols, default_policy.team_size(), Spack::n);
    m_team_size = m_policy.team_size();

    if (grid_.get_mpi_rank() == 0) {
        std::cout << "p3 columns per chunk = " << m_buffer_cols << " / " << m_num_cols << std::endl;
        std::cout << "p3 team size = " << m_team_size << std::endl;
        std::cout << "p3 Spack n = " << Spack::n << std::endl;
    }
    allocate_p3_buffers();

    int nx_total = grid.get_local_total_points_x();
    int ny_total = grid.get_local_total_points_y();
    int nz_total = grid.get_local_total_points_z();

    if (!state.has_field("qc")) state.add_field<3>("qc", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "cloud liquid water mass mixing ratio"});
    if (!state.has_field("qr")) state.add_field<3>("qr", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "rain water mass mixing ratio"});
    if (!state.has_field("qi")) state.add_field<3>("qi", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "total ice mass mixing ratio"});
    if (!state.has_field("qm")) state.add_field<3>("qm", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "ice rime mass mixing ratio"});
    if (!state.has_field("nc")) state.add_field<3>("nc", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg-1", "cloud droplet number mixing ratio"});
    if (!state.has_field("nr")) state.add_field<3>("nr", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg-1", "rain drop number mixing ratio"});
    if (!state.has_field("ni")) state.add_field<3>("ni", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg-1", "ice particle number mixing ratio"});
    if (!state.has_field("bm")) state.add_field<3>("bm", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "m3 kg-1", "ice rime volume mixing ratio"});


    std::string source_file = config.get_value<std::string>("initial_conditions.source_file", std::string{});
    declare_p3_diag_ = source_file == "./rundata/initial_conditions/profiles/default_cases/p3_bubble_shear.txt" ||
        config.get_value<bool>("physics.p3.output_stage_diagnostics", false);
    if (declare_p3_diag_) {
        if (!state.has_field("qc_before_p3")) state.add_field<3>("qc_before_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "cloud liquid water after transport, before P3"});
        if (!state.has_field("th_m_diag")) state.add_field<3>("th_m_diag", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "K", "previous-step air potential temperature for P3 diagnostics"});
        if (!state.has_field("qv_m_diag")) state.add_field<3>("qv_m_diag", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "previous-step water vapor mixing ratio for P3 diagnostics"});
        if (!state.has_field("qv_after_p3")) state.add_field<3>("qv_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "water vapor mixing ratio after P3"});
        if (!state.has_field("qc_after_p3")) state.add_field<3>("qc_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "cloud liquid water mass mixing ratio after P3"});
        if (!state.has_field("qi_after_p3")) state.add_field<3>("qi_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "total ice mass mixing ratio after P3"});
        if (!state.has_field("qr_after_p3")) state.add_field<3>("qr_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "rain water mass mixing ratio after P3"});
        if (!state.has_field("nc_after_p3")) state.add_field<3>("nc_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg-1", "cloud droplet number mixing ratio after P3"});
        if (!state.has_field("nr_after_p3")) state.add_field<3>("nr_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg-1", "rain drop number mixing ratio after P3"});
        if (!state.has_field("ni_after_p3")) state.add_field<3>("ni_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg-1", "ice particle number mixing ratio after P3"});
        if (!state.has_field("qm_after_p3")) state.add_field<3>("qm_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "ice rime mass mixing ratio after P3"});
        if (!state.has_field("bm_after_p3")) state.add_field<3>("bm_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "m3 kg-1", "ice rime volume mixing ratio after P3"});
        if (!state.has_field("th_after_p3")) state.add_field<3>("th_after_p3", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "K", "air potential temperature after P3"});
    }
}

void VVM_P3_Interface::allocate_p3_buffers() {
    const Int nk_pack = ekat::npack<Spack>(m_num_levs);
    const int nk_pack_p1 = ekat::npack<Spack>(m_num_levs+1);
    // Mimic the 2d packed views from EAMxx Buffer struct
    m_qv_view = view_2d("qv", m_buffer_cols, m_num_lev_packs);
    m_qc_view = view_2d("qc", m_buffer_cols, m_num_lev_packs);
    m_qr_view = view_2d("qr", m_buffer_cols, m_num_lev_packs);
    m_qi_view = view_2d("qi", m_buffer_cols, m_num_lev_packs);
    m_qm_view = view_2d("qm", m_buffer_cols, m_num_lev_packs);
    m_nc_view = view_2d("nc", m_buffer_cols, m_num_lev_packs);
    m_nr_view = view_2d("nr", m_buffer_cols, m_num_lev_packs);
    m_ni_view = view_2d("ni", m_buffer_cols, m_num_lev_packs);
    m_bm_view = view_2d("bm", m_buffer_cols, m_num_lev_packs);
    m_th_view = view_2d("th_atm", m_buffer_cols, m_num_lev_packs);

    m_pmid_view      = view_2d("p_mid", m_buffer_cols, m_num_lev_packs);
    m_pmid_dry_view  = view_2d("p_mid_dry", m_buffer_cols, m_num_lev_packs);
    m_pseudo_density_view      = view_2d("pseudo_density", m_buffer_cols, m_num_lev_packs);
    m_pseudo_density_dry_view      = view_2d("pseudo_density_dry", m_buffer_cols, m_num_lev_packs);
    m_T_atm_view    = view_2d("T_atm", m_buffer_cols, m_num_lev_packs);
    m_cld_frac_t_view    = view_2d("cld_frac_t", m_buffer_cols, m_num_lev_packs);
    m_qv_prev_view   = view_2d("qv_prev_micro_step", m_buffer_cols, m_num_lev_packs);
    m_t_prev_view    = view_2d("T_prev_micro_step", m_buffer_cols, m_num_lev_packs);

    m_nc_nuceat_tend_view = view_2d("nc_nuceat_tend", m_buffer_cols, m_num_lev_packs);
    m_nccn_view           = view_2d("nccn", m_buffer_cols, m_num_lev_packs);
    m_ni_activated_view   = view_2d("ni_activated", m_buffer_cols, m_num_lev_packs);
    m_inv_qc_relvar_view  = view_2d("inv_qc_relvar", m_buffer_cols, m_num_lev_packs);

    m_dz_view = view_2d("dz", m_buffer_cols, m_num_lev_packs);
    m_inv_exner_view = view_2d("inv_exner", m_buffer_cols, m_num_lev_packs);
    m_cld_frac_i_view = view_2d("cld_frac_i", m_buffer_cols, m_num_lev_packs);
    m_cld_frac_l_view = view_2d("cld_frac_l", m_buffer_cols, m_num_lev_packs);
    m_cld_frac_r_view = view_2d("cld_frac_r", m_buffer_cols, m_num_lev_packs);

    // Diagnostic (OUT)
    m_qv2qi_depos_tend_view = view_2d("qv2qi_depos_tend", m_buffer_cols, m_num_lev_packs);
    m_precip_liq_flux_view = view_2d("precip_liq_flux", m_buffer_cols, nk_pack_p1);
    m_precip_ice_flux_view = view_2d("precip_ice_flux", m_buffer_cols, nk_pack_p1);
    m_precip_total_tend_view = view_2d("precip_total_tend", m_buffer_cols, m_num_lev_packs);
    m_nevapr_view = view_2d("nevapr", m_buffer_cols, m_num_lev_packs);
    m_rho_qi_view = view_2d("rho_qi", m_buffer_cols, m_num_lev_packs);

    m_diag_eff_radius_qc_view = view_2d("diag_eff_radius_qc", m_buffer_cols, m_num_lev_packs);
    m_diag_eff_radius_qi_view = view_2d("diag_eff_radius_qi", m_buffer_cols, m_num_lev_packs);
    m_diag_eff_radius_qr_view = view_2d("diag_eff_radius_qr", m_buffer_cols, m_num_lev_packs);

    m_diag_equiv_reflectivity_view = view_2d("diag_equiv_reflectivity", m_buffer_cols, m_num_lev_packs);

    m_liq_ice_exchange_view = view_2d("liq_ice_exchange", m_buffer_cols, m_num_lev_packs);
    m_vap_liq_exchange_view = view_2d("vap_liq_exchange", m_buffer_cols, m_num_lev_packs);
    m_vap_ice_exchange_view = view_2d("vap_ice_exchange", m_buffer_cols, m_num_lev_packs);

    m_col_location_view = sview_2d("col_location", m_buffer_cols, 3);

    // 1d scalar views
    m_precip_liq_surf_flux_view = view_1d("precip_liq_surf_flux", m_buffer_cols);
    m_precip_ice_surf_flux_view = view_1d("precip_ice_surf_flux", m_buffer_cols);
    m_precip_liq_surf_mass_view = view_1d("precip_liq_surf_mass_acc", m_buffer_cols);
    m_precip_ice_surf_mass_view = view_1d("precip_ice_surf_mass_acc", m_buffer_cols);

    m_unused = view_2d("unused", m_buffer_cols, nk_pack_p1);
    m_dummy_input = view_2d("dummy_input_zeros", m_buffer_cols, nk_pack_p1);
    Kokkos::deep_copy(m_unused, 0.0);
    Kokkos::deep_copy(m_dummy_input, 0.0);

    // ekat's WSM::get_total_bytes_needed returns int, which wraps negative on a
    // large domain and then reads back as a ~2^64 request; size it in 64 bits.
    const size_t wsm_size_in_bytes = p3_wsm_bytes(m_policy, nk_pack_p1, P3_NUM_WSM_VARS);
    const size_t wsm_size_in_spacks = (wsm_size_in_bytes + sizeof(Spack) - 1) / sizeof(Spack);
    if (grid_.get_mpi_rank() == 0) {
        std::cout << "p3 workspace = " << (wsm_size_in_bytes / (1024.0*1024.0)) << " MiB"
                  << (ekat::OnGpu<KT::ExeSpace>::value ? " (dedicated column slots)" : "")
                  << std::endl;
    }
    m_wsm_view_storage = Kokkos::View<Spack*>("P3 WSM Storage", wsm_size_in_spacks);
    m_wsm_data = m_wsm_view_storage.data();
    if (m_wsm_data == nullptr) std::cerr << "ERROR: FAILED TO ALLOCATE WORKSPACE MANAGER MEMORY FOR P3." << std::endl;

#ifdef SCREAM_P3_SMALL_KERNELS
    m_temporaries.mu_r = view_2d("mu_r", m_buffer_cols, m_num_lev_packs);
    m_temporaries.T_atm = view_2d("T_atm_temp", m_buffer_cols, m_num_lev_packs);
    m_temporaries.lamr = view_2d("lamr", m_buffer_cols, m_num_lev_packs);
    m_temporaries.logn0r = view_2d("logn0r", m_buffer_cols, m_num_lev_packs);
    m_temporaries.nu = view_2d("nu", m_buffer_cols, m_num_lev_packs);
    m_temporaries.cdist = view_2d("cdist", m_buffer_cols, m_num_lev_packs);
    m_temporaries.cdist1 = view_2d("cdist1", m_buffer_cols, m_num_lev_packs);
    m_temporaries.cdistr = view_2d("cdistr", m_buffer_cols, m_num_lev_packs);

    m_temporaries.inv_cld_frac_i = view_2d("inv_cld_frac_i", m_buffer_cols, m_num_lev_packs);
    m_temporaries.inv_cld_frac_l = view_2d("inv_cld_frac_l", m_buffer_cols, m_num_lev_packs);
    m_temporaries.inv_cld_frac_r = view_2d("inv_cld_frac_r", m_buffer_cols, m_num_lev_packs);

    m_temporaries.qc_incld = view_2d("qc_incld", m_buffer_cols, m_num_lev_packs);
    m_temporaries.qr_incld = view_2d("qr_incld", m_buffer_cols, m_num_lev_packs);
    m_temporaries.qi_incld = view_2d("qi_incld", m_buffer_cols, m_num_lev_packs);
    m_temporaries.qm_incld = view_2d("qm_incld", m_buffer_cols, m_num_lev_packs);
    m_temporaries.nc_incld = view_2d("nc_incld", m_buffer_cols, m_num_lev_packs);
    m_temporaries.nr_incld = view_2d("nr_incld", m_buffer_cols, m_num_lev_packs);
    m_temporaries.ni_incld = view_2d("ni_incld", m_buffer_cols, m_num_lev_packs);
    m_temporaries.bm_incld = view_2d("bm_incld", m_buffer_cols, m_num_lev_packs);

    m_temporaries.inv_dz = view_2d("inv_dz", m_buffer_cols, m_num_lev_packs);
    m_temporaries.inv_rho = view_2d("inv_rho", m_buffer_cols, m_num_lev_packs);
    m_temporaries.ze_ice = view_2d("ze_ice", m_buffer_cols, m_num_lev_packs);
    m_temporaries.ze_rain = view_2d("ze_rain", m_buffer_cols, m_num_lev_packs);
    m_temporaries.prec = view_2d("prec", m_buffer_cols, m_num_lev_packs);
    m_temporaries.rho = view_2d("rho_temp", m_buffer_cols, m_num_lev_packs);
    m_temporaries.rhofacr = view_2d("rhofacr", m_buffer_cols, m_num_lev_packs);
    m_temporaries.rhofaci = view_2d("rhofaci", m_buffer_cols, m_num_lev_packs);
    m_temporaries.acn = view_2d("acn", m_buffer_cols, m_num_lev_packs);
    m_temporaries.qv_sat_l = view_2d("qv_sat_l", m_buffer_cols, m_num_lev_packs);
    m_temporaries.qv_sat_i = view_2d("qv_sat_i", m_buffer_cols, m_num_lev_packs);
    m_temporaries.sup = view_2d("sup", m_buffer_cols, m_num_lev_packs);
    m_temporaries.qv_supersat_i = view_2d("qv_supersat_i", m_buffer_cols, m_num_lev_packs);
    m_temporaries.tmparr2 = view_2d("tmparr2", m_buffer_cols, m_num_lev_packs);
    m_temporaries.exner = view_2d("exner_temp", m_buffer_cols, m_num_lev_packs);
    m_temporaries.diag_vm_qi = view_2d("diag_vm_qi", m_buffer_cols, m_num_lev_packs);
    m_temporaries.diag_diam_qi = view_2d("diag_diam_qi", m_buffer_cols, m_num_lev_packs);
    m_temporaries.pratot = view_2d("pratot", m_buffer_cols, m_num_lev_packs);
    m_temporaries.prctot = view_2d("prctot", m_buffer_cols, m_num_lev_packs);

    m_temporaries.qtend_ignore = view_2d("qtend_ignore", m_buffer_cols, m_num_lev_packs);
    m_temporaries.ntend_ignore = view_2d("ntend_ignore", m_buffer_cols, m_num_lev_packs);
    m_temporaries.mu_c = view_2d("mu_c", m_buffer_cols, m_num_lev_packs);
    m_temporaries.lamc = view_2d("lamc", m_buffer_cols, m_num_lev_packs);
    m_temporaries.qr_evap_tend = view_2d("qr_evap_tend", m_buffer_cols, m_num_lev_packs);

    // Cloud sedimentation
    m_temporaries.v_qc = view_2d("v_qc", m_buffer_cols, m_num_lev_packs);
    m_temporaries.v_nc = view_2d("v_nc", m_buffer_cols, m_num_lev_packs);
    m_temporaries.flux_qx = view_2d("flux_qx", m_buffer_cols, m_num_lev_packs);
    m_temporaries.flux_nx = view_2d("flux_nx", m_buffer_cols, m_num_lev_packs);

    // Ice sedimentation
    m_temporaries.v_qit = view_2d("v_qit", m_buffer_cols, m_num_lev_packs);
    m_temporaries.v_nit = view_2d("v_nit", m_buffer_cols, m_num_lev_packs);
    m_temporaries.flux_nit = view_2d("flux_nit", m_buffer_cols, m_num_lev_packs);
    m_temporaries.flux_bir = view_2d("flux_bir", m_buffer_cols, m_num_lev_packs);
    m_temporaries.flux_qir = view_2d("flux_qir", m_buffer_cols, m_num_lev_packs);
    m_temporaries.flux_qit = view_2d("flux_qit", m_buffer_cols, m_num_lev_packs);

    // Rain sedimentation
    m_temporaries.v_qr = view_2d("v_qr", m_buffer_cols, m_num_lev_packs);
    m_temporaries.v_nr = view_2d("v_nr", m_buffer_cols, m_num_lev_packs);
#endif
}

void VVM_P3_Interface::initialize(VVM::Core::State& state) {
    int nx_total = grid_.get_local_total_points_x();
    int ny_total = grid_.get_local_total_points_y();
    int nz_total = grid_.get_local_total_points_z();

    if (!state.has_field("precip_liq_surf_mass")) state.add_field<2>("precip_liq_surf_mass", {ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Surface, "kg m-2 s-1", "time-averaged surface liquid precipitation flux"});
    if (!state.has_field("precip_ice_surf_mass")) state.add_field<2>("precip_ice_surf_mass", {ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Surface, "kg m-2 s-1", "time-averaged surface ice precipitation flux"});
    if (!state.has_field("precip_liq_surf_flux")) state.add_field<2>("precip_liq_surf_flux", {ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Surface, "kg m-2 s-1", "surface liquid precipitation flux"});
    if (!state.has_field("precip_ice_surf_flux")) state.add_field<2>("precip_ice_surf_flux", {ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Surface, "kg m-2 s-1", "surface ice precipitation flux"});
    if (!state.has_field("qp")) state.add_field<3>("qp", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "kg kg-1", "total hydrometeor mass mixing ratio"}); // qc+qr+qi
    if (!state.has_field("diag_eff_radius_qc")) state.add_field<3>("diag_eff_radius_qc", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "um", "cloud droplet effective radius"});
    if (!state.has_field("diag_eff_radius_qi")) state.add_field<3>("diag_eff_radius_qi", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "um", "ice particle effective radius"});
    if (!state.has_field("diag_eff_radius_qr")) state.add_field<3>("diag_eff_radius_qr", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "um", "rain drop effective radius"});
    if (!state.has_field("P_wet")) state.add_field<3>("P_wet", {nz_total, ny_total, nx_total}, Core::FieldMetadata{Core::GridStaggering::Centered, "Pa", "wet-air pressure used by P3"});

    // Gather runtime options

    // Aaron: This value follows Fortran P3 rather than EAMxx P3
    m_runtime_options.max_total_ni = config_.get_value<VVM::Real>("physics.p3.max_total_ni", 2000.e3);

    m_runtime_options.set_cld_frac_l_to_one = true;
    m_runtime_options.set_cld_frac_i_to_one = false;
    m_runtime_options.set_cld_frac_r_to_one = false;

    // Note: P3 can tune some constants from the namelist
    // VVM didn't implement this but one can find it in p3/share/physics_constants.hpp
    // m_p3constants.set_p3_from_namelist(m_params);
    // m_p3constants.print_p3constants(m_atm_logger);

    // Initialize p3
    bool is_root = (grid_.get_mpi_rank() == 0);
    bool make_lookup_table = config_.get_value<bool>("physics.p3.make_lookup_table", false);
    std::string local_lookup_error;
    try {
        m_lookup_tables = P3F::p3_init(make_lookup_table, is_root);
    }
    catch (const std::exception& error) {
        local_lookup_error = error.what();
    }
    catch (...) {
        local_lookup_error = "unknown lookup-table initialization error";
    }

    const int local_failed = local_lookup_error.empty() ? 0 : 1;
    int any_failed = 0;
    if (MPI_Allreduce(&local_failed, &any_failed, 1, MPI_INT, MPI_MAX,
                      grid_.get_comm()) != MPI_SUCCESS) {
        throw std::runtime_error(
            "P3 lookup-table initialization could not be validated collectively.");
    }
    if (any_failed != 0) {
        if (local_failed != 0) {
            throw std::runtime_error("P3 lookup-table initialization failed: " + local_lookup_error);
        }
        throw std::runtime_error("P3 lookup-table initialization failed on another MPI rank.");
    }

    Kokkos::fence();


    // This section ties the variables in m_prog_state/m_diag_inputs/m_diag_outputs with m_variables --Prognostic State Variables: m_prog_state.qc = m_qc_view; m_prog_state.nc = m_nc_view; m_prog_state.qr = m_qr_view;
    m_prog_state.qc = m_qc_view;
    m_prog_state.nc = m_nc_view;
    m_prog_state.qr = m_qr_view;
    m_prog_state.nr = m_nr_view;
    m_prog_state.qi = m_qi_view;
    m_prog_state.qm = m_qm_view;
    m_prog_state.ni = m_ni_view;
    m_prog_state.bm = m_bm_view;
    m_prog_state.qv = m_qv_view;
    m_prog_state.th = m_th_view;

    // Diagnostic Input Variables:
    m_diag_inputs.nc_nuceat_tend = m_nc_nuceat_tend_view;
    m_diag_inputs.nccn           = m_nccn_view;
    m_diag_inputs.ni_activated   = m_ni_activated_view;
    m_diag_inputs.inv_qc_relvar  = m_inv_qc_relvar_view;

    // P3 will use dry pressure for dry qv_sat
    m_diag_inputs.pres           = m_pmid_dry_view;
    m_diag_inputs.dpres          = m_pseudo_density_dry_view; // This is pressure thickness but eamxx gives pseudo dry density
    m_diag_inputs.qv_prev        = m_qv_prev_view;
    m_diag_inputs.t_prev         = m_t_prev_view;
    m_diag_inputs.cld_frac_l     = m_cld_frac_l_view;
    m_diag_inputs.cld_frac_i     = m_cld_frac_i_view;
    m_diag_inputs.cld_frac_r     = m_cld_frac_r_view;
    m_diag_inputs.dz             = m_dz_view;
    m_diag_inputs.inv_exner      = m_inv_exner_view;

    if (m_runtime_options.use_hetfrz_classnuc){
        // diag_inputs.hetfrz_immersion_nucleation_tend  = get_field_in("hetfrz_immersion_nucleation_tend").get_view<const Pack**>();
        // diag_inputs.hetfrz_contact_nucleation_tend    = get_field_in("hetfrz_contact_nucleation_tend").get_view<const Pack**>();
        // diag_inputs.hetfrz_deposition_nucleation_tend = get_field_in("hetfrz_deposition_nucleation_tend").get_view<const Pack**>();
    }
    else {
        // set to unused, double check if this has any side effects (testing should catch this)
        m_diag_inputs.hetfrz_immersion_nucleation_tend  = m_unused;
        m_diag_inputs.hetfrz_contact_nucleation_tend    = m_unused;
        m_diag_inputs.hetfrz_deposition_nucleation_tend = m_unused;
    }

    // Diagnostic Outputs:
    m_diag_outputs.diag_eff_radius_qc = m_diag_eff_radius_qc_view;
    m_diag_outputs.diag_eff_radius_qi = m_diag_eff_radius_qi_view;
    m_diag_outputs.diag_eff_radius_qr = m_diag_eff_radius_qr_view;
    m_diag_outputs.precip_total_tend  = m_precip_total_tend_view;
    m_diag_outputs.nevapr             = m_nevapr_view;
    m_diag_outputs.diag_equiv_reflectivity = m_diag_equiv_reflectivity_view;

    m_diag_outputs.precip_liq_surf  = m_precip_liq_surf_flux_view;
    m_diag_outputs.precip_ice_surf  = m_precip_ice_surf_flux_view;
    m_diag_outputs.qv2qi_depos_tend = m_qv2qi_depos_tend_view;
    m_diag_outputs.rho_qi           = m_rho_qi_view;
    m_diag_outputs.precip_liq_flux  = m_precip_liq_flux_view;
    m_diag_outputs.precip_ice_flux  = m_precip_ice_flux_view;

    m_infrastructure.col_location = m_col_location_view;

    m_history_only.liq_ice_exchange  = m_liq_ice_exchange_view;
    m_history_only.vap_liq_exchange  = m_vap_liq_exchange_view;
    m_history_only.vap_ice_exchange  = m_vap_ice_exchange_view;

    if (m_runtime_options.extra_p3_diags) {
        // if we are doing extra diagnostics, assign the fields to the history only struct
        // history_only.qr2qv_evap   = get_field_out("qr2qv_evap").get_view<Pack**>();
        // history_only.qi2qv_sublim = get_field_out("qi2qv_sublim").get_view<Pack**>();
        // history_only.qc2qr_accret = get_field_out("qc2qr_accret").get_view<Pack**>();
        // history_only.qc2qr_autoconv = get_field_out("qc2qr_autoconv").get_view<Pack**>();
        // history_only.qv2qi_vapdep = get_field_out("qv2qi_vapdep").get_view<Pack**>();
        // history_only.qc2qi_berg = get_field_out("qc2qi_berg").get_view<Pack**>();
        // history_only.qc2qr_ice_shed = get_field_out("qc2qr_ice_shed").get_view<Pack**>();
        // history_only.qc2qi_collect = get_field_out("qc2qi_collect").get_view<Pack**>();
        // history_only.qr2qi_collect = get_field_out("qr2qi_collect").get_view<Pack**>();
        // history_only.qc2qi_hetero_freeze = get_field_out("qc2qi_hetero_freeze").get_view<Pack**>();
        // history_only.qr2qi_immers_freeze = get_field_out("qr2qi_immers_freeze").get_view<Pack**>();
        // history_only.qi2qr_melt = get_field_out("qi2qr_melt").get_view<Pack**>();
        // history_only.qr_sed = get_field_out("qr_sed").get_view<Pack**>();
        // history_only.qc_sed = get_field_out("qc_sed").get_view<Pack**>();
        // history_only.qi_sed = get_field_out("qi_sed").get_view<Pack**>();
    }
    else {
        // if not, let's use the unused buffer
        m_history_only.qr2qv_evap = m_unused;
        m_history_only.qi2qv_sublim = m_unused;
        m_history_only.qc2qr_accret = m_unused;
        m_history_only.qc2qr_autoconv = m_unused;
        m_history_only.qv2qi_vapdep = m_unused;
        m_history_only.qc2qi_berg = m_unused;
        m_history_only.qc2qr_ice_shed = m_unused;
        m_history_only.qc2qi_collect = m_unused;
        m_history_only.qr2qi_collect = m_unused;
        m_history_only.qc2qi_hetero_freeze = m_unused;
        m_history_only.qr2qi_immers_freeze = m_unused;
        m_history_only.qi2qr_melt = m_unused;
        m_history_only.qr_sed = m_unused;
        m_history_only.qc_sed = m_unused;
        m_history_only.qi_sed = m_unused;
    }

    auto m_cld_frac_l_in = m_cld_frac_t_view;
    auto m_cld_frac_i_in = m_cld_frac_t_view;
    if (m_runtime_options.use_separate_ice_liq_frac) {
        // cld_frac_l_in = get_field_in("cldfrac_liq").get_view<const Pack **>();
        // cld_frac_i_in = get_field_in("cldfrac_ice").get_view<const Pack **>();
    }
    m_p3_preproc.set_variables(m_buffer_cols, m_num_lev_packs, m_pmid_view, m_pmid_dry_view, m_pseudo_density_view, m_pseudo_density_dry_view,
        m_T_atm_view, m_cld_frac_t_view, m_cld_frac_l_in, m_cld_frac_i_in,
        m_qv_view, m_qc_view, m_nc_view, m_qr_view, m_nr_view, m_qi_view, m_qm_view, m_ni_view, m_bm_view, m_qv_prev_view,
        m_inv_exner_view, m_th_view, m_cld_frac_l_view, m_cld_frac_i_view, m_cld_frac_r_view, m_dz_view, m_runtime_options
    );

    m_p3_postproc.set_variables(m_buffer_cols, m_num_lev_packs,
        m_th_view, m_pmid_view, m_pmid_dry_view, m_T_atm_view, m_t_prev_view,
        m_pseudo_density_view, m_pseudo_density_dry_view,
        m_inv_exner_view,
        m_qv_view, m_qc_view, m_nc_view, m_qr_view, m_nr_view,
        m_qi_view, m_qm_view, m_ni_view, m_bm_view, m_qv_prev_view,
        m_diag_eff_radius_qc_view, m_diag_eff_radius_qi_view,
        m_diag_eff_radius_qr_view,
        m_precip_liq_surf_flux_view, m_precip_ice_surf_flux_view,
        m_precip_liq_surf_mass_view, m_precip_ice_surf_mass_view
    );

    const int nk_pack_p1 = ekat::npack<Spack>(m_num_levs+1);
    workspace_mgr.setup(m_wsm_data, nk_pack_p1, P3_NUM_WSM_VARS, m_policy,
        p3_wsm_overprovision(m_policy));

    if (Core::is_rll_spatial_atmosphere(config_) && !config_.get_value<bool>("restart.enable", false)) {
        initialize_spatial_cloud_numbers(state, config_, grid_, m_runtime_options.max_total_ni);
    }
    this->initialize_constant_buffers(state);
}

void VVM_P3_Interface::initialize_constant_buffers(VVM::Core::State& initial_state) {
    // Fill reference profiles directly into the reusable column buffers. The
    // previous implementation expanded each profile into a full 3D Field first.
    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int halo = grid_.get_halo_cells();
    const int nz_phys = m_num_levs;
    const int nlev_packs = m_num_lev_packs;
    const auto dz_mid = params_.dz_mid.get_device_data();
    const auto dpbar_mid = initial_state.get_field<1>("dpbar_mid").get_device_data();
    const auto pibar = initial_state.get_field<1>("pibar").get_device_data();
    const auto th = initial_state.get_field<3>("th").get_device_data();
    auto T = initial_state.get_field<3>("T").get_mutable_device_data();
    Kokkos::parallel_for("P3InitializeTemperature",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            T(k,j,i) = th(k,j,i) * pibar(k);
        });
    auto dz = m_dz_view;
    auto inv_exner = m_inv_exner_view;
    auto dp_dry = m_pseudo_density_dry_view;
    Kokkos::parallel_for("P3InitializeProfiles", m_policy,
        KOKKOS_LAMBDA(const MemberType& team) {
            const int col = team.league_rank();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nlev_packs),
                [&](const int kp) {
                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, (int)Spack::n),
                        [&](const int lane) {
                            const int k_phys = kp * Spack::n + lane;
                            const int k = nz_phys - 1 - k_phys + halo;
                            dz(col,kp)[lane] = k_phys < nz_phys ? dz_mid(k) : 100.0;
                            inv_exner(col,kp)[lane] = k_phys < nz_phys ? 1. / pibar(k) : 1.0;
                            dp_dry(col,kp)[lane] = k_phys < nz_phys ? dpbar_mid(k) : 1000.0;
                        });
                });
        });
    // Physical entries are refreshed from th_m/qv_m before every chunk.
    Kokkos::deep_copy(m_t_prev_view, 300.0);
    Kokkos::deep_copy(m_qv_prev_view, 0.01);

    const Real nccn_val     = 2.0e8; // #/kg
    const Real cld_frac_val = 1.0;   // 100%
    const Real inv_qc_r_val = 1.0;
    const Real zero_val     = 0.0;

    auto& nccn_view     = m_nccn_view;
    auto& nc_nuceat_view= m_nc_nuceat_tend_view;
    auto& ni_act_view   = m_ni_activated_view;
    auto& cld_frac_l_view = m_cld_frac_l_view;
    auto& cld_frac_i_view = m_cld_frac_i_view;
    auto& cld_frac_r_view = m_cld_frac_r_view;
    auto& cld_frac_t_view = m_cld_frac_t_view;
    auto& inv_qc_r_view = m_inv_qc_relvar_view;
    auto& col_loc_view = m_col_location_view;

    Kokkos::parallel_for("fill_constant_buffers", m_policy,
        KOKKOS_LAMBDA(const MemberType& team) {
            const int icol = team.league_rank();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nlev_packs),
                [&](const int k_pack) {
                    // Aerosol and Nucleation
                    nccn_view(icol, k_pack)      = nccn_val;
                    nc_nuceat_view(icol, k_pack) = zero_val;
                    ni_act_view(icol, k_pack)    = zero_val;

                    // Cloud fraction
                    cld_frac_l_view(icol, k_pack) = cld_frac_val;
                    cld_frac_i_view(icol, k_pack) = cld_frac_val;
                    cld_frac_r_view(icol, k_pack) = cld_frac_val;
                    cld_frac_t_view(icol, k_pack) = cld_frac_val;
                    inv_qc_r_view(icol, k_pack)   = inv_qc_r_val;

                    col_loc_view(icol, 0) = static_cast<Real>(icol);
                    col_loc_view(icol, 1) = 0.0;
                    col_loc_view(icol, 2) = 0.0;
                });
        }
    );
    Kokkos::fence();
}

template<typename VVMViewType, typename P3ViewType>
void VVM_P3_Interface::pack_3d_to_2d_packed(const VVMViewType& vvm_view, const P3ViewType& p3_view, const VVM::Real pad_val) {
    const int nz_phys = m_num_levs;
    const int ny_phys = grid_.get_local_physical_points_y();
    const int nx_phys = grid_.get_local_physical_points_x();
    const int column_offset = m_column_offset;
    const int nlev_packs = m_num_lev_packs;

    const int halo_offset = grid_.get_halo_cells();

    Kokkos::parallel_for("pack_3d_to_2d", m_policy,
        KOKKOS_LAMBDA(const MemberType& team) {
            const int icol = team.league_rank();

            const int ix_phys = (column_offset + icol) % nx_phys;
            const int iy_phys = (column_offset + icol) / nx_phys;

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nlev_packs),
                [&](const int k_pack) {
                    auto& pack = p3_view(icol, k_pack);
                    const int k_offset = k_pack * Spack::n;

                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, (int)Spack::n),
                        [&](const int k_vec) {
                            const int k_phys = k_offset + k_vec;
                            if (k_phys < nz_phys) {
                                int k_vvm = (nz_phys - 1) - k_phys + halo_offset;
                                pack[k_vec] = vvm_view(k_vvm,
                                                       iy_phys + halo_offset,
                                                       ix_phys + halo_offset);
                            } else {
                                pack[k_vec] = pad_val;
                            }
                        });
                });
        });
}

template<typename P3ViewType, typename VVMViewType>
void VVM_P3_Interface::unpack_2d_packed_to_3d(const P3ViewType& p3_view, VVMViewType& vvm_view) {
    const int nz_phys = m_num_levs;
    const int ny_phys = grid_.get_local_physical_points_y();
    const int nx_phys = grid_.get_local_physical_points_x();
    const int column_offset = m_column_offset;
    const int nlev_packs = m_num_lev_packs;

    const int halo_offset = grid_.get_halo_cells();

    Kokkos::parallel_for("unpack_2d_to_3d", m_policy,
        KOKKOS_LAMBDA(const MemberType& team) {
            const int icol = team.league_rank();

            const int ix_phys = (column_offset + icol) % nx_phys;
            const int iy_phys = (column_offset + icol) / nx_phys;

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nlev_packs),
                [&](const int k_pack) {
                    const auto& pack = p3_view(icol, k_pack);
                    const int k_offset = k_pack * Spack::n;

                    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, (int)Spack::n),
                        [&](const int k_vec) {
                            const int k_phys = k_offset + k_vec;
                            if (k_phys < nz_phys) {
                                int k_vvm = (nz_phys - 1) - k_phys + halo_offset;
                                vvm_view(k_vvm,
                                         iy_phys + halo_offset,
                                         ix_phys + halo_offset) = pack[k_vec];
                            }
                        });
                });
        });
}

template<typename P3ViewType, typename VVMViewType>
void VVM_P3_Interface::unpack_1d_to_2d(const P3ViewType& p3_view, VVMViewType& vvm_view) {
    const int ny_phys = grid_.get_local_physical_points_y();
    const int nx_phys = grid_.get_local_physical_points_x();
    const int column_offset = m_column_offset;
    const int ncol = m_active_cols;

    const int halo_offset = grid_.get_halo_cells(); //

    Kokkos::parallel_for("unpack_1d_to_2d", ncol,
        KOKKOS_LAMBDA(const int icol) {
            const int ix_phys = (column_offset + icol) % nx_phys;
            const int iy_phys = (column_offset + icol) / nx_phys;

            vvm_view(iy_phys + halo_offset, ix_phys + halo_offset) = p3_view(icol);
        });
}

template<typename VVMViewType, typename P3ViewType>
void VVM_P3_Interface::pack_2d_to_1d(const VVMViewType& vvm_view, const P3ViewType& p3_view) {
    const int ny_phys = grid_.get_local_physical_points_y();
    const int nx_phys = grid_.get_local_physical_points_x();
    const int column_offset = m_column_offset;
    const int ncol = m_active_cols;

    const int halo_offset = grid_.get_halo_cells(); //

    Kokkos::parallel_for("pack_2d_to_1d", ncol,
        KOKKOS_LAMBDA(const int icol) {
            const int ix_phys = (column_offset + icol) % nx_phys;
            const int iy_phys = (column_offset + icol) / nx_phys;

            p3_view(icol) = vvm_view(iy_phys + halo_offset, ix_phys + halo_offset);
        });
}

void VVM_P3_Interface::preprocessing_and_packing(VVM::Core::State& state) {
    const int nz_phys = m_num_levs;
    const int nx_phys = grid_.get_local_physical_points_x();
    const int column_offset = m_column_offset;
    const int ny_phys = grid_.get_local_physical_points_y();
    const int nlev_packs = m_num_lev_packs;
    const int halo = grid_.get_halo_cells();

    EKAT_REQUIRE_MSG(nx_phys * ny_phys == m_num_cols,
                     "P3 pack column count must be nx_phys * ny_phys.");

    auto qc_3d = qc_ref_.get(state, "qc").get_mutable_device_data();
    auto nc_3d = nc_ref_.get(state, "nc").get_mutable_device_data();
    auto qr_3d = qr_ref_.get(state, "qr").get_mutable_device_data();
    auto nr_3d = nr_ref_.get(state, "nr").get_mutable_device_data();
    auto qi_3d = qi_ref_.get(state, "qi").get_mutable_device_data();
    auto qm_3d = qm_ref_.get(state, "qm").get_mutable_device_data();
    auto ni_3d = ni_ref_.get(state, "ni").get_mutable_device_data();
    auto bm_3d = bm_ref_.get(state, "bm").get_mutable_device_data();
    auto th_3d = th_ref_.get(state, "th").get_device_data();
    auto thm_3d = th_m_ref_.get(state, "th_m").get_device_data();

    auto qv_3d = qv_ref_.get(state, "qv").get_mutable_device_data();
    auto qvm_3d = qv_m_ref_.get(state, "qv_m").get_mutable_device_data();

    auto pibar = pibar_ref_.get(state, "pibar").get_device_data();
    auto pbar = pbar_ref_.get(state, "pbar").get_device_data();
    auto dpbar_mid = dpbar_mid_ref_.get(state, "dpbar_mid").get_device_data();

    auto qc_p3 = m_qc_view;
    auto nc_p3 = m_nc_view;
    auto qr_p3 = m_qr_view;
    auto nr_p3 = m_nr_view;
    auto qi_p3 = m_qi_view;
    auto qm_p3 = m_qm_view;
    auto ni_p3 = m_ni_view;
    auto bm_p3 = m_bm_view;
    auto th_p3 = m_th_view;
    auto qv_p3 = m_qv_view;

    auto T_p3 = m_T_atm_view;
    auto Tm_p3 = m_t_prev_view;
    auto P_wet_p3 = m_pmid_view;
    auto P_dry_p3 = m_pmid_dry_view;
    auto Rho_wet_p3 = m_pseudo_density_view;
    auto Rho_dry_p3 = m_pseudo_density_dry_view;
    auto qv_prev_p3 = m_qv_prev_view;
    auto col_location = m_col_location_view;

    Kokkos::parallel_for("Fused_PreProc_Pack", m_policy,
        KOKKOS_LAMBDA(const MemberType& team) {
            // Buffer indices start at zero; model indices include the chunk
            // offset and exclude halo columns.
            const int icol = team.league_rank();
            const int ix = (column_offset + icol) % nx_phys;
            const int iy = (column_offset + icol) / nx_phys;

            const int ix_vvm = ix + halo;
            const int iy_vvm = iy + halo;
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                col_location(icol, 0) = static_cast<Real>(column_offset + icol);
            });

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nlev_packs), [&](const int k_pack) {
                auto& qc_pack = qc_p3(icol, k_pack);
                auto& nc_pack = nc_p3(icol, k_pack);
                auto& qr_pack = qr_p3(icol, k_pack);
                auto& nr_pack = nr_p3(icol, k_pack);
                auto& qi_pack = qi_p3(icol, k_pack);
                auto& qm_pack = qm_p3(icol, k_pack);
                auto& ni_pack = ni_p3(icol, k_pack);
                auto& bm_pack = bm_p3(icol, k_pack);
                auto& th_pack = th_p3(icol, k_pack);
                auto& qv_pack = qv_p3(icol, k_pack);
                auto& qv_prev_pack = qv_prev_p3(icol, k_pack);
                auto& T_pack  = T_p3(icol, k_pack);
                auto& Tm_pack = Tm_p3(icol, k_pack);
                auto& P_wet_pack = P_wet_p3(icol, k_pack);
                auto& P_dry_pack = P_dry_p3(icol, k_pack);
                auto& Rho_wet_pack = Rho_wet_p3(icol, k_pack);

                const int k_offset = k_pack * Spack::n;

                Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, (int)Spack::n), [&](const int k_vec) {
                    const int k_phys = k_offset + k_vec;

                    if (k_phys < nz_phys) {
                        int k_vvm = (nz_phys - 1) - k_phys + halo;

                        Real qv_in = qv_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (qv_in < 0) { qv_in = 0; qv_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real qv_prev_in = qvm_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (qv_prev_in < 0) { qv_prev_in = 0; qvm_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real qc_in = qc_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (qc_in < 0) { qc_in = 0; qc_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real qr_in = qr_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (qr_in < 0) { qr_in = 0; qr_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real qi_in = qi_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (qi_in < 0) { qi_in = 0; qi_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real nc_in = nc_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (nc_in < 0) { nc_in = 0; nc_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real ni_in = ni_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (ni_in < 0) { ni_in = 0; ni_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real nr_in = nr_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (nr_in < 0) { nr_in = 0; nr_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real qm_in = qm_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (qm_in < 0) { qm_in = 0; qm_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real bm_in = bm_3d(k_vvm, iy_vvm, ix_vvm);
                        // if (bm_in < 0) { bm_in = 0; bm_3d(k_vvm, iy_vvm, ix_vvm) = 0; }

                        Real th_in = th_3d(k_vvm, iy_vvm, ix_vvm);
                        Real thm_in = thm_3d(k_vvm, iy_vvm, ix_vvm);

                        Real pi_val = pibar(k_vvm);
                        Real pb_val = pbar(k_vvm);
                        Real dp_val = dpbar_mid(k_vvm);

                        Real T_calc = th_in * pi_val;
                        Real Tm_calc = thm_in * pi_val;

                        // Real P_wet_calc = pb_val * (1.0 + qv_in);
                        // Real Rho_wet_calc = dp_val * (1.0 + qv_in);
                        Real P_wet_calc = pb_val;
                        Real Rho_wet_calc = dp_val;

                        Real P_dry_calc = pb_val;

                        qc_pack[k_vec] = qc_in;
                        nc_pack[k_vec] = nc_in;
                        qr_pack[k_vec] = qr_in;
                        nr_pack[k_vec] = nr_in;
                        qi_pack[k_vec] = qi_in;
                        qm_pack[k_vec] = qm_in;
                        ni_pack[k_vec] = ni_in;
                        bm_pack[k_vec] = bm_in;
                        th_pack[k_vec] = th_in;
                        qv_pack[k_vec] = qv_in;
                        qv_prev_pack[k_vec] = qv_prev_in;
                        T_pack[k_vec] = T_calc;
                        Tm_pack[k_vec] = Tm_calc;
                        P_wet_pack[k_vec] = P_wet_calc;
                        P_dry_pack[k_vec] = P_dry_calc;
                        Rho_wet_pack[k_vec] = Rho_wet_calc;
                    }
                    else {

                        qc_pack[k_vec] = 0.0; nc_pack[k_vec] = 0.0;
                        qr_pack[k_vec] = 0.0; nr_pack[k_vec] = 0.0;
                        qi_pack[k_vec] = 0.0; qm_pack[k_vec] = 0.0;
                        ni_pack[k_vec] = 0.0; bm_pack[k_vec] = 0.0;
                        th_pack[k_vec] = 250.0; qv_pack[k_vec] = 1e-6;
                        T_pack[k_vec] = 250.0;
                        P_wet_pack[k_vec] = 100000.0; P_dry_pack[k_vec] = 100000.0;
                        Rho_wet_pack[k_vec] = 1.0;
                    }
                });
            });
        }
    );
}


void VVM_P3_Interface::postprocessing_and_unpacking(VVM::Core::State& state) {
    const int nz_phys = m_num_levs;
    const int nx_phys = grid_.get_local_physical_points_x();
    const int column_offset = m_column_offset;
    const int ny_phys = grid_.get_local_physical_points_y();
    const int nlev_packs = m_num_lev_packs;
    const int halo = grid_.get_halo_cells();
    auto dt = m_infrastructure.dt;

    EKAT_REQUIRE_MSG(nx_phys * ny_phys == m_num_cols,
                     "P3 unpack column count must be nx_phys * ny_phys.");

    auto qc_3d = qc_ref_.get(state, "qc").get_mutable_device_data();
    auto nc_3d = nc_ref_.get(state, "nc").get_mutable_device_data();
    auto qr_3d = qr_ref_.get(state, "qr").get_mutable_device_data();
    auto nr_3d = nr_ref_.get(state, "nr").get_mutable_device_data();
    auto qi_3d = qi_ref_.get(state, "qi").get_mutable_device_data();
    auto qm_3d = qm_ref_.get(state, "qm").get_mutable_device_data();
    auto ni_3d = ni_ref_.get(state, "ni").get_mutable_device_data();
    auto bm_3d = bm_ref_.get(state, "bm").get_mutable_device_data();
    auto th_3d = th_ref_.get(state, "th").get_mutable_device_data();
    auto qv_3d = qv_ref_.get(state, "qv").get_mutable_device_data();
    auto qp_3d = qp_ref_.get(state, "qp").get_mutable_device_data();
    auto T_3d  = T_ref_.get(state, "T").get_mutable_device_data();

    auto eff_rad_qc_3d = diag_eff_radius_qc_ref_.get(state, "diag_eff_radius_qc").get_mutable_device_data();
    auto eff_rad_qi_3d = diag_eff_radius_qi_ref_.get(state, "diag_eff_radius_qi").get_mutable_device_data();
    auto eff_rad_qr_3d = diag_eff_radius_qr_ref_.get(state, "diag_eff_radius_qr").get_mutable_device_data();

    auto precip_liq_surf_2d = precip_liq_surf_mass_ref_.get(state, "precip_liq_surf_mass").get_mutable_device_data();
    auto precip_ice_surf_2d = precip_ice_surf_mass_ref_.get(state, "precip_ice_surf_mass").get_mutable_device_data();
    auto precip_liq_surf_flux_2d = precip_liq_surf_flux_ref_.get(state, "precip_liq_surf_flux").get_mutable_device_data();
    auto precip_ice_surf_flux_2d = precip_ice_surf_flux_ref_.get(state, "precip_ice_surf_flux").get_mutable_device_data();

    auto ITYPEW = ITYPEW_ref_.get(state, "ITYPEW").get_device_data();
    auto thbar  = thbar_ref_.get(state, "thbar").get_device_data();
    auto pibar  = pibar_ref_.get(state, "pibar").get_device_data();
    auto topo = topo_ref_.get(state, "topo").get_device_data();

    auto qc_p3 = m_qc_view;
    auto nc_p3 = m_nc_view;
    auto qr_p3 = m_qr_view;
    auto nr_p3 = m_nr_view;
    auto qi_p3 = m_qi_view;
    auto qm_p3 = m_qm_view;
    auto ni_p3 = m_ni_view;
    auto bm_p3 = m_bm_view;
    auto th_p3 = m_th_view;
    auto qv_p3 = m_qv_view;
    auto T_p3  = m_T_atm_view;
    auto qv_prev_p3 = m_qv_prev_view;

    auto eff_rad_qc_p3 = m_diag_eff_radius_qc_view;
    auto eff_rad_qi_p3 = m_diag_eff_radius_qi_view;
    auto eff_rad_qr_p3 = m_diag_eff_radius_qr_view;

    auto precip_liq_surf_p3 = m_precip_liq_surf_mass_view;
    auto precip_ice_surf_p3 = m_precip_ice_surf_mass_view;
    auto precip_liq_surf_flux_p3 = m_precip_liq_surf_flux_view;
    auto precip_ice_surf_flux_p3 = m_precip_ice_surf_flux_view;
    auto precip_liq_flux_p3 = m_precip_liq_flux_view;
    auto precip_ice_flux_p3 = m_precip_ice_flux_view;

    Kokkos::parallel_for("Fused_PostProc_Unpack", m_policy,
        KOKKOS_LAMBDA(const MemberType& team) {
            // Buffer indices start at zero; model indices include the chunk
            // offset and exclude halo columns.
            const int icol = team.league_rank();
            const int ix = (column_offset + icol) % nx_phys;
            const int iy = (column_offset + icol) / nx_phys;

            const int ix_vvm = ix + halo;
            const int iy_vvm = iy + halo;

            /*
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                precip_liq_surf_2d(iy_vvm, ix_vvm) = precip_liq_surf_p3(icol);
                precip_ice_surf_2d(iy_vvm, ix_vvm) = precip_ice_surf_p3(icol);
                precip_liq_surf_flux_2d(iy_vvm, ix_vvm) = precip_liq_surf_flux_p3(icol);
                precip_ice_surf_flux_2d(iy_vvm, ix_vvm) = precip_ice_surf_flux_p3(icol);
            });
            */

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nlev_packs), [&](const int k_pack) {
                const int k_offset = k_pack * Spack::n;

                const auto& qc_pack = qc_p3(icol, k_pack);
                const auto& nc_pack = nc_p3(icol, k_pack);
                const auto& qr_pack = qr_p3(icol, k_pack);
                const auto& nr_pack = nr_p3(icol, k_pack);
                const auto& qi_pack = qi_p3(icol, k_pack);
                const auto& qm_pack = qm_p3(icol, k_pack);
                const auto& ni_pack = ni_p3(icol, k_pack);
                const auto& bm_pack = bm_p3(icol, k_pack);
                const auto& th_pack = th_p3(icol, k_pack);
                const auto& qv_pack = qv_p3(icol, k_pack);
                const auto& T_pack  = T_p3(icol, k_pack);
                const auto& qv_prev_pack = qv_prev_p3(icol, k_pack);

                const auto& eff_qc_pack = eff_rad_qc_p3(icol, k_pack);
                const auto& eff_qi_pack = eff_rad_qi_p3(icol, k_pack);
                const auto& eff_qr_pack = eff_rad_qr_p3(icol, k_pack);

                const auto& precip_liq_flux_pack = precip_liq_flux_p3(icol, k_pack);
                const auto& precip_ice_flux_pack = precip_ice_flux_p3(icol, k_pack);

                Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, (int)Spack::n), [&](const int k_vec) {
                    const int k_phys = k_offset + k_vec;
                    if (k_phys < nz_phys) {
                        int k_vvm = (nz_phys - 1) - k_phys + halo;

                        int hxp = topo(iy_vvm, ix_vvm) + 1;

                        if (k_vvm == hxp) {
                            precip_liq_surf_flux_2d(iy_vvm, ix_vvm) = precip_liq_flux_pack[k_vec];
                            precip_ice_surf_flux_2d(iy_vvm, ix_vvm) = precip_ice_flux_pack[k_vec];

                            precip_liq_surf_2d(iy_vvm, ix_vvm) += precip_liq_flux_pack[k_vec] * dt;
                            precip_ice_surf_2d(iy_vvm, ix_vvm) += precip_ice_flux_pack[k_vec] * dt;
                        }

                        if (ITYPEW(k_vvm, iy_vvm, ix_vvm) != 1) {
                            qc_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            nc_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            qr_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            nr_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            qi_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            qm_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            ni_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            bm_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            qv_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            th_3d(k_vvm, iy_vvm, ix_vvm) = thbar(k_vvm);

                            T_3d(k_vvm, iy_vvm, ix_vvm) = thbar(k_vvm) * pibar(k_vvm);
                            qp_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;

                            eff_rad_qc_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            eff_rad_qi_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                            eff_rad_qr_3d(k_vvm, iy_vvm, ix_vvm) = 0.0;
                        }
                        else {
                            qc_3d(k_vvm, iy_vvm, ix_vvm) = qc_pack[k_vec];
                            nc_3d(k_vvm, iy_vvm, ix_vvm) = nc_pack[k_vec];
                            qr_3d(k_vvm, iy_vvm, ix_vvm) = qr_pack[k_vec];
                            nr_3d(k_vvm, iy_vvm, ix_vvm) = nr_pack[k_vec];
                            qi_3d(k_vvm, iy_vvm, ix_vvm) = qi_pack[k_vec];
                            qm_3d(k_vvm, iy_vvm, ix_vvm) = qm_pack[k_vec];
                            ni_3d(k_vvm, iy_vvm, ix_vvm) = ni_pack[k_vec];
                            bm_3d(k_vvm, iy_vvm, ix_vvm) = bm_pack[k_vec];
                            th_3d(k_vvm, iy_vvm, ix_vvm) = th_pack[k_vec];
                            qv_3d(k_vvm, iy_vvm, ix_vvm) = qv_pack[k_vec];

                            T_3d(k_vvm, iy_vvm, ix_vvm)  = th_pack[k_vec] * pibar(k_vvm);

                            qp_3d(k_vvm, iy_vvm, ix_vvm) = qc_pack[k_vec] + qr_pack[k_vec] + qi_pack[k_vec];

                            eff_rad_qc_3d(k_vvm, iy_vvm, ix_vvm) = eff_qc_pack[k_vec];
                            eff_rad_qi_3d(k_vvm, iy_vvm, ix_vvm) = eff_qi_pack[k_vec];
                            eff_rad_qr_3d(k_vvm, iy_vvm, ix_vvm) = eff_qr_pack[k_vec];
                        }
                    }
                });
            });
        }
    );

}


void VVM_P3_Interface::refresh_total_condensate(VVM::Core::State& state) {
    const auto qc = state.get_field<3>("qc").get_device_data();
    const auto qr = state.get_field<3>("qr").get_device_data();
    const auto qi = state.get_field<3>("qi").get_device_data();
    auto qp = state.get_field<3>("qp").get_mutable_device_data();
    Kokkos::parallel_for("RefreshTotalCondensate",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0,0,0},
            {grid_.get_local_total_points_z(),grid_.get_local_total_points_y(),grid_.get_local_total_points_x()}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            qp(k,j,i) = qc(k,j,i)+qr(k,j,i)+qi(k,j,i);
        });
}

void VVM_P3_Interface::run(VVM::Core::State &state, const VVM::Real dt) {
    if (m_need_reset_precip) {
        this->reset_precip_accumulation(state);
        m_need_reset_precip = false;
    }


    if (declare_p3_diag_) {
        Kokkos::deep_copy(state.get_field<3>("qc_before_p3").get_mutable_device_data(),
            qc_ref_.get(state, "qc").get_device_data());
        Kokkos::deep_copy(th_m_diag_ref_.get(state, "th_m_diag").get_mutable_device_data(), th_m_ref_.get(state, "th_m").get_device_data());
        Kokkos::deep_copy(qv_m_diag_ref_.get(state, "qv_m_diag").get_mutable_device_data(), qv_m_ref_.get(state, "qv_m").get_device_data());
    }
    m_infrastructure.it++;
    for (m_column_offset = 0; m_column_offset < m_num_cols; m_column_offset += m_buffer_cols) {
        m_active_cols = std::min(m_buffer_cols, m_num_cols - m_column_offset);
        m_policy = TeamPolicy(m_active_cols, m_team_size, Spack::n);
        m_infrastructure.ite = m_active_cols - 1;
        preprocessing_and_packing(state);
        // Kokkos::fence();

        m_p3_postproc.m_dt = dt;

        // Assign values to local arrays used by P3, these are now stored in p3_loc.
        Kokkos::parallel_for("p3_main_local_vals",
            m_policy,
            m_p3_preproc
        ); // Kokkos::parallel_for(p3_main_local_vals)
        // Kokkos::fence();

        m_infrastructure.dt = dt;

        workspace_mgr.reset_internals();


        P3F::p3_main(
            m_runtime_options, m_prog_state, m_diag_inputs, m_diag_outputs, m_infrastructure,
            m_history_only, m_lookup_tables,
#ifdef SCREAM_P3_SMALL_KERNELS
            m_temporaries,
#endif
            workspace_mgr, m_active_cols, m_num_levs
        );

        // Conduct the post-processing of the p3_main output.
        Kokkos::parallel_for("p3_main_local_vals",
            m_policy,
            m_p3_postproc
        ); // Kokkos::parallel_for(p3_main_local_vals)
        // Both kernels use the default execution stream and persistent member
        // buffers. Stream ordering makes the postprocessing result available to
        // unpacking without a host wait.
        postprocessing_and_unpacking(state);

        // All P3 kernels and packing use the default stream. Complete unpacking
        // before these buffers and workspace metadata are reused by the next chunk.
        Kokkos::fence();
    }
    m_column_offset = 0;
    m_active_cols = m_buffer_cols;
    m_policy = TeamPolicy(m_buffer_cols, m_team_size, Spack::n);

    if (m_p3_update_fields.empty()) {
        for (const char* var_name : {"qc", "nc", "qr", "nr", "qi", "qm", "ni", "bm",
                                     "th", "qv", "qp", "T"}) {
            m_p3_update_fields.push_back(&state.get_field<3>(var_name));
        }
    }
    halo_exchanger_.exchange_multiple_halos(m_p3_update_fields);
    if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian) {
        Core::BoundaryConditionManager boundary(grid_, true);
        for (auto* field : m_p3_update_fields) {
            boundary.apply_horizontal_bcs(*field);
            // Turbulence reads the vertical stencils immediately after P3.
            const auto& name = field->get_name();
            if (name == "th" || name == "qv") {
                boundary.apply_zero_gradient(*field);
            }
            else if (name != "T") {
                boundary.apply_zero_gradient_bottom_zero_top(*field);
            }
        }
    }

    int output_steps = std::round(m_output_interval_s / dt);
    const bool output_due = state.has_field("cfl_dt_ratio")
        ? std::fmod(state.get_time() + dt, m_output_interval_s) == 0
        : (m_infrastructure.it > 0 && (m_infrastructure.it % output_steps) == 0);
    if (output_due) {
        this->compute_time_averaged_precip(state);
        m_need_reset_precip = true;
    }

    if (declare_p3_diag_) {
        Kokkos::deep_copy(qv_after_p3_ref_.get(state, "qv_after_p3").get_mutable_device_data(), qv_ref_.get(state, "qv").get_device_data());
        Kokkos::deep_copy(qc_after_p3_ref_.get(state, "qc_after_p3").get_mutable_device_data(), qc_ref_.get(state, "qc").get_device_data());
        Kokkos::deep_copy(qr_after_p3_ref_.get(state, "qr_after_p3").get_mutable_device_data(), qr_ref_.get(state, "qr").get_device_data());
        Kokkos::deep_copy(qi_after_p3_ref_.get(state, "qi_after_p3").get_mutable_device_data(), qi_ref_.get(state, "qi").get_device_data());
        Kokkos::deep_copy(nc_after_p3_ref_.get(state, "nc_after_p3").get_mutable_device_data(), nc_ref_.get(state, "nc").get_device_data());
        Kokkos::deep_copy(ni_after_p3_ref_.get(state, "ni_after_p3").get_mutable_device_data(), ni_ref_.get(state, "ni").get_device_data());
        Kokkos::deep_copy(nr_after_p3_ref_.get(state, "nr_after_p3").get_mutable_device_data(), nr_ref_.get(state, "nr").get_device_data());
        Kokkos::deep_copy(qm_after_p3_ref_.get(state, "qm_after_p3").get_mutable_device_data(), qm_ref_.get(state, "qm").get_device_data());
        Kokkos::deep_copy(bm_after_p3_ref_.get(state, "bm_after_p3").get_mutable_device_data(), bm_ref_.get(state, "bm").get_device_data());
        Kokkos::deep_copy(th_after_p3_ref_.get(state, "th_after_p3").get_mutable_device_data(), th_ref_.get(state, "th").get_device_data());
    }
}

void VVM_P3_Interface::compute_time_averaged_precip(VVM::Core::State& state) {
    auto& precip_liq_surf_mass_2d = precip_liq_surf_mass_ref_.get(state, "precip_liq_surf_mass").get_mutable_device_data();
    auto& precip_ice_surf_mass_2d = precip_ice_surf_mass_ref_.get(state, "precip_ice_surf_mass").get_mutable_device_data();

    VVM::Real total_time = (m_output_interval_s > 0.0) ? m_output_interval_s : 1.0;

    int ny = grid_.get_local_total_points_y();
    int nx = grid_.get_local_total_points_x();

    Kokkos::parallel_for("Compute_Precip_Average",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(const int j, const int i) {
            precip_liq_surf_mass_2d(j, i) /= total_time;
            precip_ice_surf_mass_2d(j, i) /= total_time;
        }
    );
}

void VVM_P3_Interface::reset_precip_accumulation(VVM::Core::State& state) {
    auto& precip_liq_surf_mass_2d = precip_liq_surf_mass_ref_.get(state, "precip_liq_surf_mass").get_mutable_device_data();
    auto& precip_ice_surf_mass_2d = precip_ice_surf_mass_ref_.get(state, "precip_ice_surf_mass").get_mutable_device_data();

    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), precip_liq_surf_mass_2d, 0.0);
    Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), precip_ice_surf_mass_2d, 0.0);
}


void VVM_P3_Interface::finalize() {
    m_wsm_view_storage = {};

    m_qv_view = {};
    m_qc_view = {};
    m_qr_view = {};
    m_qi_view = {};
    m_qm_view = {};
    m_nc_view = {};
    m_nr_view = {};
    m_ni_view = {};
    m_bm_view = {};
    m_th_view = {};

    m_pmid_view = {};
    m_pmid_dry_view = {};
    m_pseudo_density_view = {};
    m_pseudo_density_dry_view = {};
    m_T_atm_view = {};
    m_cld_frac_t_view = {};
    m_qv_prev_view = {};
    m_t_prev_view = {};

    m_nc_nuceat_tend_view = {};
    m_nccn_view = {};
    m_ni_activated_view = {};
    m_inv_qc_relvar_view = {};

    m_dz_view = {};
    m_inv_exner_view = {};
    m_cld_frac_i_view = {};
    m_cld_frac_l_view = {};
    m_cld_frac_r_view = {};

    m_qv2qi_depos_tend_view = {};
    m_precip_liq_flux_view = {};
    m_precip_ice_flux_view = {};
    m_precip_total_tend_view = {};
    m_nevapr_view = {};
    m_rho_qi_view = {};

    m_diag_eff_radius_qc_view = {};
    m_diag_eff_radius_qi_view = {};
    m_diag_eff_radius_qr_view = {};

    m_liq_ice_exchange_view = {};
    m_vap_liq_exchange_view = {};
    m_vap_ice_exchange_view = {};
    view_2d m_diag_equiv_reflectivity_view;

    m_precip_liq_surf_flux_view = {};
    m_precip_ice_surf_flux_view = {};
    m_precip_liq_surf_mass_view = {};
    m_precip_ice_surf_mass_view = {};

    m_unused = {};
    m_dummy_input = {};

    m_col_location_view = {};
#ifdef SCREAM_P3_SMALL_KERNELS
    m_temporaries = P3F::P3Temporaries();
#endif
}

} // namespace Physics
} // namespace VVM
