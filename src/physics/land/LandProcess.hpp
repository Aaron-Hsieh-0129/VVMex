#ifndef VVM_PHYSICS_LAND_PROCESS_HPP
#define VVM_PHYSICS_LAND_PROCESS_HPP

#include "core/grid/Grid.hpp"
#include "core/state/State.hpp"
#include "core/Parameters.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "core/vvm_types.hpp"
#include "utils/ConfigurationManager.hpp"
#include <Kokkos_Core.hpp>
#if defined(KOKKOS_ENABLE_CUDA)
#include <openacc.h>
#endif

extern "C" {
    void run_vvm_land_wrapper(int use_tco_ocean, int nx, int ny, int nsoil, VVM::Real dt,
        int* islimsk, int* vegtype, int* soiltyp, int* slopetyp,
        VVM::Real* sigmaf, VVM::Real* sfemis, VVM::Real* alb, VVM::Real* shdmin, VVM::Real* shdmax,
        VVM::Real* t1, VVM::Real* q1, VVM::Real* u1, VVM::Real* v1, VVM::Real* ps, VVM::Real* prsl1, 
        VVM::Real* prcp, VVM::Real* swdn, VVM::Real* lwdn, VVM::Real* swnet, VVM::Real* hgt, VVM::Real* prslki_in,
        VVM::Real* stc, VVM::Real* smc, VVM::Real* slc, VVM::Real* tskin, VVM::Real* canopy, VVM::Real* snwdph, VVM::Real* sneqv,
        VVM::Real* hflux, VVM::Real* qflux, VVM::Real* evap, VVM::Real* gfx, VVM::Real* zorl, VVM::Real* cmx, VVM::Real* chx, VVM::Real* lai, bool rdlai2d,
        VVM::Real* frozen_fraction, VVM::Real* qsurf);
}

extern "C" {
    void init_vvm_land_sfcdif_wrf();
}

namespace VVM {
namespace Physics {

class LandProcess {
public:
    LandProcess(const Utils::ConfigurationManager& config, 
                const Core::Grid& grid, 
                const Core::Parameters& params, 
                Core::HaloExchanger& halo_exchanger, 
                Core::State& state,
                std::string ocean_scheme);
    
    ~LandProcess() = default;

    void init();
    void run(VVM::Real dt, bool fluxes_only = false);
    void accumulate_precipitation(Real dt);
    void finalize();
    void load_land_state();
    void prepare_static_data();
    void preprocessing_and_packing(Real dt);
    void postprocessing_and_unpacking(bool fluxes_only);
    template<size_t Dim>
    void calculate_tendencies(const std::string& var_name, 
                              Core::Field<Dim>& out_tendency);

private:
    void register_openacc();
    void unregister_openacc();

    const Utils::ConfigurationManager& config_;
    const Core::Grid& grid_;
    const Core::Parameters& params_;
    Core::HaloExchanger& halo_exchanger_;
    Core::State& state_;

    int m_nx;
    int m_ny;
    int m_nsoil;

    int m_halo_x;
    int m_halo_y;

    int m_use_tco_ocean = 0;

    using view_2d_ll = Kokkos::View<VVM::Real**, Kokkos::LayoutLeft>;
    using view_2d_int_ll = Kokkos::View<int**, Kokkos::LayoutLeft>;
    using view_3d_ll = Kokkos::View<VVM::Real***, Kokkos::LayoutLeft>;

    view_2d_int_ll m_islimsk, m_vegtype, m_soiltype, m_slopetype;

    view_2d_ll m_t1, m_q1, m_u1, m_v1, m_ps, m_prsl1, m_prcp, m_swdn, m_swnet, m_lwdn, m_hgt, m_prslki;
    view_2d_ll m_frozen_fraction, m_qsurf;
    bool accumulated_ = false;
    view_2d_ll m_sigmaf, m_sfemis, m_alb, m_shdmin, m_shdmax;

    view_3d_ll m_stc, m_smc, m_slc;
    view_2d_ll m_tskin, m_canopy, m_snwdph, m_sneqv, m_zorl, m_cmx, m_chx, m_lai;

    view_2d_ll m_hflux, m_qflux, m_evap, m_gfx;

    Core::FieldRef<1> pbar_ref_;
    Core::FieldRef<1> pbar_up_ref_;
    Core::FieldRef<1> pibar_ref_;
    Core::FieldRef<1> pibar_up_ref_;
    Core::FieldRef<1> rhobar_ref_;
    Core::FieldRef<2> Tg_ref_;
    Core::FieldRef<2> albedo_ref_;
    Core::FieldRef<2> noah_albedo_ref_;
    Core::FieldRef<2> canopy_ref_;
    Core::FieldRef<2> chx_ref_;
    Core::FieldRef<2> cmx_ref_;
    Core::FieldRef<2> gfx_ref_;
    Core::FieldRef<2> gvf_ref_;
    Core::FieldRef<2> hfx_ref_;
    Core::FieldRef<2> lai_ref_;
    Core::FieldRef<2> le_ref_;
    Core::FieldRef<2> lwdn_sfc_ref_;
    Core::FieldRef<2> precip_ice_surf_flux_ref_;
    Core::FieldRef<2> precip_liq_surf_flux_ref_;
    Core::FieldRef<2> sea_land_ice_mask_ref_;
    Core::FieldRef<2> sfemis_ref_;
    Core::FieldRef<2> shdmax_ref_;
    Core::FieldRef<2> shdmin_ref_;
    Core::FieldRef<2> sl1_ref_;
    Core::FieldRef<2> sl2_ref_;
    Core::FieldRef<2> sl3_ref_;
    Core::FieldRef<2> sl4_ref_;
    Core::FieldRef<2> slopetype_ref_;
    Core::FieldRef<2> sm1_ref_;
    Core::FieldRef<2> sm2_ref_;
    Core::FieldRef<2> sm3_ref_;
    Core::FieldRef<2> sm4_ref_;
    Core::FieldRef<2> sneqv_ref_;
    Core::FieldRef<2> snwdph_ref_;
    Core::FieldRef<2> soiltype_ref_;
    Core::FieldRef<2> st1_ref_;
    Core::FieldRef<2> st2_ref_;
    Core::FieldRef<2> st3_ref_;
    Core::FieldRef<2> st4_ref_;
    Core::FieldRef<2> swdn_sfc_ref_;
    Core::FieldRef<2> swup_sfc_ref_;
    Core::FieldRef<2> topo_ref_;
    Core::FieldRef<2> vegtype_ref_;
    Core::FieldRef<2> zorl_ref_;
    Core::FieldRef<3> th_ref_;
    Core::FieldRef<3> qv_ref_;
    Core::FieldRef<3> u_ref_;
    Core::FieldRef<3> v_ref_;
};

} // namespace Physics
} // namespace VVM

#endif // VVM_PHYSICS_LAND_PROCESS_HPP
