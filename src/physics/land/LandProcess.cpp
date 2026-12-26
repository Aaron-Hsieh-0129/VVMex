#include "physics/land/LandProcess.hpp"
#include <Kokkos_Array.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>

#define MAP_KOKKOS_DEVICE(view) acc_map_data(view.data(), view.data(), view.span() * sizeof(view.data()[0]))
#define UNMAP_KOKKOS_DEVICE(view) acc_unmap_data(view.data())
#else
// Host and device memory are the same allocation, so there is nothing to map and
// no OpenACC runtime to map it into.
#define MAP_KOKKOS_DEVICE(view) ((void)0)
#define UNMAP_KOKKOS_DEVICE(view) ((void)0)
#endif

namespace VVM {
namespace Physics {

namespace {
// Only needed for legacy coastal inputs with STATSGO water on Noah land cells.
void fill_water_soil(const Core::Grid& grid, Core::State& state) {
    const auto& domain = grid.horizontal_specification();
    const int nx = domain.nx, ny = domain.ny, h = grid.get_halo_cells();
    const int x0 = grid.get_local_physical_start_x(), y0 = grid.get_local_physical_start_y();
    const auto land = state.get_field<2>("sea_land_ice_mask").get_host_data();
    auto& field = state.get_field<2>("soiltype");
    auto soil = field.get_host_data();
    std::vector<unsigned char> donors(size_t(nx) * ny, 0);
    std::vector<int> missing;
    for (int j = 0; j < grid.get_local_physical_points_y(); ++j) {
        for (int i = 0; i < grid.get_local_physical_points_x(); ++i) {
            if (land(j + h, i + h) != 1) continue;
            const int index = (j + y0) * nx + i + x0;
            if (soil(j + h, i + h) == 14) missing.push_back(index);
            else donors[index] = static_cast<unsigned char>(soil(j + h, i + h));
        }
    }
    // Freeze the donor map before filling, independent of MPI decomposition.
    MPI_Allreduce(MPI_IN_PLACE, donors.data(), donors.size(), MPI_UNSIGNED_CHAR, MPI_MAX, grid.get_comm());
    if (std::none_of(donors.begin(), donors.end(), [](auto n) { return n != 0; })) {
        throw std::invalid_argument("No valid land soiltype available to replace water class 14");
    }
    const bool wrap_x = domain.topology.q1 == Core::HorizontalEdgeTopology::Periodic;
    const bool wrap_y = domain.topology.q2 == Core::HorizontalEdgeTopology::Periodic;
    for (int index : missing) {
        const int x = index % nx, y = index / nx;
        int best = 0;
        long long distance = std::numeric_limits<long long>::max();
        auto visit = [&](int dx, int dy) {
            int i = x + dx, j = y + dy;
            if (wrap_x) i = (i % nx + nx) % nx;
            if (wrap_y) j = (j % ny + ny) % ny;
            if (i < 0 || i >= nx || j < 0 || j >= ny) return;
            const int donor = j * nx + i;
            const auto d = 1LL * dx * dx + 1LL * dy * dy;
            if (donors[donor] && (d < distance || (d == distance && donor < best))) {
                distance = d;
                best = donor;
            }
        };
        for (int r = 1; 1LL * r * r <= distance; ++r) {
            for (int k = -r; k <= r; ++k) {
                visit(k, -r);
                visit(k, r);
                visit(-r, k);
                visit(r, k);
            }
        }
        soil(y - y0 + h, x - x0 + h) = donors[best];
    }
    Kokkos::deep_copy(field.get_mutable_device_data(), soil);
}
} // namespace

LandProcess::LandProcess(const Utils::ConfigurationManager& config, 
                         const Core::Grid& grid, 
                         const Core::Parameters& params, 
                         Core::HaloExchanger& halo_exchanger, 
                         Core::State& state, 
                         std::string ocean_scheme)
    : config_(config), grid_(grid), params_(params), halo_exchanger_(halo_exchanger), state_(state)
{
    m_nx = grid_.get_local_physical_points_x();
    m_ny = grid_.get_local_physical_points_y();
    m_halo_x = grid_.get_halo_cells(); 
    m_halo_y = grid_.get_halo_cells();
    m_nsoil = 4;
    m_islimsk = view_2d_int_ll("lsm_islimsk", m_nx, m_ny);
    m_vegtype = view_2d_int_ll("lsm_vegtype", m_nx, m_ny);
    m_soiltype = view_2d_int_ll("lsm_soiltype", m_nx, m_ny);
    m_slopetype = view_2d_int_ll("lsm_slopetype", m_nx, m_ny);

    m_t1 = view_2d_ll("lsm_t1", m_nx, m_ny);
    m_q1 = view_2d_ll("lsm_q1", m_nx, m_ny);
    m_u1 = view_2d_ll("lsm_u1", m_nx, m_ny);
    m_v1 = view_2d_ll("lsm_v1", m_nx, m_ny);
    m_ps = view_2d_ll("lsm_ps", m_nx, m_ny); // Surface pressure
    m_prsl1 = view_2d_ll("lsm_prsl1", m_nx, m_ny); // Pressure at first layer of atmosphere
    m_frozen_fraction = view_2d_ll("lsm_frozen_fraction", m_nx, m_ny);
    m_qsurf = view_2d_ll("lsm_qsurf", m_nx, m_ny);
    m_prcp = view_2d_ll("lsm_prcp", m_nx, m_ny);
    m_swdn = view_2d_ll("lsm_swdn", m_nx, m_ny);
    m_swnet = view_2d_ll("lsm_swnet", m_nx, m_ny);
    m_lwdn = view_2d_ll("lsm_lwdn", m_nx, m_ny);
    m_hgt = view_2d_ll("lsm_hgt", m_nx, m_ny);
    m_prslki = view_2d_ll("lsm_prslki", m_nx, m_ny);

    m_stc = view_3d_ll("lsm_stc", m_nx, m_nsoil, m_ny);
    m_smc = view_3d_ll("lsm_smc", m_nx, m_nsoil, m_ny);
    m_slc = view_3d_ll("lsm_slc", m_nx, m_nsoil, m_ny);

    m_tskin = view_2d_ll("lsm_tskin", m_nx, m_ny);
    m_canopy = view_2d_ll("lsm_canopy", m_nx, m_ny);
    m_snwdph = view_2d_ll("lsm_snwdph", m_nx, m_ny);
    m_sneqv = view_2d_ll("lsm_sneqv", m_nx, m_ny);
    m_zorl = view_2d_ll("lsm_zorl", m_nx, m_ny);
    m_cmx = view_2d_ll("lsm_cmx", m_nx, m_ny);
    m_chx = view_2d_ll("lsm_chx", m_nx, m_ny);

    m_sigmaf = view_2d_ll("lsm_sigmaf", m_nx, m_ny); // Green Vegetation Fraction
    m_lai = view_2d_ll("lsm_lai", m_nx, m_ny); // leaf area index (m^2/m^2)
    m_sfemis = view_2d_ll("lsm_sfemis", m_nx, m_ny); // Surface Emissivity
    m_alb    = view_2d_ll("lsm_alb", m_nx, m_ny); // Surface Albedo
    m_shdmin = view_2d_ll("lsm_shdmin", m_nx, m_ny); // Minimum Fractional Coverage
    m_shdmax = view_2d_ll("lsm_shdmax", m_nx, m_ny); // Maximum Fractional Coverage

    m_hflux = view_2d_ll("lsm_hflux", m_nx, m_ny);
    m_qflux = view_2d_ll("lsm_qflux", m_nx, m_ny);
    m_evap = view_2d_ll("lsm_evap", m_nx, m_ny);
    m_gfx = view_2d_ll("lsm_gfx", m_nx, m_ny);

    int ny = m_ny+2*m_halo_y;
    int nx = m_nx+2*m_halo_x;

    if (!state.has_field("hfx")) state.add_field<2>("hfx", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "kg K m-2 s-1", "density-weighted potential-temperature flux"});
    if (!state.has_field("le")) state.add_field<2>("le", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "kg m-2 s-1", "water-vapor mass flux"});
    if (!state.has_field("gfx")) state.add_field<2>("gfx", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "W m-2", "ground heat flux"});
    if (!state.has_field("sea_land_ice_mask")) state.add_field<2>("sea_land_ice_mask", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "1", "sea-land-ice surface classification"});
    if (!state.has_field("canopy")) state.add_field<2>("canopy", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m", "canopy water content"});
    if (!state.has_field("snwdph")) state.add_field<2>("snwdph", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "mm", "snow depth"});
    if (!state.has_field("sneqv")) state.add_field<2>("sneqv", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "mm", "snow water equivalent"});
    if (!state.has_field("zorl")) state.add_field<2>("zorl", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m", "surface roughness length"});
    if (!state.has_field("cmx")) state.add_field<2>("cmx", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m s-1", "surface exchange coefficient for momentum"});
    if (!state.has_field("chx")) state.add_field<2>("chx", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m s-1", "surface exchange coefficient for heat and moisture"});
    if (!state.has_field("vegtype")) state.add_field<2>("vegtype", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "Category", "vegetation type index"});
    if (!state.has_field("soiltype")) state.add_field<2>("soiltype", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "Category", "soil type index"});
    if (!state.has_field("slopetype")) state.add_field<2>("slopetype", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "Category", "surface slope type index"});
    if (!state.has_field("shdmin")) state.add_field<2>("shdmin", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "%", "minimum green vegetation fraction"});
    if (!state.has_field("shdmax")) state.add_field<2>("shdmax", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "%", "maximum green vegetation fraction"});
    if (!state.has_field("albedo")) state.add_field<2>("albedo", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "%", "surface albedo"});
    if (!state.has_field("gvf")) state.add_field<2>("gvf", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "%", "green vegetation fraction"});
    if (!state.has_field("lai")) state.add_field<2>("lai", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m2 m-2", "leaf area index"});
    if (!state.has_field("st1")) state.add_field<2>("st1", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "K", "soil temperature in layer 1"});
    if (!state.has_field("st2")) state.add_field<2>("st2", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "K", "soil temperature in layer 2"});
    if (!state.has_field("st3")) state.add_field<2>("st3", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "K", "soil temperature in layer 3"});
    if (!state.has_field("st4")) state.add_field<2>("st4", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "K", "soil temperature in layer 4"});
    if (!state.has_field("sm1")) state.add_field<2>("sm1", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "total soil moisture in layer 1"});
    if (!state.has_field("sm2")) state.add_field<2>("sm2", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "total soil moisture in layer 2"});
    if (!state.has_field("sm3")) state.add_field<2>("sm3", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "total soil moisture in layer 3"});
    if (!state.has_field("sm4")) state.add_field<2>("sm4", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "total soil moisture in layer 4"});
    if (!state.has_field("sl1")) state.add_field<2>("sl1", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "liquid soil moisture in layer 1"});
    if (!state.has_field("sl2")) state.add_field<2>("sl2", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "liquid soil moisture in layer 2"});
    if (!state.has_field("sl3")) state.add_field<2>("sl3", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "liquid soil moisture in layer 3"});
    if (!state.has_field("sl4")) state.add_field<2>("sl4", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "m3 m-3", "liquid soil moisture in layer 4"});
    if (!state.has_field("sfemis")) state.add_field<2>("sfemis", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "1", "surface longwave emissivity"});


    if (!state.has_field("swdn_sfc")) state.add_field<2>("swdn_sfc", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "W m-2", "surface downward shortwave radiative flux"});
    if (!state.has_field("swup_sfc")) state.add_field<2>("swup_sfc", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "W m-2", "surface upward shortwave radiative flux"});
    if (!state.has_field("lwdn_sfc")) state.add_field<2>("lwdn_sfc", {ny, nx}, Core::FieldMetadata{Core::GridStaggering::Surface, "W m-2", "surface downward longwave radiative flux"});

    const auto add = [&](const char* name, const char* unit, const char* description, Real value = 0) {
        state.add_field<2>(name, {ny, nx}, {Core::GridStaggering::Surface, unit, description});
        Kokkos::deep_copy(state.get_field<2>(name).get_mutable_device_data(), value);
    };
    add("noah_qsurf", "kg kg-1", "Previous Noah surface specific humidity", real(-1));
    add("noah_rain_mass", "kg m-2", "Liquid precipitation since the last Noah update");
    add("noah_snow_mass", "kg m-2", "Solid precipitation since the last Noah update");
    m_use_tco_ocean = (ocean_scheme == "tco_ocean") ? 1 : 0; // false/true: 0/1 
}

void LandProcess::init() {
    load_land_state();
    register_openacc();
    init_vvm_land_sfcdif_wrf();
}

void LandProcess::load_land_state() {
    const auto& th_v = th_ref_.get(state_, "th").get_device_data();
    const auto& pibar_v = pibar_ref_.get(state_, "pibar").get_device_data();
    const auto& topo_v = topo_ref_.get(state_, "topo").get_device_data();
    const auto canopy = canopy_ref_.get(state_, "canopy").get_device_data();
    const auto snow_depth = snwdph_ref_.get(state_, "snwdph").get_device_data();
    const auto snow_water = sneqv_ref_.get(state_, "sneqv").get_device_data();
    const auto& Tg = Tg_ref_.get(state_, "Tg").get_device_data();
    const Kokkos::Array<Core::Field<2>::ViewType, 4> soil_temperature{
        st1_ref_.get(state_, "st1").get_mutable_device_data(),
        st2_ref_.get(state_, "st2").get_mutable_device_data(),
        st3_ref_.get(state_, "st3").get_mutable_device_data(),
        st4_ref_.get(state_, "st4").get_mutable_device_data()};
    const auto& sm1_v = sm1_ref_.get(state_, "sm1").get_device_data();
    const auto& sm2_v = sm2_ref_.get(state_, "sm2").get_device_data();
    const auto& sm3_v = sm3_ref_.get(state_, "sm3").get_device_data();
    const auto& sm4_v = sm4_ref_.get(state_, "sm4").get_device_data();

    const auto& sl1_v = sl1_ref_.get(state_, "sl1").get_device_data();
    const auto& sl2_v = sl2_ref_.get(state_, "sl2").get_device_data();
    const auto& sl3_v = sl3_ref_.get(state_, "sl3").get_device_data();
    const auto& sl4_v = sl4_ref_.get(state_, "sl4").get_device_data();
    
    Kokkos::parallel_for("InitLandStates", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_nx, m_ny}),
        KOKKOS_CLASS_LAMBDA(const int i, const int j) {
            const int vi = i + m_halo_x;
            const int vj = j + m_halo_y;
            int hx = topo_v(vj, vi);
            int hxp = topo_v(vj, vi) + 1;

            // NOTE: These values will be overwritten in preprocessing_and_packing
            m_islimsk(i, j) = 1;
            m_vegtype(i, j) = 2;
            m_soiltype(i, j) = 2;
            m_slopetype(i, j) = 1;
            m_prcp(i,j) = 0.0;
            m_zorl(i, j) = 0.1;
            m_cmx(i, j) = 0.;
            m_chx(i, j) = 0.;
            m_canopy(i, j) = canopy(vj, vi);
            m_snwdph(i, j) = snow_depth(vj, vi);
            m_sneqv(i, j) = snow_water(vj, vi);

            m_t1(i, j) = th_v(hx, vj, vi) * pibar_v(hx);
            // VVM uses m_t1 for m_tskin
            m_tskin(i, j) = Tg(vj, vi);

            m_smc(i, 0, j) = sm1_v(vj, vi);
            m_smc(i, 1, j) = sm2_v(vj, vi);
            m_smc(i, 2, j) = sm3_v(vj, vi);
            m_smc(i, 3, j) = sm4_v(vj, vi);

            m_slc(i, 0, j) = sl1_v(vj, vi);
            m_slc(i, 1, j) = sl2_v(vj, vi);
            m_slc(i, 2, j) = sl3_v(vj, vi);
            m_slc(i, 3, j) = sl4_v(vj, vi);

            // Unread temperature fields start at zero, so use Tg for those layers.
            for (int k = 0; k < m_nsoil; ++k) {
                auto& temperature = soil_temperature[k](vj, vi);
                if (temperature == real(0.0)) {
                    temperature = Tg(vj, vi);
                }
                m_stc(i, k, j) = temperature;
            }
        }
    );
    prepare_static_data();
}

void LandProcess::prepare_static_data() {
    const auto slope_classes =
        config_.get_value<std::string>("physics.surface_process.slope_classification", "zobler");
    if (slope_classes != "zobler" && slope_classes != "percent_bins") {
        throw std::invalid_argument("slope_classification must be zobler or percent_bins");
    }
    const bool percent_bins = slope_classes == "percent_bins";
    constexpr Kokkos::Array<int, 9> percent_to_zobler{1, 2, 2, 3, 3, 3, 3, 3, 3};
    auto& topo_v = topo_ref_.get(state_, "topo").get_device_data();
    auto& pbar_v = pbar_ref_.get(state_, "pbar").get_device_data();
    auto& pbar_up_v = pbar_up_ref_.get(state_, "pbar_up").get_device_data();

    auto z_mid_v = params_.z_mid.get_device_data();
    auto z_up_v = params_.z_up.get_device_data();

    auto& pibar_v = pibar_ref_.get(state_, "pibar").get_device_data();
    auto& pibar_up_v = pibar_up_ref_.get(state_, "pibar_up").get_device_data();

    auto& sea_land_ice_mask = sea_land_ice_mask_ref_.get(state_, "sea_land_ice_mask").get_device_data();
    auto& vegtype = vegtype_ref_.get(state_, "vegtype").get_device_data();
    auto& soiltype = soiltype_ref_.get(state_, "soiltype").get_device_data();
    auto& slopetype = slopetype_ref_.get(state_, "slopetype").get_device_data();
    auto& shdmin = shdmin_ref_.get(state_, "shdmin").get_device_data();
    auto& shdmax = shdmax_ref_.get(state_, "shdmax").get_device_data();
    auto& albedo = albedo_ref_.get(state_, "albedo").get_device_data();
    auto& gvf = gvf_ref_.get(state_, "gvf").get_device_data();
    auto& lai = lai_ref_.get(state_, "lai").get_device_data();

    const bool resume = state_.get_step() != 0;
    const auto canopy = canopy_ref_.get(state_, "canopy").get_device_data();
    const auto roughness = zorl_ref_.get(state_, "zorl").get_device_data();
    const auto cmx = cmx_ref_.get(state_, "cmx").get_device_data();
    const auto chx = chx_ref_.get(state_, "chx").get_device_data();
    const auto emissivity = sfemis_ref_.get(state_, "sfemis").get_device_data();

    int invalid = 0, missing_soil = 0;
    Kokkos::parallel_reduce("PrepareLandStaticData",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_nx, m_ny}),
        KOKKOS_CLASS_LAMBDA(const int i, const int j, int& errors, int& missing) {
            const int vi = i + m_halo_x;
            const int vj = j + m_halo_y;

            int hx = topo_v(vj, vi);
            int hxp = topo_v(vj, vi) + 1;
            VVM::Real dz = z_mid_v(hxp) - z_up_v(hx);
            m_hgt(i, j) = (dz < real(2.0)) ? real(2.0) : dz;

            m_ps(i, j) = pbar_v(hxp); 
            m_prsl1(i, j) = pbar_v(hxp);
            m_prslki(i, j) = pibar_up_v(hx) / pibar_v(hxp);

            m_sigmaf(i, j) = gvf(vj, vi) / real(100.);  // Green Vegetation Fraction
            m_lai(i, j) = lai(vj, vi);
            m_sfemis(i, j) = resume ? emissivity(vj, vi) : real(0.98);
            m_alb(i, j)    = albedo(vj, vi) / real(100.);  // Surface albedo
            m_shdmin(i, j) = shdmin(vj, vi) / real(100.); // Minimum Fractional Coverage
            m_shdmax(i, j) = shdmax(vj, vi) / real(100.); // Maximum Fractional Coverage

            // sea/land/ice, 0/1/2
            m_islimsk(i, j) = sea_land_ice_mask(vj, vi);
            if (m_islimsk(i, j) == 1) {
                const auto slope = slopetype(vj, vi);
                const auto veg = vegtype(vj, vi);
                const auto soil = soiltype(vj, vi);
                if (!(slope >= 1 && slope <= 9 && slope == int(slope) &&
                      veg >= 1 && veg <= 20 && veg == int(veg) && veg != 17 &&
                      soil >= 1 && soil <= 19 && soil == int(soil))) {
                    ++errors;
                    return;
                }
                if (soil == 14) ++missing;
                m_vegtype(i, j) = int(veg);
                m_soiltype(i, j) = int(soil);
                m_slopetype(i, j) = percent_bins ? percent_to_zobler[int(slope) - 1] : int(slope);
            }
            m_zorl(i, j) = resume ? roughness(vj, vi) : real(0.1);
            m_cmx(i, j) = resume ? cmx(vj, vi) : real(0.);
            m_chx(i, j) = resume ? chx(vj, vi) : real(0.);
            if (resume) m_canopy(i, j) = canopy(vj, vi);
        }, invalid, missing_soil);
    int counts[] = {invalid, missing_soil};
    MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_INT, MPI_SUM, grid_.get_comm());
    if (counts[0]) {
        throw std::invalid_argument("Noah land requires integer slopetype 1..9, soiltype 1..19 "
                                    "and vegtype 1..20 excluding water (17)");
    }
    if (counts[1]) {
        if (grid_.get_mpi_rank() == 0) {
            std::cout << "Noah: replacing soiltype 14 at " << counts[1]
                      << " land cells with the nearest land soil class.\n";
        }
        fill_water_soil(grid_, state_);
        Kokkos::parallel_for("UpdateLandSoil",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_nx, m_ny}),
            KOKKOS_CLASS_LAMBDA(int i, int j) {
                if (m_soiltype(i, j) == 14) m_soiltype(i, j) = soiltype(j + m_halo_y, i + m_halo_x);
            });
    }
}

void LandProcess::accumulate_precipitation(Real dt) {
    const auto rain = precip_liq_surf_flux_ref_.get(state_, "precip_liq_surf_flux").get_device_data();
    const auto snow = precip_ice_surf_flux_ref_.get(state_, "precip_ice_surf_flux").get_device_data();
    const auto liquid = state_.get_field<2>("noah_rain_mass").get_mutable_device_data();
    const auto solid = state_.get_field<2>("noah_snow_mass").get_mutable_device_data();
    Kokkos::parallel_for("LandPrecipitation",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_nx, m_ny}),
        KOKKOS_CLASS_LAMBDA(int i, int j) {
            const int x = i + m_halo_x, y = j + m_halo_y;
            liquid(y,x) += rain(y,x) * dt;
            solid(y,x) += snow(y,x) * dt;
        });
    accumulated_ = true;
}

void LandProcess::preprocessing_and_packing(Real dt) {
    auto& u_v  = u_ref_.get(state_, "u").get_device_data();
    auto& v_v  = v_ref_.get(state_, "v").get_device_data();
    auto& qv_v = qv_ref_.get(state_, "qv").get_device_data();
    // The surface radiation has considered topography
    auto& swdn_sfc_v = swdn_sfc_ref_.get(state_, "swdn_sfc").get_device_data();
    auto& swup_sfc_v = swup_sfc_ref_.get(state_, "swup_sfc").get_device_data();
    auto& lwdn_sfc_v = lwdn_sfc_ref_.get(state_, "lwdn_sfc").get_device_data();
    auto& th_v = th_ref_.get(state_, "th").get_device_data();

    auto& pibar_v = pibar_ref_.get(state_, "pibar").get_device_data();
    auto& topo_v = topo_ref_.get(state_, "topo").get_device_data();
    
    const auto qsurf = state_.get_field<2>("noah_qsurf").get_device_data();
    const auto rain = precip_liq_surf_flux_ref_.get(state_, "precip_liq_surf_flux").get_device_data();
    const auto snow = precip_ice_surf_flux_ref_.get(state_, "precip_ice_surf_flux").get_device_data();
    const auto liquid = state_.get_field<2>("noah_rain_mass").get_mutable_device_data();
    const auto solid = state_.get_field<2>("noah_snow_mass").get_mutable_device_data();
    const bool integrated = accumulated_;

    Kokkos::parallel_for("PackToLand", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_nx, m_ny}),
        KOKKOS_CLASS_LAMBDA(const int i, const int j) {
            const int vi = i + m_halo_x;
            const int vj = j + m_halo_y;

            int hx = topo_v(vj, vi);
            int hxp = topo_v(vj, vi) + 1;
            
            m_t1(i, j) = th_v(hxp, vj, vi) * pibar_v(hxp);
            m_u1(i, j) = real(0.5) * (u_v(hxp, vj, vi) + u_v(hxp, vj, vi-1));
            m_v1(i, j) = real(0.5) * (v_v(hxp, vj, vi) + v_v(hxp, vj-1, vi));
            // m_u1(i, j) = u_v(hxp, vj, vi);
            // m_v1(i, j) = v_v(hxp, vj, vi);
            m_q1(i, j) = qv_v(hxp, vj, vi) / (1 + qv_v(hxp, vj, vi));

            m_swdn(i,j) = swdn_sfc_v(vj, vi);
            m_swnet(i,j) = swdn_sfc_v(vj, vi) - swup_sfc_v(vj, vi);
            m_lwdn(i,j) = lwdn_sfc_v(vj, vi);
            m_qsurf(i,j) = m_islimsk(i,j) == 1 && qsurf(vj,vi) >= 0 ? qsurf(vj,vi) : m_q1(i,j);
            const Real r = integrated ? liquid(vj,vi) / dt : rain(vj,vi);
            const Real s = integrated ? solid(vj,vi) / dt : snow(vj,vi);
            m_prcp(i,j) = r + s;
            m_frozen_fraction(i,j) = r + s > 0 ? s / (r + s) : real(0);
            if (integrated) liquid(vj,vi) = solid(vj,vi) = 0;
        }
    );
}

void LandProcess::postprocessing_and_unpacking(bool fluxes_only) {
    const auto qsurf = state_.get_field<2>("noah_qsurf").get_mutable_device_data();
    auto& hfx_v    = hfx_ref_.get(state_, "hfx").get_mutable_device_data();
    auto& le_v     = le_ref_.get(state_, "le").get_mutable_device_data();
    auto& gfx_v     = gfx_ref_.get(state_, "gfx").get_mutable_device_data();
    
    auto& canopy_v = canopy_ref_.get(state_, "canopy").get_mutable_device_data();
    auto& snwdph_v = snwdph_ref_.get(state_, "snwdph").get_mutable_device_data();
    auto& sneqv_v = sneqv_ref_.get(state_, "sneqv").get_mutable_device_data();
    auto& st1_v    = st1_ref_.get(state_, "st1").get_mutable_device_data();
    auto& st2_v    = st2_ref_.get(state_, "st2").get_mutable_device_data();
    auto& st3_v    = st3_ref_.get(state_, "st3").get_mutable_device_data();
    auto& st4_v    = st4_ref_.get(state_, "st4").get_mutable_device_data();
    auto& sm1_v    = sm1_ref_.get(state_, "sm1").get_mutable_device_data();
    auto& sm2_v    = sm2_ref_.get(state_, "sm2").get_mutable_device_data();
    auto& sm3_v    = sm3_ref_.get(state_, "sm3").get_mutable_device_data();
    auto& sm4_v    = sm4_ref_.get(state_, "sm4").get_mutable_device_data();
    auto& sl1_v    = sl1_ref_.get(state_, "sl1").get_mutable_device_data();
    auto& sl2_v    = sl2_ref_.get(state_, "sl2").get_mutable_device_data();
    auto& sl3_v    = sl3_ref_.get(state_, "sl3").get_mutable_device_data();
    auto& sl4_v    = sl4_ref_.get(state_, "sl4").get_mutable_device_data();
    auto& Tg = Tg_ref_.get(state_, "Tg").get_mutable_device_data();
    auto& zorl = zorl_ref_.get(state_, "zorl").get_mutable_device_data();
    auto& cmx = cmx_ref_.get(state_, "cmx").get_mutable_device_data();
    auto& chx = chx_ref_.get(state_, "chx").get_mutable_device_data();
    auto& sfemis = sfemis_ref_.get(state_, "sfemis").get_mutable_device_data();
    auto& albedo = albedo_ref_.get(state_, "albedo").get_mutable_device_data();
    auto& lai = lai_ref_.get(state_, "lai").get_mutable_device_data();

    Kokkos::parallel_for("UnpackToVVM", 
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {m_nx, m_ny}),
        KOKKOS_CLASS_LAMBDA(const int i, const int j) {
            const int vi = i + m_halo_x;
            const int vj = j + m_halo_y;

            hfx_v(vj, vi) = m_hflux(i, j);
            le_v(vj, vi)  = m_evap(i, j);
            gfx_v(vj, vi)  = m_gfx(i, j);


            cmx(vj, vi) = m_cmx(i, j);
            chx(vj, vi) = m_chx(i, j);
            if (m_islimsk(i,j) == 1) qsurf(vj,vi) = Kokkos::clamp(m_qsurf(i,j), real(0), real(1));
            if (fluxes_only) return;

            Tg(vj, vi) = m_tskin(i, j);
            // NOTE: The following varaibles don't need to be unpacked unless they need to be output
            canopy_v(vj, vi) = m_canopy(i, j);
            snwdph_v(vj, vi) = m_snwdph(i, j);
            sneqv_v(vj, vi) = m_sneqv(i, j);
            albedo(vj, vi) =  m_alb(i, j) * real(100.);
            lai(vj, vi) = m_lai(i, j);
            zorl(vj, vi) = m_zorl(i, j);
            sfemis(vj, vi) = m_sfemis(i, j);
            st1_v(vj, vi) = m_stc(i, 0, j);
            st2_v(vj, vi) = m_stc(i, 1, j);
            st3_v(vj, vi) = m_stc(i, 2, j);
            st4_v(vj, vi) = m_stc(i, 3, j);
            sm1_v(vj, vi) = m_smc(i, 0, j);
            sm2_v(vj, vi) = m_smc(i, 1, j);
            sm3_v(vj, vi) = m_smc(i, 2, j);
            sm4_v(vj, vi) = m_smc(i, 3, j);
            sl1_v(vj, vi) = m_slc(i, 0, j);
            sl2_v(vj, vi) = m_slc(i, 1, j);
            sl3_v(vj, vi) = m_slc(i, 2, j);
            sl4_v(vj, vi) = m_slc(i, 3, j);
        }
    );
}


void LandProcess::run(VVM::Real dt, bool fluxes_only) {
    preprocessing_and_packing(dt);
    accumulated_ = false;

    Kokkos::fence();

// #if defined(KOKKOS_ENABLE_CUDA)
//     cudaStream_t stream = Kokkos::DefaultExecutionSpace().cuda_stream();
//     acc_set_cuda_stream(1, stream);
// #elif defined(KOKKOS_ENABLE_HIP)
//     hipStream_t stream = Kokkos::DefaultExecutionSpace().hip_stream();
// #endif




    run_vvm_land_wrapper(m_use_tco_ocean, m_nx, m_ny, m_nsoil, dt,
        m_islimsk.data(), m_vegtype.data(), m_soiltype.data(), m_slopetype.data(),
        m_sigmaf.data(), m_sfemis.data(), m_alb.data(), m_shdmin.data(), m_shdmax.data(),
        m_t1.data(), m_q1.data(), m_u1.data(), m_v1.data(), m_ps.data(), m_prsl1.data(), 
        m_prcp.data(), m_swdn.data(), m_lwdn.data(), m_swnet.data(), m_hgt.data(), m_prslki.data(),
        m_stc.data(), m_smc.data(), m_slc.data(), m_tskin.data(), 
        m_canopy.data(), m_snwdph.data(), m_sneqv.data(),
        m_hflux.data(), m_qflux.data(), m_evap.data(), m_gfx.data(), m_zorl.data(), m_cmx.data(), m_chx.data(),
        m_lai.data(), true, m_frozen_fraction.data(), m_qsurf.data());

    postprocessing_and_unpacking(fluxes_only);
    if (fluxes_only) {
        // Diagnose initial fluxes without advancing soil or snow an extra interval.
        load_land_state();
    }
}

void LandProcess::finalize() {
    unregister_openacc();
    m_frozen_fraction = {}; m_qsurf = {};
    m_islimsk = {}; m_vegtype = {}; m_soiltype = {}; m_slopetype = {};
    m_zorl = {}; m_cmx = {}; m_chx = {}; m_t1 = {}; m_q1 = {}; m_u1 = {}; m_v1 = {};
    m_ps = {}; m_prsl1 = {}; m_prcp = {}; m_swdn = {}; m_lwdn = {}; m_swnet = {};
    m_stc = {}; m_smc = {}; m_slc = {};
    m_tskin = {}; m_canopy = {}; m_snwdph = {}; m_sneqv = {};
    m_hflux = {}; m_qflux = {}; m_evap = {}; m_gfx = {}; m_lai = {};
}

void LandProcess::register_openacc() {
    MAP_KOKKOS_DEVICE(m_frozen_fraction); MAP_KOKKOS_DEVICE(m_qsurf);
    MAP_KOKKOS_DEVICE(m_islimsk); MAP_KOKKOS_DEVICE(m_vegtype); 
    MAP_KOKKOS_DEVICE(m_soiltype); MAP_KOKKOS_DEVICE(m_slopetype); MAP_KOKKOS_DEVICE(m_zorl); MAP_KOKKOS_DEVICE(m_cmx); MAP_KOKKOS_DEVICE(m_chx);
    MAP_KOKKOS_DEVICE(m_t1); MAP_KOKKOS_DEVICE(m_q1); 
    MAP_KOKKOS_DEVICE(m_u1); MAP_KOKKOS_DEVICE(m_v1);
    MAP_KOKKOS_DEVICE(m_ps); MAP_KOKKOS_DEVICE(m_prsl1); MAP_KOKKOS_DEVICE(m_prcp); 
    MAP_KOKKOS_DEVICE(m_swdn); MAP_KOKKOS_DEVICE(m_lwdn); MAP_KOKKOS_DEVICE(m_swnet); MAP_KOKKOS_DEVICE(m_hgt); MAP_KOKKOS_DEVICE(m_prslki);
    MAP_KOKKOS_DEVICE(m_sigmaf); MAP_KOKKOS_DEVICE(m_sfemis); MAP_KOKKOS_DEVICE(m_alb); MAP_KOKKOS_DEVICE(m_shdmin); MAP_KOKKOS_DEVICE(m_shdmax); MAP_KOKKOS_DEVICE(m_lai);
    MAP_KOKKOS_DEVICE(m_stc); MAP_KOKKOS_DEVICE(m_smc); MAP_KOKKOS_DEVICE(m_slc);
    MAP_KOKKOS_DEVICE(m_tskin); MAP_KOKKOS_DEVICE(m_canopy); MAP_KOKKOS_DEVICE(m_snwdph); MAP_KOKKOS_DEVICE(m_sneqv);
    MAP_KOKKOS_DEVICE(m_hflux); MAP_KOKKOS_DEVICE(m_qflux); MAP_KOKKOS_DEVICE(m_evap); MAP_KOKKOS_DEVICE(m_gfx);
}

void LandProcess::unregister_openacc() {
    UNMAP_KOKKOS_DEVICE(m_frozen_fraction); UNMAP_KOKKOS_DEVICE(m_qsurf);
    UNMAP_KOKKOS_DEVICE(m_islimsk); UNMAP_KOKKOS_DEVICE(m_vegtype); 
    UNMAP_KOKKOS_DEVICE(m_soiltype); UNMAP_KOKKOS_DEVICE(m_slopetype); UNMAP_KOKKOS_DEVICE(m_zorl); UNMAP_KOKKOS_DEVICE(m_cmx); UNMAP_KOKKOS_DEVICE(m_chx);
    UNMAP_KOKKOS_DEVICE(m_t1); UNMAP_KOKKOS_DEVICE(m_q1); 
    UNMAP_KOKKOS_DEVICE(m_u1); UNMAP_KOKKOS_DEVICE(m_v1);
    UNMAP_KOKKOS_DEVICE(m_ps); UNMAP_KOKKOS_DEVICE(m_prsl1); UNMAP_KOKKOS_DEVICE(m_prcp); 
    UNMAP_KOKKOS_DEVICE(m_swdn); UNMAP_KOKKOS_DEVICE(m_lwdn); UNMAP_KOKKOS_DEVICE(m_swnet); UNMAP_KOKKOS_DEVICE(m_hgt); UNMAP_KOKKOS_DEVICE(m_prslki);
    UNMAP_KOKKOS_DEVICE(m_sigmaf); UNMAP_KOKKOS_DEVICE(m_sfemis); UNMAP_KOKKOS_DEVICE(m_alb); UNMAP_KOKKOS_DEVICE(m_shdmin); UNMAP_KOKKOS_DEVICE(m_shdmax); UNMAP_KOKKOS_DEVICE(m_lai);
    UNMAP_KOKKOS_DEVICE(m_stc); UNMAP_KOKKOS_DEVICE(m_smc); UNMAP_KOKKOS_DEVICE(m_slc);
    UNMAP_KOKKOS_DEVICE(m_tskin); UNMAP_KOKKOS_DEVICE(m_canopy); UNMAP_KOKKOS_DEVICE(m_snwdph); UNMAP_KOKKOS_DEVICE(m_sneqv);
    UNMAP_KOKKOS_DEVICE(m_hflux); UNMAP_KOKKOS_DEVICE(m_qflux); UNMAP_KOKKOS_DEVICE(m_evap); UNMAP_KOKKOS_DEVICE(m_gfx);
}


template<size_t Dim>
void LandProcess::calculate_tendencies(const std::string& var_name, 
                                      Core::Field<Dim>& out_tendency) {
    if (var_name != "th" && var_name != "qv") return;

    auto tend = out_tendency.get_mutable_device_data();
    int ny = grid_.get_local_total_points_y();
    int nx = grid_.get_local_total_points_x();
    int h = grid_.get_halo_cells();
    const auto& rhobar = rhobar_ref_.get(state_, "rhobar").get_device_data(); // Density
    const auto& hx     = topo_ref_.get(state_, "topo").get_device_data();
    const auto& rdz = params_.rdz; 
    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();

    if (var_name == "th") {
        const auto& flux = hfx_ref_.get(state_, "hfx").get_device_data();
        Kokkos::parallel_for("SfcFlux_Tendency_TH",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{h, h}}, {{ny-h, nx-h}}),
            KOKKOS_LAMBDA(const int j, const int i) {
                int hxp = hx(j,i)+1;
                tend(hxp, j, i) += flux(j, i) * flex_height_coef_mid(hxp) * rdz() / rhobar(hxp);
            }
        );
    } 
    else if (var_name == "qv") {
        const auto& flux = le_ref_.get(state_, "le").get_device_data();
        Kokkos::parallel_for("SfcFlux_Tendency_QV",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{h, h}}, {{ny-h, nx-h}}),
            KOKKOS_LAMBDA(const int j, const int i) {
                int hxp = hx(j,i)+1;
                tend(hxp, j, i) += flux(j, i) * flex_height_coef_mid(hxp) * rdz() / rhobar(hxp);
            }
        );
    }
    return;
}

template void LandProcess::calculate_tendencies(const std::string& var_name, Core::Field<3ul>& out_tendency);

} // namespace Physics
} // namespace VVM
