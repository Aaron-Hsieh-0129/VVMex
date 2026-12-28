// Turbulence scheme for Shuts & Grey (1994)

#include "TurbulenceProcess.hpp"
#include "core/configuration/SpongeProfile.hpp"
#include "UnitHorizontalDiffusionRate.hpp"
#include "core/boundary/HorizontalBoundaryStencils.hpp"
#include "core/geometry/GeometryKind.hpp"
#include "core/geometry/HorizontalLocation.hpp"
#include "core/initialization/StartupCollectives.hpp"
#include "dynamics/operators/HorizontalFluxDivergence.hpp"
#include "dynamics/operators/HorizontalScalarGradient.hpp"

#include <iostream>
#include <cmath>
#include <algorithm>
#include <limits>

namespace VVM {
namespace Physics {

namespace {

// Keep only the geometry used by deformation/coefficient kernels. Capturing
// three complete HorizontalGeometryDeviceViews brings geographic coordinates,
// inverse metrics and unused transforms into every GPU launch.
struct TurbulenceGeometryDeviceView {
    Core::Geometry::SymmetricTensorDeviceView g_cov;
    Core::Geometry::Matrix2DeviceView physical_to_contravariant;
    Core::Geometry::GeometryField2D sqrt_g;
    VVM::Real dq1, dq2, rdq1, rdq2;
};

TurbulenceGeometryDeviceView
make_turbulence_geometry_device_view(const Core::Geometry::HorizontalGeometry& geometry,
    const Core::Geometry::HorizontalLocation location) {
    const auto geom = geometry.device_view(location);
    return {geom.g_cov,
        geom.physical_to_contravariant,
        geom.sqrt_g,
        geom.dq1,
        geom.dq2,
        geom.rdq1,
        geom.rdq2};
}

struct CovariantHorizontalStrain {
    VVM::Real r11 = VVM::real(0.0);
    VVM::Real r12 = VVM::real(0.0);
    VVM::Real r22 = VVM::real(0.0);
};

template <typename U1View, typename U2View>
KOKKOS_INLINE_FUNCTION CovariantHorizontalStrain
horizontal_strain_at_t(const U1View& u1,
    const U2View& u2,
    const int k,
    const int j,
    const int i,
    const TurbulenceGeometryDeviceView& geom) noexcept {
    const VVM::Real u1_t = VVM::real(0.5) * (u1(k, j, i) + u1(k, j, i - 1));
    const VVM::Real u2_t = VVM::real(0.5) * (u2(k, j, i) + u2(k, j - 1, i));

    const VVM::Real du1_dq1 = (u1(k, j, i) - u1(k, j, i - 1)) * geom.rdq1;
    const VVM::Real du2_dq2 = (u2(k, j, i) - u2(k, j - 1, i)) * geom.rdq2;

    const VVM::Real du1_dq2 =
        VVM::real(0.25) *
        (u1(k, j + 1, i) + u1(k, j + 1, i - 1) - u1(k, j - 1, i) - u1(k, j - 1, i - 1)) * geom.rdq2;
    const VVM::Real du2_dq1 =
        VVM::real(0.25) *
        (u2(k, j, i + 1) + u2(k, j - 1, i + 1) - u2(k, j, i - 1) - u2(k, j - 1, i - 1)) * geom.rdq1;

    const VVM::Real half_rdq1 = VVM::real(0.5) * geom.rdq1;
    const VVM::Real half_rdq2 = VVM::real(0.5) * geom.rdq2;

    const VVM::Real dg11_dq1 = (geom.g_cov.a11(j, i + 1) - geom.g_cov.a11(j, i - 1)) * half_rdq1;
    const VVM::Real dg11_dq2 = (geom.g_cov.a11(j + 1, i) - geom.g_cov.a11(j - 1, i)) * half_rdq2;

    const VVM::Real dg12_dq1 = (geom.g_cov.a12(j, i + 1) - geom.g_cov.a12(j, i - 1)) * half_rdq1;
    const VVM::Real dg12_dq2 = (geom.g_cov.a12(j + 1, i) - geom.g_cov.a12(j - 1, i)) * half_rdq2;

    const VVM::Real dg22_dq1 = (geom.g_cov.a22(j, i + 1) - geom.g_cov.a22(j, i - 1)) * half_rdq1;
    const VVM::Real dg22_dq2 = (geom.g_cov.a22(j + 1, i) - geom.g_cov.a22(j - 1, i)) * half_rdq2;

    const VVM::Real g11 = geom.g_cov.a11(j, i);
    const VVM::Real g12 = geom.g_cov.a12(j, i);
    const VVM::Real g22 = geom.g_cov.a22(j, i);

    CovariantHorizontalStrain result;

    // R_ab = nabla_a u_b + nabla_b u_a
    //      = (L_u g)_ab
    //
    // This is the symmetric deformation tensor expressed
    // in the covariant generalized-coordinate basis.
    result.r11 =
        u1_t * dg11_dq1 + u2_t * dg11_dq2 + VVM::real(2.0) * (g11 * du1_dq1 + g12 * du2_dq1);
    result.r22 =
        u1_t * dg22_dq1 + u2_t * dg22_dq2 + VVM::real(2.0) * (g12 * du1_dq2 + g22 * du2_dq2);
    result.r12 = u1_t * dg12_dq1 + u2_t * dg12_dq2 + g12 * du1_dq1 + g22 * du2_dq1 + g11 * du1_dq2 +
                 g12 * du2_dq2;

    return result;
}

template <typename U1View, typename U2View>
KOKKOS_INLINE_FUNCTION CovariantHorizontalStrain
horizontal_strain_at_z(const U1View& u1,
    const U2View& u2,
    const int k,
    const int j,
    const int i,
    const TurbulenceGeometryDeviceView& geom) noexcept {
    const VVM::Real u1_z = VVM::real(0.5) * (u1(k, j, i) + u1(k, j + 1, i));
    const VVM::Real u2_z = VVM::real(0.5) * (u2(k, j, i) + u2(k, j, i + 1));

    const VVM::Real du1_dq1 =
        VVM::real(0.25) *
        (u1(k, j, i + 1) + u1(k, j + 1, i + 1) - u1(k, j, i - 1) - u1(k, j + 1, i - 1)) * geom.rdq1;
    const VVM::Real du2_dq2 =
        VVM::real(0.25) *
        (u2(k, j + 1, i) + u2(k, j + 1, i + 1) - u2(k, j - 1, i) - u2(k, j - 1, i + 1)) * geom.rdq2;

    const VVM::Real du1_dq2 = (u1(k, j + 1, i) - u1(k, j, i)) * geom.rdq2;
    const VVM::Real du2_dq1 = (u2(k, j, i + 1) - u2(k, j, i)) * geom.rdq1;

    const VVM::Real half_rdq1 = VVM::real(0.5) * geom.rdq1;
    const VVM::Real half_rdq2 = VVM::real(0.5) * geom.rdq2;

    const VVM::Real dg11_dq1 = (geom.g_cov.a11(j, i + 1) - geom.g_cov.a11(j, i - 1)) * half_rdq1;
    const VVM::Real dg11_dq2 = (geom.g_cov.a11(j + 1, i) - geom.g_cov.a11(j - 1, i)) * half_rdq2;

    const VVM::Real dg12_dq1 = (geom.g_cov.a12(j, i + 1) - geom.g_cov.a12(j, i - 1)) * half_rdq1;
    const VVM::Real dg12_dq2 = (geom.g_cov.a12(j + 1, i) - geom.g_cov.a12(j - 1, i)) * half_rdq2;

    const VVM::Real dg22_dq1 = (geom.g_cov.a22(j, i + 1) - geom.g_cov.a22(j, i - 1)) * half_rdq1;
    const VVM::Real dg22_dq2 = (geom.g_cov.a22(j + 1, i) - geom.g_cov.a22(j - 1, i)) * half_rdq2;

    const VVM::Real g11 = geom.g_cov.a11(j, i);
    const VVM::Real g12 = geom.g_cov.a12(j, i);
    const VVM::Real g22 = geom.g_cov.a22(j, i);

    CovariantHorizontalStrain result;

    result.r11 =
        u1_z * dg11_dq1 + u2_z * dg11_dq2 + VVM::real(2.0) * (g11 * du1_dq1 + g12 * du2_dq1);
    result.r22 =
        u1_z * dg22_dq1 + u2_z * dg22_dq2 + VVM::real(2.0) * (g12 * du1_dq2 + g22 * du2_dq2);
    result.r12 = u1_z * dg12_dq1 + u2_z * dg12_dq2 + g12 * du1_dq1 + g22 * du2_dq1 + g11 * du1_dq2 +
                 g12 * du2_dq2;

    return result;
}

KOKKOS_INLINE_FUNCTION
VVM::Real
physical_normal_strain_norm_squared(const CovariantHorizontalStrain& strain,
    const TurbulenceGeometryDeviceView& geom,
    const int j,
    const int i) noexcept {
    const VVM::Real b11 = geom.physical_to_contravariant.a11(j, i);
    const VVM::Real b12 = geom.physical_to_contravariant.a12(j, i);
    const VVM::Real b21 = geom.physical_to_contravariant.a21(j, i);
    const VVM::Real b22 = geom.physical_to_contravariant.a22(j, i);

    const VVM::Real p11 =
        b11 * b11 * strain.r11 + VVM::real(2.0) * b11 * b21 * strain.r12 + b21 * b21 * strain.r22;
    const VVM::Real p22 =
        b12 * b12 * strain.r11 + VVM::real(2.0) * b12 * b22 * strain.r12 + b22 * b22 * strain.r22;

    return p11 * p11 + p22 * p22;
}

KOKKOS_INLINE_FUNCTION
VVM::Real
physical_horizontal_shear_12(const CovariantHorizontalStrain& strain,
    const TurbulenceGeometryDeviceView& geom,
    const int j,
    const int i) noexcept {
    const VVM::Real b11 = geom.physical_to_contravariant.a11(j, i);
    const VVM::Real b12 = geom.physical_to_contravariant.a12(j, i);
    const VVM::Real b21 = geom.physical_to_contravariant.a21(j, i);
    const VVM::Real b22 = geom.physical_to_contravariant.a22(j, i);

    return b11 * b12 * strain.r11 + (b11 * b22 + b21 * b12) * strain.r12 + b21 * b22 * strain.r22;
}

struct EddyCoefficients {
    Core::Field<3>::ViewType km, kh, kz, kq;
    Real horizontal_minimum, vertical_minimum;

    KOKKOS_INLINE_FUNCTION void
    store(int k, int j, int i, bool active, Real momentum, Real heat, Real cap) const {
        km(k, j, i) = active ? Kokkos::min(Kokkos::max(momentum, horizontal_minimum), cap) : 0;
        kh(k, j, i) = active ? Kokkos::min(Kokkos::max(heat, horizontal_minimum), cap) : 0;
        kz(k, j, i) = active ? Kokkos::min(Kokkos::max(momentum, vertical_minimum), cap) : 0;
        kq(k, j, i) = active ? Kokkos::min(Kokkos::max(heat, vertical_minimum), cap) : 0;
    }
};

struct UnitVerticalDiffusionRate {
    Core::Field<1>::ViewType rho, rho_up, flex_mid, flex_up;
    Real inverse_dz_squared;
    int top_k;

    KOKKOS_INLINE_FUNCTION void
    operator()(const int k, Real& maximum) const {
        if (!(rho(k) > real(0.0))) {
            maximum = Kokkos::Experimental::infinity_v<Real>;
            return;
        }
        // Scalar interior rows and the closed-top zeta/scalar row.
        Real scalar_rate = flex_mid(k) * flex_up(k - 1) * rho_up(k - 1) /
                           rho(k) * inverse_dz_squared;
        Real vorticity_rate = real(0.0);
        if (k < top_k) {
            scalar_rate += flex_mid(k) * flex_up(k) * rho_up(k) /
                           rho(k) * inverse_dz_squared;
            if (!(rho_up(k) > real(0.0))) {
                maximum = Kokkos::Experimental::infinity_v<Real>;
                return;
            }
            // Both physical xi and eta have this staggered vertical row.
            vorticity_rate = flex_up(k) / rho_up(k) * inverse_dz_squared *
                             (flex_mid(k + 1) * rho(k + 1) + flex_mid(k) * rho(k));
        }
        if (!Kokkos::isfinite(scalar_rate) || !Kokkos::isfinite(vorticity_rate) ||
            scalar_rate < real(0.0) || vorticity_rate < real(0.0)) {
            maximum = Kokkos::Experimental::infinity_v<Real>;
            return;
        }
        maximum = Kokkos::max(maximum, Kokkos::max(scalar_rate, vorticity_rate));
    }
};

} // namespace

TurbulenceProcess::TurbulenceProcess(const Utils::ConfigurationManager& config,
    const Core::Grid& grid,
    const Core::Parameters& params,
    Core::HaloExchanger& halo_exchanger,
    Core::State& state)
    : config_(config), grid_(grid), params_(params), halo_exchanger_(halo_exchanger),
      masks_(grid.get_local_total_points_z(),
          grid.get_local_total_points_y(),
          grid.get_local_total_points_x()) {
    implicit_momentum_sponge_ = Core::uses_implicit_momentum_sponge(config_);
    const auto floor = [&](const char* key, Real fallback) {
        const Real value = config_.get_value<Real>(key, fallback);
        if (!std::isfinite(value) || value < real(0)) {
            throw std::invalid_argument(std::string(key) + " must be finite and nonnegative.");
        }
        return value;
    };
    const Real minimum = floor("physics.turbulence.minimum_diffusivity_m2_s", real(1));
    horizontal_minimum_ = floor("physics.turbulence.minimum_horizontal_diffusivity_m2_s", minimum);
    vertical_minimum_ = floor("physics.turbulence.minimum_vertical_diffusivity_m2_s", minimum);
    coefficient_cap_enabled_ =
        config_.get_value<bool>("physics.turbulence.coefficient_cap.enable", false);
    coefficient_cap_safety_factor_ =
        config_.get_value<Real>("physics.turbulence.coefficient_cap.safety_factor", real(0.8));
    if (coefficient_cap_enabled_ &&
        (!std::isfinite(coefficient_cap_safety_factor_) ||
            coefficient_cap_safety_factor_ <= real(0.0) ||
            coefficient_cap_safety_factor_ >= real(1.0))) {
        throw std::invalid_argument("Turbulence coefficient_cap.safety_factor must be between 0 and 1.");
    }
    if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian) {
        // Allocate/upload once, outside the timestep and any graph capture.
        divergence_ = decltype(divergence_)("Turbulence horizontal divergence");
        gradient_ = decltype(gradient_)("Turbulence horizontal gradient");
        gradient_uv_ = decltype(gradient_uv_)("Turbulence horizontal UV gradient");
        Kokkos::deep_copy(divergence_,
            Dynamics::Operators::make_horizontal_flux_divergence_device_view(grid_.geometry()));
        Kokkos::deep_copy(gradient_,
            Dynamics::Operators::make_horizontal_scalar_gradient_device_view(grid_.geometry()));
        Kokkos::deep_copy(gradient_uv_,
            Dynamics::Operators::make_horizontal_scalar_gradient_at_uv_device_view(
                grid_.geometry()));
    }

    const std::array<int, 3> dims{grid.get_local_total_points_z(),
        grid.get_local_total_points_y(),
        grid.get_local_total_points_x()};
    const auto add_coefficient = [&](const char* name, const char* description) {
        if (!state.has_field(name)) {
            state.add_field<3>(name, dims,
                Core::FieldMetadata{Core::GridStaggering::Centered, "m2 s-1", description});
        }
    };
    add_coefficient("RKM", "horizontal turbulent eddy viscosity");
    add_coefficient("RKH", "horizontal turbulent eddy diffusivity");
    add_coefficient("RKZ", "vertical turbulent eddy viscosity");
    add_coefficient("RKQ", "vertical turbulent eddy diffusivity");

    dynamics_vars_ = {"xi", "eta", "zeta"};
    thermodynamics_vars_ = {"th", "qv"};
    if (config.get_value<bool>("physics.p3.enable_p3", false)) {
        thermodynamics_vars_.insert(thermodynamics_vars_.end(),
            {"qc", "qr", "qi", "nc", "nr", "ni", "bm", "qm"});
    }
    const auto& tracer_names = state.get_tracer_names();
    thermodynamics_vars_.insert(thermodynamics_vars_.end(),
        tracer_names.begin(),
        tracer_names.end());
}

void
TurbulenceProcess::initialize(Core::State& state) {
    int nz = grid_.get_local_total_points_z();
    int ny = grid_.get_local_total_points_y();
    int nx = grid_.get_local_total_points_x();

    auto dims = std::array<int, 3>{nz, ny, nx};
    const auto tendency_metadata = [&state](const std::string& var_name) {
        const auto& metadata = state.get_field<3>(var_name).get_metadata();
        std::string units;
        if (metadata.units == "1") {
            units = "s-1";
        }
        else if (metadata.units == "s-1") {
            units = "s-2";
        }
        else if (!metadata.units.empty()) {
            units = metadata.units + " s-1";
        }
        const std::string long_name =
            metadata.long_name.empty() ? var_name + " tendency" : metadata.long_name + " tendency";
        return Core::FieldMetadata{metadata.grid_staggering, units, long_name};
    };
    for (const auto& var_name : thermodynamics_vars_) {
        std::string fe_tendency_name = "fe_tendency_" + var_name;
        if (!state.has_field(fe_tendency_name)) {
            state.add_field<3>(fe_tendency_name, dims, tendency_metadata(var_name));
        }
    }
    for (const auto& var_name : dynamics_vars_) {
        std::string fe_tendency_name = "fe_tendency_" + var_name;
        if (!state.has_field(fe_tendency_name)) {
            if (var_name == "zeta") {
                state.add_field<2>(fe_tendency_name, {ny, nx}, tendency_metadata(var_name));
            }
            else {
                state.add_field<3>(fe_tendency_name, dims, tendency_metadata(var_name));
            }
        }
    }
    Kokkos::deep_copy(dx_, params_.dx);
    Kokkos::deep_copy(dy_, params_.dy);
    Kokkos::deep_copy(dz_, params_.dz);
    Kokkos::deep_copy(rdx_, params_.rdx);
    Kokkos::deep_copy(rdy_, params_.rdy);
    Kokkos::deep_copy(rdz_, params_.rdz);
    Kokkos::deep_copy(rdx2_, params_.rdx2);
    Kokkos::deep_copy(rdy2_, params_.rdy2);
    Kokkos::deep_copy(rdz2_, params_.rdz2);
    Kokkos::deep_copy(grav_, params_.gravity);

    vk_ = 0.4;
    deld_ = std::pow(dx_ * dy_ * dz_, 1.0 / 3.0);
    ramd0s_ = std::pow(0.23 * deld_, 2.0);
    if (grid_.get_mpi_rank() == 0) {
        std::cout << "[Turbulence] RKM/RKH minimum_m2_s=" << horizontal_minimum_
                  << " RKZ/RKQ minimum_m2_s=" << vertical_minimum_
                  << " coefficient_cap=" << (coefficient_cap_enabled_ ? "on" : "off")
                  << std::endl;
    }

    init_boundary_masks(state);
    if (coefficient_cap_enabled_) {
        initialize_diffusion_bound(state);
    }
    return;
}

Real
TurbulenceProcess::prepare_diffusion_step(Core::State& state, Real dt) {
    if (!coefficient_cap_enabled_) {
        initialize_diffusion_bound(state);
    }
    // Seed the first prediction from initialized winds, before the first physics step.
    compute_coefficients(state, dt);
    return unit_diffusion_rate_bound_;
}

void
TurbulenceProcess::initialize_diffusion_bound(Core::State& state) {
    const int h = grid_.get_halo_cells();
    const int nx = grid_.get_local_physical_points_x();
    const int ny = grid_.get_local_physical_points_y();
    const int top_k = grid_.get_local_total_points_z() - h - 1;
    const UnitVerticalDiffusionRate vertical{state.get_field<1>("rhobar").get_device_data(),
        state.get_field<1>("rhobar_up").get_device_data(),
        params_.flex_height_coef_mid.get_device_data(),
        params_.flex_height_coef_up.get_device_data(), rdz2_, top_k};
    Real local[2], global[2];
    if (grid_.geometry().kind() == Core::Geometry::GeometryKind::Cartesian) {
        local[0] = real(2) * ((grid_.get_global_points_x() > 1 ? rdx2_ : real(0)) +
                              (grid_.get_global_points_y() > 1 ? rdy2_ : real(0)));
    }
    else {
        const detail::UnitHorizontalDiffusionRate horizontal{divergence_, h, nx};
        Kokkos::parallel_reduce("UnitHorizontalTurbulenceDiffusionRate",
            Kokkos::RangePolicy<>(0, nx * ny), horizontal, Kokkos::Max<Real>(local[0]));
    }
    Kokkos::parallel_reduce("UnitVerticalTurbulenceDiffusionRate",
        Kokkos::RangePolicy<>(h, top_k + 1), vertical, Kokkos::Max<Real>(local[1]));
    // Compute ranks only: IO-server ranks never enter this initialization.
#if defined(ENABLE_NCCL)
    Kokkos::View<Real*> send("turbulence cap local rates", 2),
        receive("turbulence cap global rates", 2);
    Kokkos::deep_copy(send, Kokkos::View<const Real*, Kokkos::HostSpace>(local, 2));
    Core::StartupCollectives::check_nccl(ncclAllReduce(send.data(), receive.data(),
        2, VVM_NCCL_REAL, ncclMax, state.get_nccl_comm(), state.get_cuda_stream()));
    Core::StartupCollectives::finish(state.get_cuda_stream());
    Kokkos::deep_copy(Kokkos::View<Real*, Kokkos::HostSpace>(global, 2), receive);
#else
    MPI_Allreduce(local, global, 2, VVM_MPI_REAL, MPI_MAX, grid_.get_cart_comm());
#endif
    unit_diffusion_rate_bound_ = global[0] + global[1];
    if (!std::isfinite(unit_diffusion_rate_bound_) ||
        unit_diffusion_rate_bound_ <= real(0.0)) {
        throw std::runtime_error("Invalid geometry or reference profiles for turbulence coefficient cap.");
    }
    if (coefficient_cap_enabled_ && grid_.get_mpi_rank() == 0) {
        const Real dt = params_.get_value_host(params_.dt);
        std::cout << "[Turbulence] Coefficient cap enabled: safety_factor="
                  << coefficient_cap_safety_factor_ << " horizontal_unit_rate=" << global[0]
                  << " vertical_unit_rate=" << global[1]
                  << " dt_s=" << dt << " Km_Kh_cap_m2_s=" << diffusivity_cap(dt)
                  << "; closure formula and physics schedules unchanged" << std::endl;
    }
}

Real
TurbulenceProcess::diffusivity_cap(Real dt) const {
    if (!coefficient_cap_enabled_) {
        return std::numeric_limits<Real>::infinity();
    }
    if (!std::isfinite(dt) || dt <= real(0.0) || unit_diffusion_rate_bound_ <= real(0.0)) {
        throw std::logic_error("A positive timestep and initialized turbulence coefficient cap are required.");
    }
    return coefficient_cap_safety_factor_ / (dt * unit_diffusion_rate_bound_);
}

void
TurbulenceProcess::init_boundary_masks(Core::State& state) {
    const auto& ITYPEU = ITYPEU_ref_.get(state, "ITYPEU").get_device_data();
    const auto& ITYPEV = ITYPEV_ref_.get(state, "ITYPEV").get_device_data();
    const auto& ITYPEW = ITYPEW_ref_.get(state, "ITYPEW").get_device_data();
    const auto& hx = topo_ref_.get(state, "topo").get_device_data();

    int nz = grid_.get_local_total_points_z();
    int ny = grid_.get_local_total_points_y();
    int nx = grid_.get_local_total_points_x();
    int h = grid_.get_halo_cells();
    int max_topo = params_.max_topo_idx;

    auto masks = masks_;
    const bool cartesian = grid_.geometry().kind() == Core::Geometry::GeometryKind::Cartesian;

    masks_.reset_to_ones();

    Kokkos::parallel_for("Init_DH_Topo_Inside",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{h, h}}, {{ny - h, nx - h}}),
        KOKKOS_LAMBDA(const int j, const int i) {
            // Cartesian VVM masks K=2..HX inclusive and closes vertical diffusion at K=1.
            const int top = static_cast<int>(hx(j, i));
            const int end = cartesian ? top + 1 : top;
            for (int k = h; k < end; ++k) {
                masks.turn_off_all(k, j, i);
            }
            if (cartesian) {
                masks.turn_off(h - 1, j, i, WW1);
                masks.turn_off(h - 1, j, i, WW2);
            }
        });

    Kokkos::parallel_for("Init_DH_ITYPEW",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{max_topo + 1, ny - h, nx - h}}),
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            if (ITYPEW(k, j, i) != 1) {
                masks.turn_off(k, j, i - 1, UU1);
                masks.turn_off(k, j, i - 1, UV1);
                masks.turn_off(k, j, i - 1, UW1);
                masks.turn_off(k, j - 1, i, VU1);
                masks.turn_off(k, j - 1, i, VV1);
                masks.turn_off(k, j - 1, i, VW1);

                masks.turn_off(k, j, i - 1, UU2);
                masks.turn_off(k, j, i - 1, UV2);
                masks.turn_off(k, j, i - 1, UW2);
                masks.turn_off(k, j - 1, i, VU2);
                masks.turn_off(k, j - 1, i, VV2);
                masks.turn_off(k, j - 1, i, VW2);

                masks.turn_off(k, j, i + 1, WU2);
                masks.turn_off(k, j, i - 1, WU1);
                masks.turn_off(k, j + 1, i, WV2);
                masks.turn_off(k, j - 1, i, WV1);
                masks.turn_off(k + 1, j, i, WW2);
                masks.turn_off(k - 1, j, i, WW1);
            }
        });

    Kokkos::parallel_for("Init_DH_ITYPEU",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h, ny - h, nx - h}}),
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            if (ITYPEU(k, j, i) != 1) {
                masks.turn_off(k, j, i + 1, UU2);
                masks.turn_off(k, j, i - 1, UU1);
                masks.turn_off(k, j + 1, i, UV2);
                masks.turn_off(k, j - 1, i, UV1);
                masks.turn_off(k + 1, j, i, UW2);
                masks.turn_off(k - 1, j, i, UW1);
            }
        });

    Kokkos::parallel_for("Init_DH_ITYPEV",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h, ny - h, nx - h}}),
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            if (ITYPEV(k, j, i) != 1) {
                masks.turn_off(k, j, i + 1, VU2);
                masks.turn_off(k, j, i - 1, VU1);
                masks.turn_off(k, j + 1, i, VV2);
                masks.turn_off(k, j - 1, i, VV1);
                masks.turn_off(k + 1, j, i, VW2);
                masks.turn_off(k - 1, j, i, VW1);
            }
        });

    Kokkos::parallel_for("Init_DH_ITYPEW_2D",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{0, 0}}, {{nz, nx}}),
        KOKKOS_LAMBDA(const int k, const int i) {
            // North Boundary
            if (ITYPEW(k, ny - h, i) != 1) {
                masks.turn_off(k, ny - h - 1, i, VU1);
                masks.turn_off(k, ny - h - 1, i, VV1);
                masks.turn_off(k, ny - h - 1, i, VW1);
                masks.turn_off(k, ny - h - 1, i, VU2);
                masks.turn_off(k, ny - h - 1, i, VV2);
                masks.turn_off(k, ny - h - 1, i, VW2);
                masks.turn_off(k, ny - h - 1, i, WV1);
            }
            // South Boundary
            if (ITYPEW(k, h - 1, i) != 1) {
                masks.turn_off(k, h, i, WV2);
            }

            if (ITYPEU(k, ny - h, i) != 1) {
                masks.turn_off(k, ny - h - 1, i, UV1);
            }
            if (ITYPEU(k, h - 1, i) != 1) {
                masks.turn_off(k, h, i, UV2);
            }

            if (ITYPEV(k, ny - h, i) != 1) {
                masks.turn_off(k, ny - h - 1, i, VV1);
            }
            if (ITYPEV(k, h - 1, i) != 1) {
                masks.turn_off(k, h, i, VV2);
            }
        });

    Kokkos::parallel_for("Init_DH_Edge_X",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{0, 0}}, {{nz, ny}}),
        KOKKOS_LAMBDA(const int k, const int j) {
            // East Boundary
            if (ITYPEW(k, j, nx - h) != 1) {
                masks.turn_off(k, j, nx - h - 1, UU1);
                masks.turn_off(k, j, nx - h - 1, UV1);
                masks.turn_off(k, j, nx - h - 1, UW1);
                masks.turn_off(k, j, nx - h - 1, UU2);
                masks.turn_off(k, j, nx - h - 1, UV2);
                masks.turn_off(k, j, nx - h - 1, UW2);
                masks.turn_off(k, j, nx - h - 1, WU1);
            }
            // West Boundary
            if (ITYPEW(k, j, h - 1) != 1) {
                masks.turn_off(k, j, h, WU2);
            }

            if (ITYPEU(k, j, nx - h) != 1) {
                masks.turn_off(k, j, nx - h - 1, UU1);
            }
            if (ITYPEU(k, j, h - 1) != 1) {
                masks.turn_off(k, j, h, UU2);
            }

            if (ITYPEV(k, j, nx - h) != 1) {
                masks.turn_off(k, j, nx - h - 1, VU1);
            }
            if (ITYPEV(k, j, h - 1) != 1) {
                masks.turn_off(k, j, h, VU2);
            }
        });

    if (cartesian) {
        return;
    }

    Kokkos::parallel_for("Init_DH_WW_Bound",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{0, 0}}, {{ny, nx}}),
        KOKKOS_LAMBDA(const int j, const int i) {
            int NN = static_cast<int>(hx(j, i));
            if (NN > 1 && ITYPEW(NN - 1, j, i) == 0) {
                masks.turn_off(NN, j, i, WW1);
                masks.turn_off(NN, j, i, WU1);
                masks.turn_off(NN, j, i, WU2);
                masks.turn_off(NN, j, i, WV1);
                masks.turn_off(NN, j, i, WV2);
            }
            if (NN > 1 && ITYPEV(NN, j, i) == 0) {
                masks.turn_off(NN, j, i, VU1);
                masks.turn_off(NN, j, i, VU2);
                masks.turn_off(NN, j, i, VV1);
                masks.turn_off(NN, j, i, VW1);
            }
            if (NN > 1 && ITYPEU(NN, j, i) == 0) {
                masks.turn_off(NN, j, i, UU1);
                masks.turn_off(NN, j, i, UU2);
                masks.turn_off(NN, j, i, UV1);
                masks.turn_off(NN, j, i, UV2);
                masks.turn_off(NN, j, i, UW1);
            }
        });
}

void
TurbulenceProcess::compute_coefficients(Core::State& state, VVM::Real dt) {
    if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian) {
        compute_generalized_deformation(state);
        compute_generalized_coefficients(state, dt);
        return;
    }

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const auto& u = u_ref_.get(state, "u").get_device_data();
    const auto& v = v_ref_.get(state, "v").get_device_data();
    const auto& w = w_ref_.get(state, "w").get_device_data();
    const auto& R_xi = R_xi_ref_.get(state, "R_xi").get_device_data();
    const auto& R_eta = R_eta_ref_.get(state, "R_eta").get_device_data();
    const auto& R_zeta = R_zeta_ref_.get(state, "R_zeta").get_device_data();
    const auto& th = th_ref_.get(state, "th").get_device_data();
    const auto& z_mid = params_.z_mid.get_device_data();
    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();
    const auto& ITYPEU = ITYPEU_ref_.get(state, "ITYPEU").get_device_data();
    const auto& ITYPEV = ITYPEV_ref_.get(state, "ITYPEV").get_device_data();
    const auto& ITYPEW = ITYPEW_ref_.get(state, "ITYPEW").get_device_data();

    const EddyCoefficients coefficients{RKM_ref_.get(state, "RKM").get_mutable_device_data(),
        RKH_ref_.get(state, "RKH").get_mutable_device_data(),
        RKZ_ref_.get(state, "RKZ").get_mutable_device_data(),
        RKQ_ref_.get(state, "RKQ").get_mutable_device_data(),
        horizontal_minimum_, vertical_minimum_};

    const VVM::Real rdx = rdx_;
    const VVM::Real rdy = rdy_;
    const VVM::Real rdz = rdz_;

    const VVM::Real grav = grav_;
    const VVM::Real vk = vk_;
    const VVM::Real ramd0s = ramd0s_;
    const Real volume_cap = real(0.8) * deld_ * deld_ / dt;
    const Real critmx = coefficient_cap_enabled_
        ? std::min(volume_cap, diffusivity_cap(dt)) : volume_cap;

    const auto& masks = masks_;
    Kokkos::parallel_for("ShuttsGray_Coeffs",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h, ny - h, nx - h}}),
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            VVM::Real du_dx = (u(k, j, i) - u(k, j, i - 1)) * rdx;
            VVM::Real dv_dy = (v(k, j, i) - v(k, j - 1, i)) * rdy;
            VVM::Real dw_dz = flex_height_coef_mid(k) * (w(k, j, i) - w(k - 1, j, i)) * rdz;

            VVM::Real TERM1 =
                Kokkos::pow(R_zeta(k, j - 1, i - 1), real(2.)) +
                Kokkos::pow(R_zeta(k, j, i - 1), real(2.)) +
                Kokkos::pow(R_zeta(k, j - 1, i), real(2.)) +
                Kokkos::pow(R_zeta(k, j, i), real(2.)) + Kokkos::pow(R_eta(k, j, i - 1), real(2.)) +
                Kokkos::pow(R_eta(k, j, i), real(2.)) +
                Kokkos::pow(R_eta(k - 1, j, i - 1), real(2.)) +
                Kokkos::pow(R_eta(k - 1, j, i), real(2.)) +
                Kokkos::pow(R_xi(k, j - 1, i), real(2.)) + Kokkos::pow(R_xi(k, j, i), real(2.)) +
                Kokkos::pow(R_xi(k - 1, j - 1, i), real(2.)) +
                Kokkos::pow(R_xi(k - 1, j, i), real(2.));

            TERM1 =
                real(0.25) * TERM1 + real(2.0) * (du_dx * du_dx + dv_dy * dv_dy + dw_dz * dw_dz);

            if (ITYPEW(k, j, i) != 1) {
                TERM1 = real(0.);
            }

            // N^2
            VVM::Real DDY_top = grav * flex_height_coef_up(k) * (th(k + 1, j, i) - th(k, j, i)) *
                                rdz / (th(k + 1, j, i) + th(k, j, i)) * masks.val(k, j, i, WW1);

            VVM::Real DDY_bot = grav * flex_height_coef_up(k - 1) *
                                (th(k, j, i) - th(k - 1, j, i)) * rdz /
                                (th(k, j, i) + th(k - 1, j, i)) * masks.val(k, j, i, WW2);

            VVM::Real DDY = DDY_top + DDY_bot;

            // Mixing Length
            VVM::Real z = z_mid(k);
            VVM::Real ZROUGH = real(2e-4);
            VVM::Real DDX = (ramd0s * vk * vk * Kokkos::pow(z + ZROUGH, real(2.))) /
                            (ramd0s + vk * vk * Kokkos::pow(z + ZROUGH, real(2.)));

            // Richardson Number
            VVM::Real Ri = DDY / TERM1;

            // E. Km, Kh
            VVM::Real rkm_val = real(0.0);
            VVM::Real rkh_val = real(0.0);
            VVM::Real sqrt_TERM1 = Kokkos::sqrt(TERM1);

            if (TERM1 == real(0.)) {
                rkm_val = real(0.);
                rkh_val = real(0.);
            }
            else {
                if (Ri < real(0.0)) {
                    rkm_val = sqrt_TERM1 * DDX * Kokkos::sqrt(real(1.0) - real(16.0) * Ri);
                    rkh_val =
                        sqrt_TERM1 * DDX * real(1.4) * Kokkos::sqrt(real(1.0) - real(40.0) * Ri);
                }
                else if (Ri < real(0.25)) {
                    rkm_val = sqrt_TERM1 * DDX * Kokkos::pow(real(1.) - real(4.) * Ri, real(4.));
                    rkh_val = sqrt_TERM1 * DDX * real(1.4) * (real(1.0) - real(1.2) * Ri) *
                              Kokkos::pow(real(1.) - real(4.) * Ri, real(4.));
                }
                else {
                    rkm_val = real(0.0);
                    rkh_val = real(0.0);
                }
            }

            coefficients.store(k, j, i, ITYPEW(k, j, i) == 1, rkm_val, rkh_val, critmx);
        });

    exchange_coefficients(state);
}

template <size_t Dim>
void
TurbulenceProcess::calculate_tendencies(
    Core::State& state, const std::string& var_name, Core::Field<Dim>& out_tendency) {
    const auto& RKM = RKM_ref_.get(state, "RKM").get_device_data();
    const auto& RKZ = RKZ_ref_.get(state, "RKZ").get_device_data();
    const auto& RKH = RKH_ref_.get(state, "RKH").get_device_data();
    const auto& RKQ = RKQ_ref_.get(state, "RKQ").get_device_data();
    const auto& var = state.get_field<3>(var_name).get_device_data();
    auto& tend = out_tendency.get_mutable_device_data();
    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();
    const auto& rhobar_up = rhobar_up_ref_.get(state, "rhobar_up").get_device_data();
    const auto& rhobar = rhobar_ref_.get(state, "rhobar").get_device_data();
    const auto& hx = topo_ref_.get(state, "topo").get_device_data();
    const auto& hxv = topov_ref_.get(state, "topov").get_device_data();

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const VVM::Real rdx2 = rdx2_;
    const VVM::Real rdy2 = rdy2_;
    const VVM::Real rdz2 = rdz2_;

    const auto masks = masks_;

    int NK2 = nz - h - 1;
    int NK1 = nz - h - 2;
    const auto& ITYPEW = ITYPEW_ref_.get(state, "ITYPEW").get_device_data();
    auto step = state.get_step();

    if constexpr (Dim == 3) {
        if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian) {
            if (var_name == "xi") {
                calculate_generalized_xi_tendency(state, out_tendency);
            }
            else if (var_name == "eta") {
                calculate_generalized_eta_tendency(state, out_tendency);
            }
            else {
                calculate_generalized_scalar_tendency(state, var_name, out_tendency);
            }
            return;
        }

        if (var_name == "xi") {
            Kokkos::parallel_for("Compute_Diff_Tendency_" + var_name,
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h - 1, ny - h, nx - h}}),
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                    VVM::Real d2dx2 =
                        ((RKM(k, j, i) + RKM(k, j, i + 1) + RKM(k, j + 1, i) +
                             RKM(k, j + 1, i + 1) + RKM(k + 1, j, i) + RKM(k + 1, j, i + 1) +
                             RKM(k + 1, j + 1, i) + RKM(k + 1, j + 1, i + 1)) *
                                (var(k, j, i + 1) - var(k, j, i)) * masks.val(k, j, i, VU1) -
                            (RKM(k, j, i - 1) + RKM(k, j, i) + RKM(k, j + 1, i - 1) +
                                RKM(k, j + 1, i) + RKM(k + 1, j, i - 1) + RKM(k + 1, j, i) +
                                RKM(k + 1, j + 1, i - 1) + RKM(k + 1, j + 1, i)) *
                                (var(k, j, i) - var(k, j, i - 1)) * masks.val(k, j, i, VU2)) *
                        real(0.125) * rdx2;

                    VVM::Real d2dy2 =
                        ((RKM(k, j + 1, i) + RKM(k + 1, j + 1, i)) *
                                (var(k, j + 1, i) - var(k, j, i)) * masks.val(k, j, i, VV1) -
                            (RKM(k, j, i) + RKM(k + 1, j, i)) * (var(k, j, i) - var(k, j - 1, i)) *
                                masks.val(k, j, i, VV2)) *
                        real(0.5) * rdy2;

                    VVM::Real d2dz2 =
                        (flex_height_coef_mid(k + 1) * rhobar(k + 1) *
                                (RKZ(k + 1, j, i) + RKZ(k + 1, j + 1, i)) *
                                (var(k + 1, j, i) - var(k, j, i)) * masks.val(k, j, i, VW1) -
                            flex_height_coef_mid(k) * rhobar(k) *
                                (RKZ(k, j, i) + RKZ(k, j + 1, i)) *
                                (var(k, j, i) - var(k - 1, j, i)) * masks.val(k, j, i, VW2)) *
                        real(0.5) * rdz2 / (rhobar_up(k)) * flex_height_coef_up(k);

                    tend(k, j, i) = d2dx2 + d2dy2 + d2dz2;
                });
        }
        else if (var_name == "eta") {
            Kokkos::parallel_for("Compute_Diff_Tendency_" + var_name,
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h - 1, ny - h, nx - h}}),
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                    VVM::Real d2dx2 =
                        ((RKM(k, j, i + 1) + RKM(k + 1, j, i + 1)) *
                                (var(k, j, i + 1) - var(k, j, i)) * masks.val(k, j, i, UU1) -
                            (RKM(k, j, i) + RKM(k + 1, j, i)) * (var(k, j, i) - var(k, j, i - 1)) *
                                masks.val(k, j, i, UU2)) *
                        real(0.5) * rdx2;

                    VVM::Real d2dy2 =
                        ((RKM(k, j, i) + RKM(k, j, i + 1) + RKM(k, j + 1, i) +
                             RKM(k, j + 1, i + 1) + RKM(k + 1, j, i) + RKM(k + 1, j, i + 1) +
                             RKM(k + 1, j + 1, i) + RKM(k + 1, j + 1, i + 1)) *
                                (var(k, j + 1, i) - var(k, j, i)) * masks.val(k, j, i, UV1) -
                            (RKM(k, j - 1, i) + RKM(k, j - 1, i + 1) + RKM(k, j, i) +
                                RKM(k, j, i + 1) + RKM(k + 1, j - 1, i) + RKM(k + 1, j - 1, i + 1) +
                                RKM(k + 1, j, i) + RKM(k + 1, j, i + 1)) *
                                (var(k, j, i) - var(k, j - 1, i)) * masks.val(k, j, i, UV2)) *
                        real(0.125) * rdy2;

                    VVM::Real d2dz2 =
                        (flex_height_coef_mid(k + 1) * rhobar(k + 1) *
                                (RKZ(k + 1, j, i) + RKZ(k + 1, j, i + 1)) *
                                (var(k + 1, j, i) - var(k, j, i)) * masks.val(k, j, i, UW1) -
                            flex_height_coef_mid(k) * rhobar(k) *
                                (RKZ(k, j, i) + RKZ(k, j, i + 1)) *
                                (var(k, j, i) - var(k - 1, j, i)) * masks.val(k, j, i, UW2)) *
                        real(0.5) * rdz2 / rhobar_up(k) * flex_height_coef_up(k);

                    tend(k, j, i) = d2dx2 + d2dy2 + d2dz2;
                });
        }
        else {
            Kokkos::parallel_for("Compute_Diff_Tendency_" + var_name,
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h, ny - h, nx - h}}),
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                    VVM::Real d2dx2 =
                        real(0.5) *
                        ((RKH(k, j, i + 1) + RKH(k, j, i)) * (var(k, j, i + 1) - var(k, j, i)) *
                                masks.val(k, j, i, WU1) -
                            (RKH(k, j, i) + RKH(k, j, i - 1)) * (var(k, j, i) - var(k, j, i - 1)) *
                                masks.val(k, j, i, WU2)) *
                        rdx2;

                    VVM::Real d2dy2 =
                        real(0.5) *
                        ((RKH(k, j + 1, i) + RKH(k, j, i)) * (var(k, j + 1, i) - var(k, j, i)) *
                                masks.val(k, j, i, WV1) -
                            (RKH(k, j, i) + RKH(k, j - 1, i)) * (var(k, j, i) - var(k, j - 1, i)) *
                                masks.val(k, j, i, WV2)) *
                        rdy2;

                    VVM::Real d2dz2 = real(0.);

                    if (k == nz - h - 1) {
                        d2dz2 = -real(0.5) * flex_height_coef_mid(NK2) *
                                (flex_height_coef_up(NK1) * rhobar_up(NK1) *
                                    (RKQ(NK2, j, i) + RKQ(NK1, j, i)) *
                                    (var(NK2, j, i) - var(NK1, j, i))) /
                                rhobar(NK2) * rdz2;
                    }
                    else {
                        d2dz2 =
                            real(0.5) * flex_height_coef_mid(k) *
                            (flex_height_coef_up(k) * rhobar_up(k) *
                                    (RKQ(k + 1, j, i) + RKQ(k, j, i)) *
                                    (var(k + 1, j, i) - var(k, j, i)) * masks.val(k, j, i, WW1) -
                                flex_height_coef_up(k - 1) * rhobar_up(k - 1) *
                                    (RKQ(k, j, i) + RKQ(k - 1, j, i)) *
                                    (var(k, j, i) - var(k - 1, j, i)) * masks.val(k, j, i, WW2)) /
                            rhobar(k) * rdz2;
                    }
                    tend(k, j, i) = d2dx2 + d2dy2 + d2dz2;
                });
        }
    }
    else if constexpr (Dim == 2) {
        if (var_name == "zeta") {
            if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian) {
                calculate_generalized_zeta_tendency(state, out_tendency);
                return;
            }

            Kokkos::parallel_for("Compute_Diff_Tendency_" + var_name,
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{h, h}}, {{ny - h, nx - h}}),
                KOKKOS_LAMBDA(const int j, const int i) {
                    VVM::Real d2dx2 = ((RKM(NK2, j, i + 1) + RKM(NK2, j + 1, i + 1)) *
                                              (var(NK2, j, i + 1) - var(NK2, j, i)) -
                                          (RKM(NK2, j, i) + RKM(NK2, j + 1, i)) *
                                              (var(NK2, j, i) - var(NK2, j, i - 1))) *
                                      real(0.5) * rdx2;

                    VVM::Real d2dy2 = ((RKM(NK2, j + 1, i) + RKM(NK2, j + 1, i + 1)) *
                                              (var(NK2, j + 1, i) - var(NK2, j, i)) -
                                          (RKM(NK2, j, i) + RKM(NK2, j, i + 1)) *
                                              (var(NK2, j, i) - var(NK2, j - 1, i))) *
                                      real(0.5) * rdy2;

                    VVM::Real d2dz2 =
                        -(flex_height_coef_up(NK1) * rhobar_up(NK1) *
                            (RKZ(NK2, j, i) + RKZ(NK2, j, i + 1) + RKZ(NK2, j + 1, i) +
                                RKZ(NK2, j + 1, i + 1) + RKZ(NK1, j, i) + RKZ(NK1, j, i + 1) +
                                RKZ(NK1, j + 1, i) + RKZ(NK1, j + 1, i + 1)) *
                            (var(NK2, j, i) - var(NK1, j, i))) *
                        real(0.125) * rdz2 / rhobar(NK2) * flex_height_coef_mid(NK2);

                    tend(j, i) = d2dx2 + d2dy2 + d2dz2;
                });
        }
    }
}

void
TurbulenceProcess::compute_generalized_deformation(Core::State& state) {
    using Core::Geometry::HorizontalLocation;

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const auto& u1 = u_con_ref_.get(state, "u_con").get_device_data();
    const auto& u2 = v_con_ref_.get(state, "v_con").get_device_data();
    const auto& w = w_ref_.get(state, "w").get_device_data();

    auto& R_xi = R_xi_ref_.get(state, "R_xi").get_mutable_device_data();
    auto& R_eta = R_eta_ref_.get(state, "R_eta").get_mutable_device_data();
    auto& R_zeta = R_zeta_ref_.get(state, "R_zeta").get_mutable_device_data();

    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();

    const auto geom_u =
        make_turbulence_geometry_device_view(grid_.geometry(), HorizontalLocation::U);
    const auto geom_v =
        make_turbulence_geometry_device_view(grid_.geometry(), HorizontalLocation::V);
    const auto geom_z =
        make_turbulence_geometry_device_view(grid_.geometry(), HorizontalLocation::Z);

    const VVM::Real rdz = rdz_;

    auto policy = Kokkos::Experimental::require(
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h - 1, h - 1, h - 1}}, {{nz - h, ny - h, nx - h}}),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);

    Kokkos::parallel_for("Generalized_Turbulence_Deformation",
        policy,
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            const VVM::Real vertical_scale = flex_height_coef_up(k) * rdz;

            // ----------------------------------------------------
            // R_eta:
            //
            // R_a3 =
            //     partial_a(w)
            //   + g_ab partial_z(u^b)
            //
            // evaluated at U.
            // ----------------------------------------------------

            const VVM::Real dw_dq1_u = (w(k, j, i + 1) - w(k, j, i)) * geom_u.rdq1;

            const VVM::Real dw_dq2_u =
                real(0.25) *
                (w(k, j + 1, i) + w(k, j + 1, i + 1) - w(k, j - 1, i) - w(k, j - 1, i + 1)) *
                geom_u.rdq2;

            const VVM::Real du1_dz_u = (u1(k + 1, j, i) - u1(k, j, i)) * vertical_scale;

            const VVM::Real du2_dz_u =
                real(0.25) *
                (u2(k + 1, j, i) + u2(k + 1, j, i + 1) + u2(k + 1, j - 1, i) +
                    u2(k + 1, j - 1, i + 1) - u2(k, j, i) - u2(k, j, i + 1) - u2(k, j - 1, i) -
                    u2(k, j - 1, i + 1)) *
                vertical_scale;

            const VVM::Real r13_u =
                dw_dq1_u + geom_u.g_cov.a11(j, i) * du1_dz_u + geom_u.g_cov.a12(j, i) * du2_dz_u;

            const VVM::Real r23_u =
                dw_dq2_u + geom_u.g_cov.a12(j, i) * du1_dz_u + geom_u.g_cov.a22(j, i) * du2_dz_u;

            R_eta(k, j, i) = geom_u.physical_to_contravariant.a11(j, i) * r13_u +
                             geom_u.physical_to_contravariant.a21(j, i) * r23_u;

            // ----------------------------------------------------
            // R_xi at V.
            // ----------------------------------------------------

            const VVM::Real dw_dq1_v =
                real(0.25) *
                (w(k, j, i + 1) + w(k, j + 1, i + 1) - w(k, j, i - 1) - w(k, j + 1, i - 1)) *
                geom_v.rdq1;

            const VVM::Real dw_dq2_v = (w(k, j + 1, i) - w(k, j, i)) * geom_v.rdq2;

            const VVM::Real du1_dz_v =
                real(0.25) *
                (u1(k + 1, j, i) + u1(k + 1, j + 1, i) + u1(k + 1, j, i - 1) +
                    u1(k + 1, j + 1, i - 1) - u1(k, j, i) - u1(k, j + 1, i) - u1(k, j, i - 1) -
                    u1(k, j + 1, i - 1)) *
                vertical_scale;

            const VVM::Real du2_dz_v = (u2(k + 1, j, i) - u2(k, j, i)) * vertical_scale;

            const VVM::Real r13_v =
                dw_dq1_v + geom_v.g_cov.a11(j, i) * du1_dz_v + geom_v.g_cov.a12(j, i) * du2_dz_v;

            const VVM::Real r23_v =
                dw_dq2_v + geom_v.g_cov.a12(j, i) * du1_dz_v + geom_v.g_cov.a22(j, i) * du2_dz_v;

            R_xi(k, j, i) = geom_v.physical_to_contravariant.a12(j, i) * r13_v +
                            geom_v.physical_to_contravariant.a22(j, i) * r23_v;

            // ----------------------------------------------------
            // Horizontal shear.
            //
            // No explicit RLL tan(phi)/R term is needed.
            // Metric derivatives provide the connection contribution.
            // ----------------------------------------------------

            const auto horizontal_strain = horizontal_strain_at_z(u1, u2, k, j, i, geom_z);

            R_zeta(k, j, i) = physical_horizontal_shear_12(horizontal_strain, geom_z, j, i);
        });
}

void
TurbulenceProcess::compute_generalized_coefficients(Core::State& state, VVM::Real dt) {
    using Core::Geometry::HorizontalLocation;

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const auto& u1 = u_con_ref_.get(state, "u_con").get_device_data();
    const auto& u2 = v_con_ref_.get(state, "v_con").get_device_data();
    const auto& w = w_ref_.get(state, "w").get_device_data();

    const auto& R_xi = R_xi_ref_.get(state, "R_xi").get_device_data();
    const auto& R_eta = R_eta_ref_.get(state, "R_eta").get_device_data();
    const auto& R_zeta = R_zeta_ref_.get(state, "R_zeta").get_device_data();
    const auto& th = th_ref_.get(state, "th").get_device_data();

    const auto& z_mid = params_.z_mid.get_device_data();
    const Real dz = dz_;

    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();

    const auto& ITYPEW = ITYPEW_ref_.get(state, "ITYPEW").get_device_data();

    const EddyCoefficients coefficients{RKM_ref_.get(state, "RKM").get_mutable_device_data(),
        RKH_ref_.get(state, "RKH").get_mutable_device_data(),
        RKZ_ref_.get(state, "RKZ").get_mutable_device_data(),
        RKQ_ref_.get(state, "RKQ").get_mutable_device_data(),
        horizontal_minimum_, vertical_minimum_};

    const auto geom_t =
        make_turbulence_geometry_device_view(grid_.geometry(), HorizontalLocation::T);

    const VVM::Real rdz = rdz_;
    const VVM::Real grav = grav_;
    const VVM::Real vk = vk_;
    const bool limit_coefficients = coefficient_cap_enabled_;
    const Real stable_coefficient_cap = diffusivity_cap(dt);

    const auto masks = masks_;

    auto policy = Kokkos::Experimental::require(
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h, ny - h, nx - h}}),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);

    Kokkos::parallel_for("Generalized_ShuttsGray_Coeffs",
        policy,
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            const auto horizontal_strain = horizontal_strain_at_t(u1, u2, k, j, i, geom_t);

            // Project normal strain at T and shear at Z before averaging the squares.
            const auto square = [](Real x) { return x * x; };
            const Real horizontal_term =
                real(0.5) * physical_normal_strain_norm_squared(horizontal_strain, geom_t, j, i) +
                real(0.25) * (square(R_zeta(k, j - 1, i - 1)) + square(R_zeta(k, j - 1, i)) +
                                 square(R_zeta(k, j, i - 1)) + square(R_zeta(k, j, i)));

            const VVM::Real vertical_shear_term =
                real(0.25) *
                (R_eta(k, j, i - 1) * R_eta(k, j, i - 1) + R_eta(k, j, i) * R_eta(k, j, i) +
                    R_eta(k - 1, j, i - 1) * R_eta(k - 1, j, i - 1) +
                    R_eta(k - 1, j, i) * R_eta(k - 1, j, i) +
                    R_xi(k, j - 1, i) * R_xi(k, j - 1, i) + R_xi(k, j, i) * R_xi(k, j, i) +
                    R_xi(k - 1, j - 1, i) * R_xi(k - 1, j - 1, i) +
                    R_xi(k - 1, j, i) * R_xi(k - 1, j, i));

            const VVM::Real dw_dz = flex_height_coef_mid(k) * (w(k, j, i) - w(k - 1, j, i)) * rdz;

            VVM::Real TERM1 = horizontal_term + vertical_shear_term + real(2.0) * dw_dz * dw_dz;
            TERM1 = Kokkos::max(TERM1, real(0.0));

            if (ITYPEW(k, j, i) != 1) {
                TERM1 = real(0.0);
            }

            const VVM::Real DDY_top = grav * flex_height_coef_up(k) *
                                      (th(k + 1, j, i) - th(k, j, i)) * rdz /
                                      (th(k + 1, j, i) + th(k, j, i)) * masks.val(k, j, i, WW1);

            const VVM::Real DDY_bot = grav * flex_height_coef_up(k - 1) *
                                      (th(k, j, i) - th(k - 1, j, i)) * rdz /
                                      (th(k, j, i) + th(k - 1, j, i)) * masks.val(k, j, i, WW2);

            const VVM::Real DDY = DDY_top + DDY_bot;

            // Cartesian closure uses nominal dz even on a stretched vertical grid.
            const VVM::Real horizontal_cell_area = geom_t.sqrt_g(j, i) * geom_t.dq1 * geom_t.dq2;

            const VVM::Real deld =
                Kokkos::pow(horizontal_cell_area * dz, real(1.0) / real(3.0));

            const VVM::Real ramd0s = Kokkos::pow(real(0.23) * deld, real(2.0));

            const Real volume_cap = real(0.8) * deld * deld / dt;
            const Real critmx = limit_coefficients
                                    ? Kokkos::min(volume_cap, stable_coefficient_cap) : volume_cap;

            const VVM::Real z = z_mid(k);

            const VVM::Real ZROUGH = real(2e-4);

            const VVM::Real vk2z2 = vk * vk * Kokkos::pow(z + ZROUGH, real(2.0));

            const VVM::Real DDX = ramd0s * vk2z2 / (ramd0s + vk2z2);

            VVM::Real rkm_val = real(0.0);

            VVM::Real rkh_val = real(0.0);

            if (TERM1 > real(0.0)) {
                const VVM::Real Ri = DDY / TERM1;

                const VVM::Real sqrt_TERM1 = Kokkos::sqrt(TERM1);

                if (Ri < real(0.0)) {
                    rkm_val = sqrt_TERM1 * DDX * Kokkos::sqrt(real(1.0) - real(16.0) * Ri);
                    rkh_val =
                        sqrt_TERM1 * DDX * real(1.4) * Kokkos::sqrt(real(1.0) - real(40.0) * Ri);
                }
                else if (Ri < real(0.25)) {
                    const VVM::Real f = Kokkos::pow(real(1.0) - real(4.0) * Ri, real(4.0));
                    rkm_val = sqrt_TERM1 * DDX * f;
                    rkh_val = sqrt_TERM1 * DDX * real(1.4) * (real(1.0) - real(1.2) * Ri) * f;
                }
            }

            coefficients.store(k, j, i, ITYPEW(k, j, i) == 1, rkm_val, rkh_val, critmx);
        });

    exchange_coefficients(state);
}

void
TurbulenceProcess::exchange_coefficients(Core::State& state) {
    const std::vector<Core::Field<3>*> fields{&RKM_ref_.get(state, "RKM"),
        &RKH_ref_.get(state, "RKH"), &RKZ_ref_.get(state, "RKZ"), &RKQ_ref_.get(state, "RKQ")};
    halo_exchanger_.exchange_multiple_halos(fields);
    if (grid_.horizontal_specification().topology.q2 == Core::HorizontalEdgeTopology::Bounded) {
        Core::Boundary::HorizontalBoundaryStencils wall(grid_);
        for (auto* field : fields) {
            wall.fill_physical_q2_neumann_halos(*field);
        }
    }
}

void
TurbulenceProcess::calculate_generalized_scalar_tendency(
    Core::State& state, const std::string& var_name, Core::Field<3>& out_tendency) {
    using Dynamics::Operators::load_scalar_stencil_at_t;

    const auto& RKH = RKH_ref_.get(state, "RKH").get_device_data();
    const auto& RKQ = RKQ_ref_.get(state, "RKQ").get_device_data();
    const auto& var = state.get_field<3>(var_name).get_device_data();
    auto& tend = out_tendency.get_mutable_device_data();

    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();
    const auto& rhobar_up = rhobar_up_ref_.get(state, "rhobar_up").get_device_data();
    const auto& rhobar = rhobar_ref_.get(state, "rhobar").get_device_data();

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const bool bounded =
        grid_.horizontal_specification().topology.q2 == Core::HorizontalEdgeTopology::Bounded;
    const bool south = bounded && grid_.get_local_physical_start_y() == 0;
    const bool north =
        bounded && grid_.get_local_physical_end_y() == grid_.get_global_points_y() - 1;
    const int NK2 = nz - h - 1;
    const int NK1 = nz - h - 2;
    const VVM::Real rdz2 = rdz2_;

    const auto masks = masks_;

    const auto gradient = gradient_;

    const auto divergence = divergence_;

    auto policy = Kokkos::Experimental::require(
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h, ny - h, nx - h}}),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);

    Kokkos::parallel_for("Generalized_Compute_Diff_Tendency_" + var_name,
        policy,
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            const auto grad =
                gradient().calculate_uv_around_t(j, i, load_scalar_stencil_at_t(var, k, j, i));

            const VVM::Real kh_e =
                real(0.5) * (RKH(k, j, i + 1) + RKH(k, j, i)) * masks.val(k, j, i, WU1);

            const VVM::Real kh_w =
                real(0.5) * (RKH(k, j, i) + RKH(k, j, i - 1)) * masks.val(k, j, i, WU2);

            const VVM::Real kh_n =
                real(0.5) * (RKH(k, j + 1, i) + RKH(k, j, i)) * masks.val(k, j, i, WV1);

            const VVM::Real kh_s =
                real(0.5) * (RKH(k, j, i) + RKH(k, j - 1, i)) * masks.val(k, j, i, WV2);

            const VVM::Real horizontal = divergence().at_t(j,
                i,
                kh_e * grad.q1_at_u_j_i,
                kh_w * grad.q1_at_u_j_im1,
                north && j == ny - h - 1 ? real(0.0) : kh_n * grad.q2_at_v_j_i,
                south && j == h ? real(0.0) : kh_s * grad.q2_at_v_jm1_i);

            VVM::Real vertical = real(0.0);

            if (k == NK2) {
                vertical =
                    -real(0.5) * flex_height_coef_mid(NK2) *
                    (flex_height_coef_up(NK1) * rhobar_up(NK1) * (RKQ(NK2, j, i) + RKQ(NK1, j, i)) *
                        (var(NK2, j, i) - var(NK1, j, i))) /
                    rhobar(NK2) * rdz2;
            }
            else {
                vertical =
                    real(0.5) * flex_height_coef_mid(k) *
                    (flex_height_coef_up(k) * rhobar_up(k) * (RKQ(k + 1, j, i) + RKQ(k, j, i)) *
                            (var(k + 1, j, i) - var(k, j, i)) * masks.val(k, j, i, WW1) -
                        flex_height_coef_up(k - 1) * rhobar_up(k - 1) *
                            (RKQ(k, j, i) + RKQ(k - 1, j, i)) * (var(k, j, i) - var(k - 1, j, i)) *
                            masks.val(k, j, i, WW2)) /
                    rhobar(k) * rdz2;
            }

            tend(k, j, i) = horizontal + vertical;
        });
}

void
TurbulenceProcess::calculate_generalized_zeta_tendency(Core::State& state,
    Core::Field<2>& out_tendency) {

    using Dynamics::Operators::load_scalar_stencil_at_z;

    const auto& RKM = RKM_ref_.get(state, "RKM").get_device_data();
    const auto& RKZ = RKZ_ref_.get(state, "RKZ").get_device_data();
    const auto& zeta = state.get_field<3>("zeta").get_device_data();

    auto& tend = out_tendency.get_mutable_device_data();

    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();
    const auto& rhobar_up = rhobar_up_ref_.get(state, "rhobar_up").get_device_data();
    const auto& rhobar = rhobar_ref_.get(state, "rhobar").get_device_data();

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const int NK2 = nz - h - 1;
    const int NK1 = nz - h - 2;

    const VVM::Real rdz2 = rdz2_;

    const auto gradient = gradient_;

    const auto divergence = divergence_;

    auto policy = Kokkos::Experimental::require(
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{h, h}}, {{ny - h, nx - h}}),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);

    const bool implicit_vertical = implicit_momentum_sponge_;
    Kokkos::parallel_for("Generalized_Turbulence_Zeta",
        policy,
        KOKKOS_LAMBDA(const int j, const int i) {
            const auto grad =
                gradient().calculate_vu_around_z(j, i, load_scalar_stencil_at_z(zeta, NK2, j, i));

            const VVM::Real km_e = real(0.5) * (RKM(NK2, j, i + 1) + RKM(NK2, j + 1, i + 1));

            const VVM::Real km_w = real(0.5) * (RKM(NK2, j, i) + RKM(NK2, j + 1, i));

            const VVM::Real km_n = real(0.5) * (RKM(NK2, j + 1, i) + RKM(NK2, j + 1, i + 1));

            const VVM::Real km_s = real(0.5) * (RKM(NK2, j, i) + RKM(NK2, j, i + 1));

            const VVM::Real horizontal = divergence().at_z(j,
                i,
                km_e * grad.q1_at_v_j_ip1,
                km_w * grad.q1_at_v_j_i,
                km_n * grad.q2_at_u_jp1_i,
                km_s * grad.q2_at_u_j_i);

            const VVM::Real kz_vertical =
                (RKZ(NK2, j, i) + RKZ(NK2, j, i + 1) + RKZ(NK2, j + 1, i) + RKZ(NK2, j + 1, i + 1) +
                    RKZ(NK1, j, i) + RKZ(NK1, j, i + 1) + RKZ(NK1, j + 1, i) +
                    RKZ(NK1, j + 1, i + 1)) *
                real(0.125);

            const VVM::Real vertical = -flex_height_coef_up(NK1) * rhobar_up(NK1) *
                                       flex_height_coef_mid(NK2) * kz_vertical *
                                       (zeta(NK2, j, i) - zeta(NK1, j, i)) * rdz2 / rhobar(NK2);

            tend(j, i) = implicit_vertical ? horizontal : horizontal + vertical;
        });
}

void
TurbulenceProcess::calculate_generalized_xi_tendency(Core::State& state,
    Core::Field<3>& out_tendency) {
    using Dynamics::Operators::load_scalar_stencil_at_v;

    const auto& RKM = RKM_ref_.get(state, "RKM").get_device_data();
    const auto& RKZ = RKZ_ref_.get(state, "RKZ").get_device_data();

    const auto& xi = state.get_field<3>("xi").get_device_data();
    auto& tend = out_tendency.get_mutable_device_data();

    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();

    const auto& rhobar = rhobar_ref_.get(state, "rhobar").get_device_data();
    const auto& rhobar_up = rhobar_up_ref_.get(state, "rhobar_up").get_device_data();

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const VVM::Real rdz2 = rdz2_;
    const auto masks = masks_;

    const auto gradient = gradient_uv_;

    const auto divergence = divergence_;

    auto policy = Kokkos::Experimental::require(
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h - 1, ny - h, nx - h}}),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);

    const bool implicit_vertical = implicit_momentum_sponge_;
    Kokkos::parallel_for("Generalized_Compute_Diff_Tendency_xi",
        policy,
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            const auto grad =
                gradient().calculate_zt_around_v(j, i, load_scalar_stencil_at_v(xi, k, j, i));

            const VVM::Real km_e =
                real(0.125) * (RKM(k, j, i) + RKM(k, j, i + 1) + RKM(k, j + 1, i) +
                                  RKM(k, j + 1, i + 1) + RKM(k + 1, j, i) + RKM(k + 1, j, i + 1) +
                                  RKM(k + 1, j + 1, i) + RKM(k + 1, j + 1, i + 1));

            const VVM::Real km_w =
                real(0.125) * (RKM(k, j, i - 1) + RKM(k, j, i) + RKM(k, j + 1, i - 1) +
                                  RKM(k, j + 1, i) + RKM(k + 1, j, i - 1) + RKM(k + 1, j, i) +
                                  RKM(k + 1, j + 1, i - 1) + RKM(k + 1, j + 1, i));

            const VVM::Real km_n = real(0.5) * (RKM(k, j + 1, i) + RKM(k + 1, j + 1, i));

            const VVM::Real km_s = real(0.5) * (RKM(k, j, i) + RKM(k + 1, j, i));

            const VVM::Real horizontal = divergence().at_v(j,
                i,
                km_e * grad.q1_at_z_j_i * masks.val(k, j, i, VU1),
                km_w * grad.q1_at_z_j_im1 * masks.val(k, j, i, VU2),
                km_n * grad.q2_at_t_jp1_i * masks.val(k, j, i, VV1),
                km_s * grad.q2_at_t_j_i * masks.val(k, j, i, VV2));

            const VVM::Real vertical =
                real(0.5) * flex_height_coef_up(k) *
                (flex_height_coef_mid(k + 1) * rhobar(k + 1) *
                        (RKZ(k + 1, j, i) + RKZ(k + 1, j + 1, i)) *
                        (xi(k + 1, j, i) - xi(k, j, i)) * masks.val(k, j, i, VW1) -
                    flex_height_coef_mid(k) * rhobar(k) * (RKZ(k, j, i) + RKZ(k, j + 1, i)) *
                        (xi(k, j, i) - xi(k - 1, j, i)) * masks.val(k, j, i, VW2)) *
                rdz2 / rhobar_up(k);

            tend(k, j, i) = implicit_vertical ? horizontal : horizontal + vertical;
        });
}

void
TurbulenceProcess::calculate_generalized_eta_tendency(Core::State& state,
    Core::Field<3>& out_tendency) {
    using Dynamics::Operators::load_scalar_stencil_at_u;

    const auto& RKM = RKM_ref_.get(state, "RKM").get_device_data();
    const auto& RKZ = RKZ_ref_.get(state, "RKZ").get_device_data();

    const auto& eta = state.get_field<3>("eta").get_device_data();
    auto& tend = out_tendency.get_mutable_device_data();

    const auto& flex_height_coef_mid = params_.flex_height_coef_mid.get_device_data();
    const auto& flex_height_coef_up = params_.flex_height_coef_up.get_device_data();
    const auto& rhobar = rhobar_ref_.get(state, "rhobar").get_device_data();
    const auto& rhobar_up = rhobar_up_ref_.get(state, "rhobar_up").get_device_data();

    const int nz = grid_.get_local_total_points_z();
    const int ny = grid_.get_local_total_points_y();
    const int nx = grid_.get_local_total_points_x();
    const int h = grid_.get_halo_cells();

    const VVM::Real rdz2 = rdz2_;

    const auto masks = masks_;

    const auto gradient = gradient_uv_;

    const auto divergence = divergence_;

    auto policy = Kokkos::Experimental::require(
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{h, h, h}}, {{nz - h - 1, ny - h, nx - h}}),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);

    const bool implicit_vertical = implicit_momentum_sponge_;
    Kokkos::parallel_for("Generalized_Compute_Diff_Tendency_eta",
        policy,
        KOKKOS_LAMBDA(const int k, const int j, const int i) {
            const auto grad =
                gradient().calculate_tz_around_u(j, i, load_scalar_stencil_at_u(eta, k, j, i));

            const VVM::Real km_e = real(0.5) * (RKM(k, j, i + 1) + RKM(k + 1, j, i + 1));

            const VVM::Real km_w = real(0.5) * (RKM(k, j, i) + RKM(k + 1, j, i));

            const VVM::Real km_n =
                real(0.125) * (RKM(k, j, i) + RKM(k, j + 1, i) + RKM(k, j, i + 1) +
                                  RKM(k, j + 1, i + 1) + RKM(k + 1, j, i) + RKM(k + 1, j + 1, i) +
                                  RKM(k + 1, j, i + 1) + RKM(k + 1, j + 1, i + 1));

            const VVM::Real km_s =
                real(0.125) * (RKM(k, j - 1, i) + RKM(k, j, i) + RKM(k, j - 1, i + 1) +
                                  RKM(k, j, i + 1) + RKM(k + 1, j - 1, i) + RKM(k + 1, j, i) +
                                  RKM(k + 1, j - 1, i + 1) + RKM(k + 1, j, i + 1));

            const VVM::Real horizontal = divergence().at_u(j,
                i,
                km_e * grad.q1_at_t_j_ip1 * masks.val(k, j, i, UU1),
                km_w * grad.q1_at_t_j_i * masks.val(k, j, i, UU2),
                km_n * grad.q2_at_z_j_i * masks.val(k, j, i, UV1),
                km_s * grad.q2_at_z_jm1_i * masks.val(k, j, i, UV2));

            const VVM::Real vertical =
                real(0.5) * flex_height_coef_up(k) *
                (flex_height_coef_mid(k + 1) * rhobar(k + 1) *
                        (RKZ(k + 1, j, i) + RKZ(k + 1, j, i + 1)) *
                        (eta(k + 1, j, i) - eta(k, j, i)) * masks.val(k, j, i, UW1) -
                    flex_height_coef_mid(k) * rhobar(k) * (RKZ(k, j, i) + RKZ(k, j, i + 1)) *
                        (eta(k, j, i) - eta(k - 1, j, i)) * masks.val(k, j, i, UW2)) *
                rdz2 / rhobar_up(k);

            tend(k, j, i) = implicit_vertical ? horizontal : horizontal + vertical;
        });
}

template void TurbulenceProcess::calculate_tendencies(
    Core::State& state, const std::string& var_name, Core::Field<2ul>& out_tendency);
template void TurbulenceProcess::calculate_tendencies(
    Core::State& state, const std::string& var_name, Core::Field<3ul>& out_tendency);

} // namespace Physics
} // namespace VVM
