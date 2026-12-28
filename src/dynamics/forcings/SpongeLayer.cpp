#include "SpongeLayer.hpp"
#include "SpongeCoefficient.hpp"
#include "core/configuration/RegularLatLonModelConfiguration.hpp"
#include "core/geometry/StaggeredVectorTransform.hpp"
#include <iostream>
#include <cmath>
#include <stdexcept>

namespace VVM {
namespace Dynamics {
using Core::VerticalVelocityProfile;
namespace {
KOKKOS_INLINE_FUNCTION Real
rational_w_factor(Real f) {
    const Real q = real(100.) * f * f;
    return q / (real(1.) + q);
}

// VVM stores eta = -omega^2. Both components of curl(0, 0, w)
// therefore use a positive forward difference on their native faces.
struct VerticalCurl {
    Core::Field<3>::ViewType w;
    Core::Geometry::GeometryField2D inv_j;
    Real dq;
    int di, dj;

    KOKKOS_INLINE_FUNCTION int
    extent(int d) const {
        return w.extent(d);
    }
    KOKKOS_INLINE_FUNCTION Real
    operator()(int k, int j, int i) const {
        return inv_j(j, i) * ((w(k, j + dj, i + di) - w(k, j, i)) / dq);
    }
};
} // namespace

SpongeLayer::SpongeLayer(const Utils::ConfigurationManager& config,
    const Core::Grid& grid,
    const Core::Parameters& params,
    Core::HaloExchanger& halo_exchanger,
    Core::State& state)
    : config_(config), grid_(grid), params_(params), halo_exchanger_(halo_exchanger),
      velocity_profile_(Core::vertical_velocity_profile(config)) {
    if (velocity_profile_ == VerticalVelocityProfile::ImplicitMomentum) {
        momentum_ = std::make_unique<ImplicitMomentumSponge>(config, grid, params, halo_exchanger, state);
        return;
    }
    dynamics_vars_ = {"xi", "eta", "zeta"};
    thermodynamics_vars_ = {"th", "qv"};

    if (config.get_value<bool>("physics.p3.enable_p3", false)) {
        std::vector<std::string> p3_vars = {"qc", "qr", "qi", "nc", "nr", "ni", "bm", "qm"};
        thermodynamics_vars_.insert(thermodynamics_vars_.end(), p3_vars.begin(), p3_vars.end());
    }

    damp_thermo_ = config.get_value<bool>("dynamics.forcings.sponge_layer.damp_thermo", true);
    // Keep top zeta and the top angular momentum budget on the same drag switch.
    damp_top_zeta_ = config.get_value<bool>("dynamics.forcings.sponge_layer.damp_vort", true);
    damp_horizontal_vort_ = config.get_value<bool>(
        "dynamics.forcings.sponge_layer.damp_horizontal_vort", damp_top_zeta_);
    preserve_zonal_mean_eta_ = damp_horizontal_vort_ &&
        config.get_value<bool>("dynamics.forcings.sponge_layer.preserve_zonal_mean_eta", false);
    if (velocity_profile_ != VerticalVelocityProfile::None) {
        if (damp_horizontal_vort_ || damp_top_zeta_ ||
            Core::sponge_profile(config) != Core::SpongeProfile::Exponential) {
            throw std::runtime_error("Vertical velocity sponge requires an exponential thermal "
                                     "profile and both direct vorticity drags off.");
        }
        if (velocity_profile_ == VerticalVelocityProfile::ImplicitW) {
            if (grid.geometry().kind() != Core::Geometry::GeometryKind::Cartesian &&
                !Core::is_rll_spatial_atmosphere(config)) {
                throw std::runtime_error("Implicit w sponge requires Cartesian or a spatial RLL atmosphere.");
            }
            dynamics_vars_.clear();
        }
        else {
            dynamics_vars_ = {"xi", "eta"};
        }
        if (!damp_thermo_) {
            thermodynamics_vars_.clear();
        }
    }
    if (config.has_key("dynamics.forcings.sponge_layer.theta_mean_timescale_s")) {
        const Real tau = config.get_value<Real>("dynamics.forcings.sponge_layer.theta_mean_timescale_s");
        if (!damp_thermo_ || !std::isfinite(tau) || tau <= real(0.)) {
            throw std::runtime_error("theta_mean_timescale_s requires positive seconds and damp_thermo.");
        }
        theta_mean_timescale_ = tau;
        thermodynamics_vars_ = {"th"};
        state.add_field<3>("sponge_theta_mean",
            std::array<int, 3>{grid_.get_local_total_points_z(),
                grid_.get_local_total_points_y(), grid_.get_local_total_points_x()});
    }
}

void
SpongeLayer::initialize(Core::State& state) {
    if (momentum_) {
        momentum_->initialize();
        return;
    }
    int nz = grid_.get_local_total_points_z();
    int ny = grid_.get_local_total_points_y();
    int nx = grid_.get_local_total_points_x();
    int h = grid_.get_halo_cells();
    auto z_mid_host = params_.z_mid.get_host_data();
    auto z_up_host = params_.z_up.get_host_data();
    if (theta_mean_timescale_ > real(0.) && !config_.get_value<bool>("restart.enable", false)) {
        Kokkos::deep_copy(state.get_field<3>("sponge_theta_mean").get_mutable_device_data(),
            state.get_field<3>("th").get_device_data());
    }

    auto dims = std::array<int, 3>{nz, ny, nx};

    for (const auto& var_name : thermodynamics_vars_) {
        std::string fe_tendency_name = "fe_tendency_" + var_name;
        if (!state.has_field(fe_tendency_name)) {
            state.add_field<3>(fe_tendency_name, dims);
        }
    }
    for (const auto& var_name : dynamics_vars_) {
        std::string fe_tendency_name = "fe_tendency_" + var_name;
        if (!state.has_field(fe_tendency_name)) {
            if (var_name == "zeta") {
                state.add_field<2>(fe_tendency_name, {ny, nx});
            }
            else {
                state.add_field<3>(fe_tendency_name, dims);
            }
        }
    }
    if (!state.has_field("CGR_thermo")) {
        state.add_field<1>("CGR_thermo", {nz});
    }
    if (!state.has_field("CGR_vort")) {
        state.add_field<1>("CGR_vort", {nz});
    }

    const bool exponential = Core::sponge_profile(config_) == Core::SpongeProfile::Exponential;
    const VVM::Real top_timescale =
        config_.get_value<VVM::Real>("dynamics.forcings.sponge_layer.inv_CRAD", real(60.));
    const VVM::Real base_timescale = exponential
        ? config_.get_value<VVM::Real>("dynamics.forcings.sponge_layer.base_timescale_s", real(1800.))
        : top_timescale;
    const VVM::Real sponge_layer_base =
        config_.get_value<VVM::Real>("dynamics.forcings.sponge_layer.sponge_layer_base", -1);
    // z_up at the last physical level is the model's upper boundary.
    const VVM::Real sponge_layer_top = z_up_host(nz - h - 1);
    if (!std::isfinite(top_timescale) || top_timescale <= real(0.) ||
        !std::isfinite(base_timescale) || base_timescale <= real(0.) ||
        !std::isfinite(sponge_layer_base) || !std::isfinite(sponge_layer_top) ||
        sponge_layer_base < z_up_host(h - 1) || sponge_layer_base >= sponge_layer_top) {
        throw std::runtime_error(
            "Sponge layer requires positive finite relaxation times and a base below the model top "
            "and at or above the lower boundary.");
    }
    CRAD_ = real(1.) / top_timescale;

    auto& k_start_thermo = k_start_thermo_;
    k_start_thermo = h;
    while (k_start_thermo < nz - h && z_mid_host(k_start_thermo) < sponge_layer_base) {
        ++k_start_thermo;
    }

    auto& k_start_vort = k_start_vort_;
    k_start_vort = h;
    while (k_start_vort < nz - h && z_up_host(k_start_vort) < sponge_layer_base) {
        ++k_start_vort;
    }
    if (preserve_zonal_mean_eta_ && k_start_vort < nz - h - 1) {
        eta_row_sums_ = Kokkos::View<double*>("SpongeEtaRowSums",
            (nz - h - 1 - k_start_vort) * grid_.get_global_points_y());
    }

    std::cout << "--- Initializing Sponge Layer --- " << std::endl;
    if (grid_.get_mpi_rank() == 0) {
        std::cout << "Sponge damping: xi/eta=" << (damp_horizontal_vort_ ? "on" : "off")
                  << ", preserve zonal mean eta=" << (preserve_zonal_mean_eta_ ? "on" : "off")
                  << ", top zeta=" << (damp_top_zeta_ ? "on" : "off")
                  << ", thermodynamics=" << (damp_thermo_ ? "on" : "off") << std::endl;
    }
    std::cout << "The sponge layer for thermo variables will start at k (physical grid) = "
              << k_start_thermo - h << std::endl;
    std::cout << "The sponge layer for vort variables will start at k (physical grid) = "
              << k_start_vort - h << std::endl;
    auto& z_mid = params_.z_mid.get_device_data();
    auto& z_up = params_.z_up.get_device_data();
    auto& CGR_thermo = CGR_thermo_ref_.get(state, "CGR_thermo").get_mutable_device_data();
    auto& CGR_vort = CGR_vort_ref_.get(state, "CGR_vort").get_mutable_device_data();
    Kokkos::deep_copy(CGR_thermo, real(0.));
    Kokkos::deep_copy(CGR_vort, real(0.));

    if (velocity_profile_ != VerticalVelocityProfile::None) {
        const auto profile = config_.get_value<std::string>(
            "dynamics.forcings.sponge_layer.vertical_velocity_profile");
        const bool implicit = velocity_profile_ == VerticalVelocityProfile::ImplicitW;
        const bool rational = velocity_profile_ != VerticalVelocityProfile::SinSquared;
        Core::Field<1>::ViewType drag;
        if (implicit) {
            if (params_.max_topo_idx > h && k_start_vort <= params_.max_topo_idx + 1) {
                throw std::runtime_error("Implicit w sponge must start above the terrain.");
            }
            state.add_field<1>("implicit_w_dt_gamma", {nz});
            drag = state.get_field<1>("implicit_w_dt_gamma").get_mutable_device_data();
            Kokkos::deep_copy(drag, real(0.));
        }
        const Real dt = config_.get_value<Real>("simulation.dt_s");
        const auto rate_key = "dynamics.forcings.sponge_layer.vertical_velocity_rate_s_inv";
        const bool fixed_rate = !rational || (implicit && config_.has_key(rate_key));
        const Real rate = fixed_rate ? config_.get_value<Real>(rate_key) : real(1.) / dt;
        const Real inner_top = z_up_host(nz - h - 2);
        if (!std::isfinite(dt * rate) || rate <= real(0.) || inner_top <= sponge_layer_base) {
            throw std::runtime_error("Invalid vertical sponge strength or base height.");
        }
        if (grid_.get_mpi_rank() == 0) {
            std::cout << "Vertical velocity sponge: " << profile << ", rate = " << rate
                      << " /s" << (fixed_rate ? " (fixed)" : " (1/dt_s)")
                      << ", theta mean timescale (s) = " << theta_mean_timescale_ << std::endl;
        }
        Kokkos::parallel_for("VerticalSpongeRate",
            Kokkos::RangePolicy<>(k_start_vort, nz - h - 1),
            KOKKOS_LAMBDA(int k) {
                const Real f = (z_up(k) - sponge_layer_base) / (inner_top - sponge_layer_base);
                const Real s = Kokkos::sin(real(1.5707963267948966) * f);
                Real gamma = rate * (rational ? rational_w_factor(f) : s * s);
                if (implicit && k == k_start_vort + 1 && k < nz - h - 2) {
                    // Limit the initial rise at the second face without moving the base or peak.
                    const Real depth = inner_top - sponge_layer_base;
                    const Real lo = rational_w_factor((z_up(k - 1) - sponge_layer_base) / depth);
                    const Real hi = rational_w_factor((z_up(k + 1) - sponge_layer_base) / depth);
                    const Real t = (z_up(k) - z_up(k - 1)) / (z_up(k + 1) - z_up(k - 1));
                    gamma = Kokkos::min(gamma, rate * (lo + t * (hi - lo)));
                }
                if (implicit) {
                    drag(k) = dt * gamma;
                }
                else {
                    CGR_vort(k) = gamma / (real(1.) + dt * gamma);
                }
            });
        if (!damp_thermo_) {
            return;
        }
    }

    if (!exponential) {
        // Original VVM uses the same two midpoints for both ramps, including
        // the vorticity rate evaluated at z_up. Preserve the operation order.
        const Real base = z_mid_host(k_start_thermo - 1);
        const Real top = z_mid_host(nz - h - 1);
        const Real rate = CRAD_;
        std::cout << "Linear sponge: base = " << sponge_layer_base
                  << " m, reference midpoints = " << base << " and " << top
                  << " m, top relaxation time = " << top_timescale << " s" << std::endl;
        // A base above the highest midpoint leaves only the separate top-zeta drag.
        if (k_start_thermo == nz - h) {
            return;
        }
        Kokkos::parallel_for("linear_sponge_thermo",
            Kokkos::RangePolicy<>(k_start_thermo, nz - h),
            KOKKOS_LAMBDA(const int k) {
                CGR_thermo(k) = rate * (z_mid(k) - base) / (top - base);
            });
        Kokkos::parallel_for("linear_sponge_vort",
            Kokkos::RangePolicy<>(k_start_vort, nz - h),
            KOKKOS_LAMBDA(const int k) {
                CGR_vort(k) = rate * (z_up(k) - base) / (top - base);
            });
        return;
    }

    std::cout << "Exponential sponge: base = " << sponge_layer_base
              << " m, top = " << sponge_layer_top << " m, relaxation times = "
              << base_timescale << " s (base), " << top_timescale << " s (top)" << std::endl;
    Kokkos::parallel_for("assign_coefficient",
        Kokkos::RangePolicy<>(k_start_thermo, nz - h),
        KOKKOS_LAMBDA(const int k) {
            CGR_thermo(k) = sponge_damping_rate(
                z_mid(k), sponge_layer_base, sponge_layer_top, base_timescale, top_timescale);
        });

    if (velocity_profile_ != VerticalVelocityProfile::None) {
        return;
    }
    Kokkos::parallel_for("assign_coefficient",
        Kokkos::RangePolicy<>(k_start_vort, nz - h),
        KOKKOS_LAMBDA(const int k) {
            CGR_vort(k) = sponge_damping_rate(
                z_up(k), sponge_layer_base, sponge_layer_top, base_timescale, top_timescale);
        });
}

template <size_t Dim>
void
SpongeLayer::calculate_tendencies(
    Core::State& state, const std::string& var_name, Core::Field<Dim>& out_tendency, Real dt) {
    const bool horizontal = var_name == "xi" || var_name == "eta";
    const bool curl_drag = velocity_profile_ == VerticalVelocityProfile::ExplicitW ||
                           velocity_profile_ == VerticalVelocityProfile::SinSquared;
    if (momentum_ || (horizontal && !damp_horizontal_vort_ && !curl_drag) ||
        (!damp_top_zeta_ && var_name == "zeta")) {
        return;
    }
    if (damp_thermo_ == false &&
        std::find(thermodynamics_vars_.begin(), thermodynamics_vars_.end(), var_name) !=
            thermodynamics_vars_.end()) {
        return;
    }

    const auto& CGR_thermo = CGR_thermo_ref_.get(state, "CGR_thermo").get_device_data();
    const auto& CGR_vort = CGR_vort_ref_.get(state, "CGR_vort").get_device_data();
    const auto& var = state.get_field<3>(var_name).get_device_data();
    auto& tend = out_tendency.get_mutable_device_data();

    int nz = grid_.get_local_total_points_z();
    int ny = grid_.get_local_total_points_y();
    int nx = grid_.get_local_total_points_x();
    int h = grid_.get_halo_cells();

    auto& ref_profile = ref_profile_;
    if (var_name == "th") {
        ref_profile = thbar_ref_.get(state, "thbar").get_device_data();
    }
    else if (var_name == "qv") {
        ref_profile = qvbar_ref_.get(state, "qvbar").get_device_data();
    }

    const auto& k_start_thermo = k_start_thermo_;
    const auto& k_start_vort = k_start_vort_;
    int k_end = nz - h;
    if (var_name == "xi" || var_name == "eta") {
        k_end = nz - h - 1;
    }

    if constexpr (Dim == 3) {
        if (curl_drag && horizontal) {
            using namespace Core::Geometry;
            const auto w = state.get_field<3>("w").get_device_data();
            const auto& geometry = grid_.geometry();
            const auto u = geometry.device_view(HorizontalLocation::U);
            const auto v = geometry.device_view(HorizontalLocation::V);
            const VerticalCurl xi{w, v.inv_sqrt_g, geometry.dq2(), 0, 1};
            const VerticalCurl eta{w, u.inv_sqrt_g, geometry.dq1(), 1, 0};
            const bool first = var_name == "xi";
            const auto diagonal = first ? v.contravariant_to_physical.a11 :
                                          u.contravariant_to_physical.a22;
            const auto cross = first ? u.contravariant_to_physical.a12 :
                                       v.contravariant_to_physical.a21;
            const bool mixed = cross.layout != GeometryFieldLayout::Constant ||
                               cross.constant != real(0.);
            Kokkos::parallel_for("VerticalSpongeCurl",
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({k_start_vort, h, h}, {k_end, ny-h, nx-h}),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    Real value = diagonal(j, i) * (first ? xi(k, j, i) : eta(k, j, i));
                    if (mixed) {
                        value -= first ? weighted_cross<false>(eta, cross, k, j, i) :
                                         weighted_cross<true>(xi, cross, k, j, i);
                    }
                    tend(k, j, i) -= CGR_vort(k) * value;
                });
            return;
        }
        if (theta_mean_timescale_ > real(0.) && var_name == "th") {
            const auto mean = state.get_field<3>("sponge_theta_mean").get_mutable_device_data();
            const Real update = -std::expm1(-dt / theta_mean_timescale_);
            Kokkos::parallel_for("SpongeThetaAnomaly",
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({k_start_thermo, h, h}, {k_end, ny-h, nx-h}),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const Real anomaly = var(k, j, i) - mean(k, j, i);
                    tend(k, j, i) -= CGR_thermo(k) * anomaly;
                    mean(k, j, i) += update * anomaly;
                });
            return;
        }
        if (var_name == "eta" && preserve_zonal_mean_eta_) {
            const int first = k_start_vort;
            if (first >= k_end) {
                return;
            }
            // One sum per active (level, global latitude). Pack all rows into
            // one collective even when ranks partition both horizontal axes.
            const auto sums = eta_row_sums_;
            const int global_y = grid_.get_global_points_y();
            const int global_x = grid_.get_global_points_x();
            const int y0 = grid_.get_local_physical_start_y();
            const int rows = ny - 2 * h;
            const bool split_x = nx - 2 * h != global_x;
            if (split_x && rows != global_y) {
                Kokkos::deep_copy(sums, 0.0);
            }
            using Team = Kokkos::TeamPolicy<>;
            Kokkos::parallel_for("SpongeEtaZonalSum",
                Team((k_end - first) * rows, Kokkos::AUTO),
                KOKKOS_LAMBDA(const Team::member_type& team) {
                    const int level = team.league_rank() / rows;
                    const int row = team.league_rank() % rows;
                    double sum = 0.;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, h, nx - h),
                        [&](int i, double& acc) { acc += var(first + level, h + row, i); }, sum);
                    Kokkos::single(Kokkos::PerTeam(team),
                        [&]() { sums(level * global_y + y0 + row) = sum; });
                });
            if (split_x) {
#if defined(ENABLE_NCCL)
                halo_exchanger_.sum_device_doubles(sums.data(), sums.size());
#else
                Kokkos::fence();
                auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sums);
                if (MPI_Allreduce(MPI_IN_PLACE, host.data(), static_cast<int>(sums.size()),
                        MPI_DOUBLE, MPI_SUM, grid_.get_comm()) != MPI_SUCCESS) {
                    throw std::runtime_error("Sponge eta zonal reduction failed");
                }
                Kokkos::deep_copy(sums, host);
#endif
            }
            Kokkos::parallel_for("SpongeEtaAnomaly",
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({first, h, h}, {k_end, ny - h, nx - h}),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const Real mean = sums((k - first) * global_y + y0 + j - h) / global_x;
                    tend(k, j, i) -= CGR_vort(k) * (var(k, j, i) - mean);
                });
            return;
        }
        if (var_name == "xi" || var_name == "eta") {
            Kokkos::parallel_for("Sponge_Tendency_" + var_name,
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{k_start_vort, h, h}},
                    {{k_end, ny - h, nx - h}}),
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                    tend(k, j, i) += -CGR_vort(k) * (var(k, j, i));
                });
        }
        else if (var_name == "th" || var_name == "qv") {
            Kokkos::parallel_for("Sponge_Tendency_" + var_name,
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{k_start_thermo, h, h}},
                    {{k_end, ny - h, nx - h}}),
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                    tend(k, j, i) += -CGR_thermo(k) * (var(k, j, i) - ref_profile(k));
                });
        }
        else {
            Kokkos::parallel_for("Sponge_Tendency_" + var_name,
                Kokkos::MDRangePolicy<Kokkos::Rank<3>>({{k_start_thermo, h, h}},
                    {{k_end, ny - h, nx - h}}),
                KOKKOS_LAMBDA(const int k, const int j, const int i) {
                    tend(k, j, i) += -CGR_thermo(k) * var(k, j, i);
                });
        }
    }
    else if constexpr (Dim == 2) {
        int NK2 = nz - h - 1;
        const auto& CRAD = CRAD_;
        if (grid_.geometry().kind() != Core::Geometry::GeometryKind::Cartesian &&
            state.has_field("rll_background_zeta")) {
            const auto background = state.get_field<2>("rll_background_zeta").get_device_data();
            Kokkos::parallel_for("RLLSpongeRelativeToBackground",
                Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h,h}, {ny-h,nx-h}),
                KOKKOS_LAMBDA(int j, int i) {
                    tend(j,i) += -CRAD * (var(NK2,j,i)-background(j,i));
                });
            return;
        }
        Kokkos::parallel_for("Sponge_Tendency_" + var_name,
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({{h, h}}, {{ny - h, nx - h}}),
            KOKKOS_LAMBDA(const int j, const int i) { tend(j, i) += -CRAD * (var(NK2, j, i)); });
    }
}

template void SpongeLayer::calculate_tendencies(
    Core::State& state, const std::string& var_name, Core::Field<2ul>& out_tendency, Real dt);
template void SpongeLayer::calculate_tendencies(
    Core::State& state, const std::string& var_name, Core::Field<3ul>& out_tendency, Real dt);

} // namespace Dynamics
} // namespace VVM
