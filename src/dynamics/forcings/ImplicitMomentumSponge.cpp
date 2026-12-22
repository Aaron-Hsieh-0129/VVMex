#include "ImplicitMomentumSponge.hpp"
#include "dynamics/DynamicalCore.hpp"
#include "dynamics/operators/GeneralizedTerrain.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace VVM::Dynamics {
namespace {
auto
volume(const Core::Grid& grid) {
    return std::array<int, 3>{grid.get_local_total_points_z(),
        grid.get_local_total_points_y(),
        grid.get_local_total_points_x()};
}
auto
plane(const Core::Grid& grid) {
    return std::array<int, 2>{grid.get_local_total_points_y(), grid.get_local_total_points_x()};
}
} // namespace

ImplicitMomentumSponge::ImplicitMomentumSponge(const Utils::ConfigurationManager& config,
    const Core::Grid& grid,
    const Core::Parameters& params,
    Core::HaloExchanger& halo,
    Core::State& state)
    : grid_(grid), params_(params), halo_(halo), state_(state), boundary_(grid),
      du_("sponge_du", volume(grid)), dv_("sponge_dv", volume(grid)),
      dw_("sponge_dw", volume(grid)), alpha_("sponge_alpha", volume(grid)),
      previous_w_("sponge_w_old", volume(grid)), previous_psi_("sponge_psi_old", plane(grid)),
      previous_chi_("sponge_chi_old", plane(grid)) {
    const std::string key = "dynamics.forcings.sponge_layer.";
    dt_ = config.get_value<Real>("simulation.dt_s");
    radius_ = config.get_value<Real>("grid.horizontal.geometry.earth_radius_m");
    nub_ = config.get_value<Real>(key + "nub", real(0.6));
    horizontal_cfl_ = config.get_value<Real>(key + "damping_u_cu", real(0.25));
    vertical_cfl_ = config.get_value<Real>(key + "damping_w_cu", real(0.3));
    horizontal_limit_ = config.get_value<bool>(key + "horizontal_cfl_limit",
        config.get_value<bool>(key + "gsam_horizontal_limit", false));
    vertical_limit_ = config.get_value<bool>(key + "vertical_cfl_limit",
        config.get_value<bool>(key + "gsam_vertical_limit", false));
    surface_ = config.get_value<bool>("physics.surface_process.enable", false);
    if (grid.geometry().kind() != Core::Geometry::GeometryKind::RegularLatLon ||
        !config.get_value<bool>("dynamics.solver.predict_top_angular_momentum", false) ||
        !config.get_value<bool>("physics.turbulence.enable_turbulence", false) ||
        config.get_value<bool>(key + "damp_vort", true) ||
        config.get_value<bool>(key + "damp_horizontal_vort", false) ||
        config.get_value<bool>(key + "damp_thermo", true) ||
        config.get_value<bool>(key + "preserve_zonal_mean_eta", false) ||
        config.has_key(key + "theta_mean_timescale_s") ||
        config.has_key(key + "sponge_layer_base")) {
        throw std::invalid_argument(
            "implicit_momentum requires RLL, predicted top momentum, turbulence, "
            "no direct vorticity/thermal relaxation and nub instead of sponge_layer_base.");
    }
    if (!(nub_ >= 0 && nub_ < 1 && horizontal_cfl_ > 0 && vertical_cfl_ > 0 && dt_ > 0 &&
            radius_ > 0 && std::isfinite(horizontal_cfl_ + vertical_cfl_ + dt_ + radius_))) {
        throw std::invalid_argument("Invalid implicit momentum damping parameters");
    }
    for (auto name : {"CGR_vort", "CGR_thermo"}) {
        if (!state.has_field(name)) {
            state.add_field<1>(name, {grid.get_local_total_points_z()});
        }
    }
}

void
ImplicitMomentumSponge::initialize() {
    const int h = grid_.get_halo_cells();
    const int top = grid_.get_local_total_points_z() - h - 1;
    const auto zi = params_.z_up.get_host_data();
    const Real base = zi(h - 1) + nub_ * (zi(top - 1) - zi(h - 1));
    const Real depth = zi(top - 1) - base;
    if (!(depth > 0)) {
        throw std::invalid_argument("Invalid implicit layer depth");
    }
    const auto gamma = state_.get_field<1>("CGR_vort").get_mutable_device_data();
    const auto z = params_.z_up.get_device_data();
    const auto dt = dt_;
    Kokkos::deep_copy(gamma, real(0));
    Kokkos::deep_copy(state_.get_field<1>("CGR_thermo").get_mutable_device_data(), real(0));
    Kokkos::parallel_for("SpongeImplicitRate", Kokkos::RangePolicy<>(h, top), KOKKOS_LAMBDA(int k) {
        const Real r = Kokkos::max(real(0), (z(k) - base) / depth);
        const Real q = 100 * r * r;
        gamma(k) = q / ((1 + q) * dt);
    });
    if (grid_.get_mpi_rank() == 0) {
        std::cout << "Implicit momentum: base_m=" << base << " nominal_dt=" << dt_
                  << " horizontal_limit=" << horizontal_limit_ << " Cu=" << horizontal_cfl_
                  << " vertical_limit=" << vertical_limit_ << " Cw=" << vertical_cfl_ << std::endl;
    }
}

// Solve for increments, so a constant wind below threshold gives exactly zero forcing.
// The columns share alpha storage and execute in order on the same stream.
template <int Component>
void
ImplicitMomentumSponge::solve_column(Core::Field<3>& increment, Real dt) {
    constexpr bool vertical = Component == 2;
    constexpr int di = Component == 0, dj = Component == 1;
    const int h = grid_.get_halo_cells();
    const int nx = grid_.get_local_total_points_x(), ny = grid_.get_local_total_points_y();
    const int lid = grid_.get_local_total_points_z() - h - 1;
    const int last = lid - int(vertical);
    const auto x = state_.get_field<3>(vertical ? "w" : (di ? "u" : "v")).get_device_data();
    const auto topo = state_.get_field<2>("topo").get_device_data();
    const auto km = state_.get_field<3>("RKM").get_device_data();
    const auto rho = state_.get_field<1>("rhobar").get_device_data();
    const auto ru = state_.get_field<1>("rhobar_up").get_device_data();
    const auto pres = state_.get_field<1>("pbar").get_device_data();
    const auto gamma = state_.get_field<1>("CGR_vort").get_device_data();
    const auto dz = params_.dz_mid.get_device_data(), dzf = params_.dz_up.get_device_data();
    const auto arm = grid_.geometry()
                         .device_view(Core::Geometry::HorizontalLocation::U)
                         .contravariant_to_physical.a11;
    const auto dq = grid_.geometry().dq1();
    const bool surface = surface_ && !vertical;
    const auto flux = surface
                          ? state_.get_field<2>(di ? "sfc_flux_u" : "sfc_flux_v").get_device_data()
                          : Core::Field<2>::ViewType();
    const auto a = alpha_.get_mutable_device_data();
    const auto dx = increment.get_mutable_device_data();
    const bool limit = vertical ? vertical_limit_ : horizontal_limit_;
    const Real cu = horizontal_cfl_, cw = vertical_cfl_, radius = radius_, rate = dt / dt_;
    const bool north = grid_.get_local_physical_end_y() == grid_.get_global_points_y() - 1;
    const bool diagnostics = di && state_.has_field("top_aam_sponge");
    const auto drag = diagnostics ? state_.get_field<2>("top_aam_sponge").get_mutable_device_data()
                                  : Core::Field<2>::ViewType();
    const auto turb = diagnostics ? state_.get_field<2>("top_aam_turb").get_mutable_device_data()
                                  : Core::Field<2>::ViewType();
    Kokkos::parallel_for("SpongeImplicitMomentum",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
        KOKKOS_LAMBDA(int j, int i) {
            const int bottom =
                Kokkos::max(h, 1 + int(Kokkos::max(topo(j, i), topo(j + dj, i + di))));
            const Real mu = arm(j, i) / radius;
            const Real polar = rate * Kokkos::pow(Kokkos::max(real(0), 1 - mu * mu), 200);
            const Real umax = cu * dq * arm(j, i) / dt;
            Real prev = 0, beta = 0, conductance = 0;
            Real relax = 0, target = 0;
            for (int k = h; k <= last; ++k) {
                if (k < bottom || (dj && north && j == ny - h - 1)) {
                    dx(k, j, i) = 0;
                    continue;
                }
                const Real val = x(k, j, i);
                Real lower, upper;
                Real rhs = 0;
                if (vertical) {
                    const Real scale = dt / (ru(k) * dzf(k));
                    lower = k > bottom || bottom == h ? scale * rho(k) * km(k, j, i) / dz(k) : 0;
                    upper = scale * rho(k + 1) * km(k + 1, j, i) / dz(k + 1);
                    relax = dt * gamma(k);
                    const Real vmax = cw * dzf(k) / dt;
                    if (limit && relax == 0 && Kokkos::abs(val) > vmax) {
                        relax = rate;
                        target = Kokkos::copysign(vmax, val);
                    }
                    else {
                        target = 0;
                    }
                }
                else {
                    const Real scale = dt / (rho(k) * dz(k));
                    lower = scale * conductance;
                    conductance = k < lid ? real(0.25) * ru(k) / dzf(k) *
                                                (km(k, j, i) + km(k, j + dj, i + di) +
                                                    km(k + 1, j, i) + km(k + 1, j + dj, i + di))
                                          : 0;
                    upper = scale * conductance;
                    if (surface && k == bottom) {
                        rhs = scale * flux(j, i);
                    }
                    relax = limit && Kokkos::abs(val) > umax ? (pres(k) < 7000 ? rate : polar) : 0;
                    target = Kokkos::copysign(umax, val);
                }
                rhs += relax * (target - val);
                if (lower > 0) {
                    rhs += lower * ((k == bottom ? real(0) : x(k - 1, j, i)) - val);
                }
                if (upper > 0) {
                    rhs += upper * ((k == last ? real(0) : x(k + 1, j, i)) - val);
                }
                const Real inv = 1 / (1 + relax + lower * (1 - prev) + upper);
                prev = upper * inv;
                beta = (rhs + lower * beta) * inv;
                a(k, j, i) = prev;
                dx(k, j, i) = beta;
            }
            Real above = 0;
            for (int k = last; k >= bottom; --k) {
                if (dj && north && j == ny - h - 1) {
                    break;
                }
                above = dx(k, j, i) + a(k, j, i) * above;
                dx(k, j, i) = above;
            }
            if (vertical) {
                dx(lid, j, i) = 0;
            }
            if (diagnostics) {
                const Real torque =
                    arm(j, i) * relax * (target - x(lid, j, i) - dx(lid, j, i)) / dt;
                drag(j, i) = torque;
                turb(j, i) = arm(j, i) * dx(lid, j, i) / dt - torque;
            }
        });
}

void
ImplicitMomentumSponge::apply(
    DynamicalCore& core, const Core::BoundaryConditionManager& bc, Real dt) {
    solve_column<0>(du_, dt);
    solve_column<1>(dv_, dt);
    solve_column<2>(dw_, dt);
    halo_.exchange_multiple_halos(std::vector<Core::Field<3>*>{&du_, &dv_, &dw_});
    boundary_.fill_free_slip_physical_wind_halos(du_, dv_);
    boundary_.fill_physical_q2_neumann_halos(dw_);

    auto& xf = state_.get_field<3>("xi_con");
    auto& ef = state_.get_field<3>("eta_con");
    auto& zf = state_.get_field<3>("zeta");
    const auto xi = xf.get_mutable_device_data(), eta = ef.get_mutable_device_data();
    const auto zeta = zf.get_mutable_device_data();
    const auto du = du_.get_device_data(), dv = dv_.get_device_data(), dw = dw_.get_device_data();
    const auto u = state_.get_field<3>("u").get_mutable_device_data();
    const auto v = state_.get_field<3>("v").get_mutable_device_data();
    const auto mask_u = state_.get_field<3>("ITYPEU").get_device_data();
    const auto mask_v = state_.get_field<3>("ITYPEV").get_device_data();
    const auto dzf = params_.dz_up.get_device_data();
    const auto op = Operators::make_generalized_terrain_device_view(grid_.geometry());
    const auto inv_j =
        grid_.geometry().device_view(Core::Geometry::HorizontalLocation::Z).inv_sqrt_g;
    const int h = grid_.get_halo_cells(), top = grid_.get_local_total_points_z() - h - 1;
    const int ny = grid_.get_local_total_points_y(), nx = grid_.get_local_total_points_x();

    // Only import the increment. The second recovery preserves the modified top
    // momentum and does not advance the AB2 angular momentum forecast again.
    Kokkos::parallel_for("ImplicitMomentumSpongeCurl",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h, h, h}, {top + 1, ny - h, nx - h}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            u(k, j, i) += du(k, j, i);
            v(k, j, i) += dv(k, j, i);
            if (k == top) {
                zeta(k, j, i) +=
                    inv_j(j, i) *
                    ((op.covariant_q2(du, dv, k, j, i + 1) - op.covariant_q2(du, dv, k, j, i)) *
                            op.rdq1 -
                        (op.covariant_q1(du, dv, k, j + 1, i) - op.covariant_q1(du, dv, k, j, i)) *
                            op.rdq2);
            }
            else {
                if (mask_v(k, j, i) == 1) {
                    xi(k, j, i) += op.xi(du, dv, dw, 1 / dzf(k), k, j, i);
                }
                if (mask_u(k, j, i) == 1) {
                    eta(k, j, i) += op.eta(du, dv, dw, 1 / dzf(k), k, j, i);
                }
            }
        });
    halo_.exchange_multiple_halos(std::vector<Core::Field<3>*>{&xf, &ef, &zf});
    bc.apply_horizontal_vorticity_bcs(xf, ef, state_.get_field<3>("w"));
    bc.apply_vorticity_bc(xf);
    bc.apply_vorticity_bc(ef);
    bc.apply_zeta_bcs(zf, state_.get_field<3>("u"));
    bc.apply_zero_gradient(zf);
    core.sync_physical_horizontal_vorticity_from_contravariant();

    const auto exec = Kokkos::DefaultExecutionSpace();
    const auto lag_w = state_.get_field<3>("W3DNM1").get_mutable_device_data();
    const auto lag_psi = state_.get_field<2>("psinm1").get_mutable_device_data();
    const auto lag_chi = state_.get_field<2>("chinm1").get_mutable_device_data();
    Kokkos::deep_copy(exec, previous_w_.get_mutable_device_data(), lag_w);
    Kokkos::deep_copy(exec, previous_psi_.get_mutable_device_data(), lag_psi);
    Kokkos::deep_copy(exec, previous_chi_.get_mutable_device_data(), lag_chi);
    Kokkos::deep_copy(exec, lag_w, state_.get_field<3>("w").get_device_data());
    Kokkos::deep_copy(exec, lag_psi, state_.get_field<2>("psi").get_device_data());
    Kokkos::deep_copy(exec, lag_chi, state_.get_field<2>("chi").get_device_data());
    core.compute_wind_fields();
    Kokkos::deep_copy(exec, lag_w, previous_w_.get_device_data());
    Kokkos::deep_copy(exec, lag_psi, previous_psi_.get_device_data());
    Kokkos::deep_copy(exec, lag_chi, previous_chi_.get_device_data());
}
} // namespace VVM::Dynamics
