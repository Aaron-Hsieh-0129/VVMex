#include "dynamics/solvers/TopAngularMomentum.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace VVM::Dynamics {

TopAngularMomentum::TopAngularMomentum(
    const Core::Grid& grid, const Utils::ConfigurationManager& config)
    : grid_(grid),
      budget_("top angular momentum budget",
          {grid.get_local_total_points_y(), grid.get_local_total_points_x()},
          {Core::GridStaggering::StaggeredX, "m2 s-1", "axial angular momentum per unit mass"}),
      previous_flux_("previous top angular momentum flux tendency",
          {grid.get_local_total_points_y(), grid.get_local_total_points_x()}),
      omega_(config.get_value<Real>("constants.OMEGA", real(7.292e-5))) {
    const auto& topology = grid.horizontal_specification().topology;
    if (grid.geometry().kind() != Core::Geometry::GeometryKind::RegularLatLon ||
        topology.q1 != Core::HorizontalEdgeTopology::Periodic ||
        topology.q2 != Core::HorizontalEdgeTopology::Bounded ||
        grid.get_local_physical_points_z() < 2) {
        throw std::invalid_argument("Top angular momentum prediction requires bounded RLL "
                                    "with periodic longitude and at least two levels.");
    }
    if (config.get_value<bool>("dynamics.solver.preserve_wall_circulation", false) ||
        config.get_value<bool>("dynamics.forcings.areamn.enable", false)) {
        throw std::invalid_argument("Top angular momentum prediction conflicts with "
                                    "preserve_wall_circulation=true or AREAMN nudging.");
    }
    if (config.get_value<bool>("dynamics.forcings.sponge_layer.enable", false) &&
        config.get_value<bool>("dynamics.forcings.sponge_layer.damp_vort", true)) {
        const Real tau =
            config.get_value<Real>("dynamics.forcings.sponge_layer.inv_CRAD", real(60));
        if (!std::isfinite(tau) || tau <= real(0)) {
            throw std::invalid_argument("Top sponge timescale must be positive and finite.");
        }
        drag_ = real(1) / tau;
    }
    constexpr auto sponge_reference_key =
        "dynamics.forcings.sponge_layer.top_angular_momentum_reference_m2_s";
    if (config.has_key(sponge_reference_key)) {
        const Real reference = config.get_value<Real>(sponge_reference_key);
        if (!std::isfinite(reference)) {
            throw std::invalid_argument("Top sponge angular momentum reference must be finite.");
        }
        sponge_reference_ = reference;
        if (drag_ > real(0) && grid_.get_mpi_rank() == 0) {
            std::cout << "[WindSolver] Top circulation sponge reference_m2_s="
                      << reference << '\n';
        }
    }
}

void TopAngularMomentum::restart() {
    // Like the vorticity integrator, restart with a first-order flux step.
    have_history_ = false;
    pending_ = false;
}

void TopAngularMomentum::predict(Core::State& state, const Core::Field<1>& thickness,
    Core::ScalarView dt, bool coriolis, bool turbulence) {
    if (pending_) {
        throw std::logic_error("Top angular momentum was advanced twice before wind recovery.");
    }
    const int h = grid_.get_halo_cells();
    const int t = grid_.get_local_total_points_z() - h - 1;
    const int b = t - 1;
    const int ny = grid_.get_local_total_points_y(), nx = grid_.get_local_total_points_x();
    const auto arm = grid_.geometry().device_view(Core::Geometry::HorizontalLocation::U)
                         .contravariant_to_physical.a11;
    const auto u = state.get_field<3>("u_con").get_device_data();
    const auto w = state.get_field<3>("w").get_device_data();
    const auto rho = state.get_field<1>("rhobar").get_device_data();
    const auto face_rho = state.get_field<1>("rhobar_up").get_device_data();
    const auto dz = thickness.get_device_data();
    const auto km = turbulence ? state.get_field<3>("RKM").get_device_data()
                               : Core::Field<3>::ViewType();
    const auto strain = turbulence ? state.get_field<3>("R_eta").get_device_data()
                                   : Core::Field<3>::ViewType();
    const bool use_background = !sponge_reference_ && state.has_field("rll_background_u");
    const auto background = use_background ? state.get_field<2>("rll_background_u").get_device_data()
                                           : Core::Field<2>::ViewType();
    const Real sponge_reference = sponge_reference_.value_or(real(0));
    const Real rotation = coriolis ? omega_ : real(0);
    const Real drag = drag_;
    const auto target = budget_.get_mutable_device_data();
    const auto previous = previous_flux_.get_mutable_device_data();
    const bool ab2 = have_history_;
    const auto ratio = state.has_field("cfl_dt_ratio")
        ? state.get_field<0>("cfl_dt_ratio").get_device_data()
        : Kokkos::View<Real>{};
    const bool diagnostics = state.has_field("top_aam_adv");
    const auto output = [&](const char* name) {
        return diagnostics ? state.get_field<2>(name).get_mutable_device_data()
                           : Core::Field<2>::ViewType();
    };
    const auto adv_out = output("top_aam_adv");
    const auto sponge_out = output("top_aam_sponge");
    const auto turb_out = output("top_aam_turb");
    Kokkos::parallel_for("PredictTopAxialMomentum",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
        KOKKOS_LAMBDA(int j, int i) {
            const Real r = arm(j, i); // a cos(latitude)
            const Real m = r * r * u(t, j, i);
            // Only the integral of this budget is used. Horizontal transport and
            // periodic pressure gradients cancel. No mass crosses the lid.
            const Real mass_flux = face_rho(b) * real(0.5) * (w(b, j, i) + w(b, j, i + 1));
            const Real lower_weight = dz(t) / (dz(t) + dz(b));
            const Real face_m = m + lower_weight * (r * r * u(b, j, i) - m);
            const Real inv_mass = real(1) / (rho(t) * dz(t));
            const Real flux = mass_flux * (face_m + rotation * r * r) * inv_mass;
            const Real weight = ratio.data() ? real(0.5) * ratio() : real(0.5);
            const Real adv = ab2 ? (real(1) + weight) * flux - weight * previous(j, i) : flux;
            previous(j, i) = flux;

            // Physics is forward Euler. R_eta is physical vertical shear at U.
            // A constant reference gives the prescribed area-mean torque.
            const Real reference = use_background ? r * background(j, i) : sponge_reference;
            Real torque = -drag * (m - reference);
            const Real sponge = torque;
            if (turbulence) {
                const Real kface = real(0.25) * (km(t, j, i) + km(t, j, i + 1) +
                                                  km(b, j, i) + km(b, j, i + 1));
                torque -= r * face_rho(b) * kface * strain(b, j, i) * inv_mass;
            }
            if (diagnostics) {
                adv_out(j, i) = adv;
                sponge_out(j, i) = sponge;
                turb_out(j, i) = torque - sponge;
            }
            target(j, i) = m + dt() * (adv + torque);
        });
    have_history_ = true;
    pending_ = true;
}

void TopAngularMomentum::correct(Core::State& state, Core::Field<3>& covariant_u) {
    const int h = grid_.get_halo_cells();
    const int t = grid_.get_local_total_points_z() - h - 1;
    const int ny = grid_.get_local_total_points_y(), nx = grid_.get_local_total_points_x();
    const auto arm = grid_.geometry().device_view(Core::Geometry::HorizontalLocation::U)
                         .contravariant_to_physical.a11;
    const auto u = state.get_field<3>("u").get_device_data();
    const auto q1 = covariant_u.get_mutable_device_data();
    const auto residual = budget_.get_mutable_device_data();
    const bool predicted = pending_;
    Kokkos::parallel_for("TopAxialMomentumResidual",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({h, h}, {ny - h, nx - h}),
        KOKKOS_LAMBDA(int j, int i) {
            const Real desired = predicted ? residual(j, i) : arm(j, i) * u(t, j, i);
            residual(j, i) = desired - q1(t, j, i);
        });
    // The anelastic top-layer mass per unit area is horizontally uniform.
    // Reduce the difference once, on the NCCL stream when enabled.
    state.calculate_horizontal_area_weighted_mean(budget_, correction_);
    const auto delta = correction_;
    const bool diagnostics = state.has_field("top_aam_du");
    const auto du = diagnostics ? state.get_field<2>("top_aam_du").get_mutable_device_data()
                                : Core::Field<2>::ViewType();
    Kokkos::parallel_for("ApplyTopAxialMomentumHarmonic",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h - 1, h, h}, {t + 1, ny - h, nx - h}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            // Constant covariant increment, physical delta_u = delta / (a cos phi).
            q1(k, j, i) += delta();
            if (diagnostics && k == t) {
                du(j, i) = delta() / arm(j, i);
            }
        });
    pending_ = false;
}

} // namespace VVM::Dynamics
