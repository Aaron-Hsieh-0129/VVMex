#include "AdvectionTerm.hpp"

#include "core/boundary/BoundaryConditionManager.hpp"
#include "core/boundary/HorizontalBoundaryStencils.hpp"
#include "core/haloexchange/HaloExchanger.hpp"
#include "dynamics/spatial_schemes/GeneralizedTakacs.hpp"

namespace VVM {
namespace Dynamics {

AdvectionTerm::AdvectionTerm(std::unique_ptr<SpatialScheme> scheme,
    std::string var_name,
    VVM::Core::HaloExchanger& halo_exchanger,
    const Core::BoundaryConditionManager& bc_manager,
    std::shared_ptr<MeanWindState> mean_wind_state,
    bool force_anelastic_scalar_normalization)
    : scheme_(std::move(scheme)), variable_name_(std::move(var_name)),
      force_anelastic_scalar_normalization_(force_anelastic_scalar_normalization),
      halo_exchanger_(halo_exchanger), bc_manager_(bc_manager),
      mean_wind_state_(std::move(mean_wind_state)) {

    thermodynamics_vars_ = {"th", "qv", "qc", "qr", "qi", "nc", "nr", "ni"};

    dynamics_vars_ = {"xi", "eta", "zeta"};

    if (variable_name_ == "xi") {
        mean_wind_variant_ = MeanWindState::Variant::Xi;
    }
    else if (variable_name_ == "eta") {
        mean_wind_variant_ = MeanWindState::Variant::Eta;
    }
    else if (variable_name_ == "zeta") {
        mean_wind_variant_ = MeanWindState::Variant::Zeta;
    }
    else {
        mean_wind_variant_ = MeanWindState::Variant::Scalar;
    }
}

AdvectionTerm::~AdvectionTerm() = default;

void
AdvectionTerm::compute_tendency(Core::State& state,
    const Core::Grid& grid,
    const Core::Parameters& params,
    Core::Field<3>& out_tendency) const {

    compute_tendency_impl(state, grid, params, out_tendency, VVM::real(0.0));
}

void
AdvectionTerm::compute_stage_tendency(Core::State& state,
    const Core::Grid& grid,
    const Core::Parameters& params,
    Core::Field<3>& out_tendency,
    VVM::Real stage_dt) const {

    compute_tendency_impl(state, grid, params, out_tendency, stage_dt);
}

void
AdvectionTerm::compute_tendency_impl(Core::State& state,
    const Core::Grid& grid,
    const Core::Parameters& params,
    Core::Field<3>& out_tendency,
    VVM::Real stage_dt) const {
    const auto& advected_field = advected_ref_.get(state, variable_name_);

    auto& u_mean_field = u_mean_ref_.get(state, "u_mean");
    auto& v_mean_field = v_mean_ref_.get(state, "v_mean");
    auto& w_mean_field = w_mean_ref_.get(state, "w_mean");

    const auto geometry_kind = grid.geometry().kind();

    if (scheme_->vorticity_advection_uses_state() &&
        (variable_name_ == "xi" || variable_name_ == "eta" || variable_name_ == "zeta")) {
        // Generalized vorticity advection constructs its fluxes directly from
        // canonical State and does not use the legacy mean-wind scratch.
        scheme_->calculate_advection_tendency(state,
            advected_field,
            u_mean_field,
            v_mean_field,
            w_mean_field,
            grid,
            params,
            out_tendency,
            variable_name_,
            stage_dt);

        return;
    }

    // Horizontal advection mass fluxes always consume canonical coordinate
    // components:
    //
    //     F^1 = rho * u^1
    //     F^2 = rho * u^2
    //
    // Cartesian remains numerically unchanged because u_con/v_con are the
    // Cartesian physical components.
    auto& u_field = u_con_ref_.get(state, "u_con");
    auto& v_field = v_con_ref_.get(state, "v_con");
    auto& w_field = w_ref_.get(state, "w");

    const auto& u = u_field.get_device_data();
    const auto& v = v_field.get_device_data();
    const auto& w = w_field.get_device_data();

    const auto& rhobar_field = rhobar_ref_.get(state, "rhobar");
    const auto& rhobar = rhobar_field.get_device_data();
    const auto& rhobar_up_field = rhobar_up_ref_.get(state, "rhobar_up");
    const auto& rhobar_up = rhobar_up_field.get_device_data();

    const int nz = grid.get_local_total_points_z();
    const int ny = grid.get_local_total_points_y();
    const int nx = grid.get_local_total_points_x();
    const int h = grid.get_halo_cells();

    auto& u_mean_data = u_mean_field.get_mutable_device_data();
    auto& v_mean_data = v_mean_field.get_mutable_device_data();
    auto& w_mean_data = w_mean_field.get_mutable_device_data();

    using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
    using MemberType = TeamPolicy::member_type;

    const int num_j = ny - 2 * h;
    const int num_i = nx - 2 * h;
    const int league_size = num_j * num_i;

    using GeometryKind = Core::Geometry::GeometryKind;
    using Variant = MeanWindState::Variant;
    auto variant = mean_wind_variant_;
    // Like Cartesian Takacs, RLL Takacs uses the diagnosed winds. Its terrain
    // mask is applied to the inputs of the boundary-vorticity diagnosis.
    const bool rll_takacs = geometry_kind == GeometryKind::RegularLatLon &&
                            dynamic_cast<const GeneralizedTakacs*>(scheme_.get()) != nullptr;
    if (variant == Variant::Scalar && geometry_kind != GeometryKind::Cartesian && !rll_takacs) {
        variant = Variant::MaskedScalar;
    }
    const bool mean_winds_ready =
        mean_wind_state_ && mean_wind_state_->holds(variant, state.get_step());

    if (mean_winds_ready) {
        // Reuse current scratch variant.
    }
    else if (variable_name_ == "xi") {
        const auto& fact1_xi_eta = params.fact1_xi_eta.get_device_data();

        const auto& fact2_xi_eta = params.fact2_xi_eta.get_device_data();

        Kokkos::parallel_for("calculate_mean_wind_xi_team",
            TeamPolicy(league_size, Kokkos::AUTO),
            KOKKOS_LAMBDA(const MemberType& team) {
                const int league_rank = team.league_rank();

                const int j = h + league_rank / num_i;

                const int i = h + league_rank % num_i;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, h - 1, nz - h - 1),
                    [&](const int k) {
                    if (k >= h) {
                        u_mean_data(k, j, i) =
                            real(0.25) *
                            (fact1_xi_eta(k) * rhobar(k + 1) *
                                    (u(k + 1, j, i) + u(k + 1, j + 1, i)) +
                                fact2_xi_eta(k) * rhobar(k) * (u(k, j, i) + u(k, j + 1, i)));

                        v_mean_data(k, j, i) =
                            real(0.25) *
                            (fact1_xi_eta(k) * rhobar(k + 1) *
                                    (v(k + 1, j, i) + v(k + 1, j + 1, i)) +
                                fact2_xi_eta(k) * rhobar(k) * (v(k, j, i) + v(k, j + 1, i)));
                    }

                    // Preserve original Cartesian arithmetic.
                    w_mean_data(k, j, i) =
                        real(0.25) * (rhobar_up(k + 1) * (w(k + 1, j, i) + w(k + 1, j + 1, i)) +
                                         rhobar_up(k) * (w(k, j, i) + w(k, j + 1, i)));
                });
            });
    }
    else if (variable_name_ == "eta") {
        const auto& fact1_xi_eta = params.fact1_xi_eta.get_device_data();

        const auto& fact2_xi_eta = params.fact2_xi_eta.get_device_data();

        Kokkos::parallel_for("calculate_mean_wind_eta_team",
            TeamPolicy(league_size, Kokkos::AUTO),
            KOKKOS_LAMBDA(const MemberType& team) {
                const int league_rank = team.league_rank();
                const int j = h + league_rank / num_i;
                const int i = h + league_rank % num_i;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, h - 1, nz - h - 1),
                    [&](const int k) {
                    if (k >= h) {
                        u_mean_data(k, j, i) =
                            real(0.25) *
                            (fact1_xi_eta(k) * rhobar(k + 1) *
                                    (u(k + 1, j, i) + u(k + 1, j, i + 1)) +
                                fact2_xi_eta(k) * rhobar(k) * (u(k, j, i) + u(k, j, i + 1)));

                        v_mean_data(k, j, i) =
                            real(0.25) *
                            (fact1_xi_eta(k) * rhobar(k + 1) *
                                    (v(k + 1, j, i) + v(k + 1, j, i + 1)) +
                                fact2_xi_eta(k) * rhobar(k) * (v(k, j, i) + v(k, j, i + 1)));
                    }

                    // Preserve original Cartesian arithmetic.
                    w_mean_data(k, j, i) =
                        real(0.25) * (rhobar_up(k + 1) * (w(k + 1, j, i) + w(k + 1, j, i + 1)) +
                                         rhobar_up(k) * (w(k, j, i) + w(k, j, i + 1)));
                });
            });
    }
    else if (variable_name_ == "zeta") {
        Kokkos::parallel_for("calculate_mean_wind_zeta_team",
            TeamPolicy(league_size, Kokkos::AUTO),
            KOKKOS_LAMBDA(const MemberType& team) {
                const int league_rank = team.league_rank();
                const int j = h + league_rank / num_i;
                const int i = h + league_rank % num_i;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nz - h - 3, nz),
                    [&](const int k) {
                    if (k >= nz - h - 1) {
                        u_mean_data(k, j, i) =
                            real(0.25) * rhobar(k) *
                            (u(k, j, i) + u(k, j, i + 1) + u(k, j + 1, i) + u(k, j + 1, i + 1));

                        v_mean_data(k, j, i) =
                            real(0.25) * rhobar(k) *
                            (v(k, j, i) + v(k, j, i + 1) + v(k, j + 1, i) + v(k, j + 1, i + 1));
                    }

                    if (k >= nz - h - 3 && k < nz - h) {

                        w_mean_data(k, j, i) =
                            real(0.25) * rhobar_up(k) *
                            (w(k, j, i) + w(k, j, i + 1) + w(k, j + 1, i) + w(k, j + 1, i + 1));
                    }
                });
            });
    }
    else if (variant == Variant::MaskedScalar) {
        const auto mu = state.get_field<3>("ITYPEU").get_device_data();
        const auto mv = state.get_field<3>("ITYPEV").get_device_data();
        const auto mw = state.get_field<3>("ITYPEW").get_device_data();

        // Terrain masks act directly on canonical mass flux:
        //
        //     u_mean = ITYPEU * rho    * u^1
        //     v_mean = ITYPEV * rho    * u^2
        //     w_mean = ITYPEW * rho_up * w
        //
        // No physical U/V intermediate remains.
        const auto policy = Kokkos::Experimental::require(
            Kokkos::MDRangePolicy<Kokkos::Rank<3>>({h - 1, h, h}, {nz - h, ny - h, nx - h}),
            Kokkos::Experimental::WorkItemProperty::HintLightWeight);

        Kokkos::parallel_for("CanonicalScalarMaskedMassFlux",
            policy,
            KOKKOS_LAMBDA(int k, int j, int i) {
                u_mean_data(k, j, i) =
                    mu(k, j, i) == real(1.0) ? rhobar(k) * u(k, j, i) : real(0.0);

                v_mean_data(k, j, i) =
                    mv(k, j, i) == real(1.0) ? rhobar(k) * v(k, j, i) : real(0.0);

                w_mean_data(k, j, i) =
                    mw(k, j, i) == real(1.0) ? rhobar_up(k) * w(k, j, i) : real(0.0);
            });
    }
    else {
        // Use the diagnosed mass flux at each native face.
        Kokkos::parallel_for("calculate_mean_wind_scalar_team",
            TeamPolicy(league_size, Kokkos::AUTO),
            KOKKOS_LAMBDA(const MemberType& team) {
                const int league_rank = team.league_rank();
                const int j = h + league_rank / num_i;
                const int i = h + league_rank % num_i;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, h, nz - h), [&](const int k) {
                    u_mean_data(k, j, i) = rhobar(k) * u(k, j, i);
                    v_mean_data(k, j, i) = rhobar(k) * v(k, j, i);
                    w_mean_data(k, j, i) = rhobar_up(k) * w(k, j, i);
                });
            });
    }

    if (!mean_winds_ready) {
        halo_exchanger_.exchange_halos(u_mean_field);
        halo_exchanger_.exchange_halos(v_mean_field);
        halo_exchanger_.exchange_halos(w_mean_field);

        const bool mapped_bounded_q2 =
            geometry_kind != Core::Geometry::GeometryKind::Cartesian &&
            grid.horizontal_specification().topology.q2 == Core::HorizontalEdgeTopology::Bounded;

        if (mapped_bounded_q2) {
            // The old RLL scalar path applied the physical wall condition
            // before converting rho*U -> rho*u^1.
            //
            // We now store canonical mass flux directly, but reproduce the
            // same physical wall condition through its equivalent canonical
            // halo relation.
            Core::Boundary::HorizontalBoundaryStencils boundary(grid);

            boundary.fill_contravariant_scalar_mass_flux_halos(u_mean_field, v_mean_field);

            // w remains a physical vertical mass flux.
            bc_manager_.apply_horizontal_bcs(w_mean_field);
        }
        else {
            bc_manager_.apply_horizontal_bcs(u_mean_field);
            bc_manager_.apply_horizontal_bcs(v_mean_field);
            bc_manager_.apply_horizontal_bcs(w_mean_field);
        }

        if (mean_wind_state_) {
            mean_wind_state_->set(variant, state.get_step());
        }
    }

    scheme_->calculate_advection_tendency(state,
        advected_field,
        u_mean_field,
        v_mean_field,
        w_mean_field,
        grid,
        params,
        out_tendency,
        variable_name_,
        stage_dt);

    auto& tendency = out_tendency.get_mutable_device_data();

    if (normalize_by_rhobar_ < 0) {
        normalize_by_rhobar_ =
            (force_anelastic_scalar_normalization_ || state.is_tracer(variable_name_) ||
                std::find(thermodynamics_vars_.begin(),
                    thermodynamics_vars_.end(),
                    variable_name_) != thermodynamics_vars_.end())
                ? 1
                : 0;
    }

    if (normalize_by_rhobar_ == 1) {
        const int full_league_size = ny * nx;

        Kokkos::parallel_for("Divide_rho_for_thermovariables_team",
            TeamPolicy(full_league_size, Kokkos::AUTO),
            KOKKOS_LAMBDA(const MemberType& team) {
                const int league_rank = team.league_rank();
                const int j = league_rank / nx;
                const int i = league_rank % nx;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 0, nz), [&](const int k) {
                    tendency(k, j, i) /= rhobar(k);
                });
            });
    }
}

} // namespace Dynamics
} // namespace VVM
