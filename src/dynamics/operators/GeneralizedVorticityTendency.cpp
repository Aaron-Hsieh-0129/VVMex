#include "dynamics/operators/GeneralizedVorticityTendency.hpp"

#include "core/geometry/StaggeredVectorTransform.hpp"

#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace VVM::Dynamics::Operators {
namespace {

using Volume = Core::Field<3>::ViewType;
using Profile = Core::Field<1>::ViewType;
using Plane = Core::Field<2>::ViewType;
using Term = GeneralizedVorticityTendency::Term;
using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<3>>;

struct ProductProfile {
    Profile first, second;
    int offset = 0;

    KOKKOS_INLINE_FUNCTION Real
    operator()(int k) const {
        return first(k) * second(k + offset);
    }
};

struct InverseSpacing {
    Profile flex;
    Kokkos::View<Real> inverse_dz;

    KOKKOS_INLINE_FUNCTION Real
    operator()(int k) const {
        return flex(k) * inverse_dz();
    }
};

// Bind State names and the VVM eta sign at the orchestration boundary.
// Numerical kernels receive actual omega^1/omega^2 components over density.
struct CanonicalHorizontalTransportFields {
    Volume u1, u2, w, omega1, negative_omega2;
    Profile rho_up;
    ProductProfile fn1, fn2;
    InverseSpacing inverse_spacing;

    KOKKOS_INLINE_FUNCTION Real
    omega1_over_rho(int k, int j, int i) const noexcept {
        return omega1(k, j, i) / rho_up(k);
    }

    KOKKOS_INLINE_FUNCTION Real
    omega2_over_rho(int k, int j, int i) const noexcept {
        return -negative_omega2(k, j, i) / rho_up(k);
    }
};

CanonicalHorizontalTransportFields
bind_horizontal_transport_fields(const Core::State& state, const Core::Parameters& params) {
    CanonicalHorizontalTransportFields fields{};

    fields.u1 = state.get_field<3>("u_con").get_device_data();
    fields.u2 = state.get_field<3>("v_con").get_device_data();
    fields.w = state.get_field<3>("w").get_device_data();

    fields.omega1 = state.get_field<3>("xi_con").get_device_data();
    fields.negative_omega2 = state.get_field<3>("eta_con").get_device_data();
    fields.rho_up = state.get_field<1>("rhobar_up").get_device_data();

    const auto rho = state.get_field<1>("rhobar").get_device_data();

    fields.fn1 = {params.fact1_xi_eta.get_device_data(), rho, 1};
    fields.fn2 = {params.fact2_xi_eta.get_device_data(), rho, 0};

    fields.inverse_spacing = {params.flex_height_coef_up.get_device_data(), params.rdz};

    return fields;
}

struct CanonicalVorticityFields {
    Volume omega1, negative_omega2, omega3;
    Plane f_at_z;
    Profile rho, rho_up;

    KOKKOS_INLINE_FUNCTION Real
    omega1_over_rho(int k, int j, int i) const noexcept {
        return omega1(k, j, i) / rho_up(k);
    }

    KOKKOS_INLINE_FUNCTION Real
    omega2_over_rho(int k, int j, int i) const noexcept {
        return -negative_omega2(k, j, i) / rho_up(k);
    }

    KOKKOS_INLINE_FUNCTION Real
    omega3_over_rho(int k, int j, int i) const noexcept {
        return omega3(k, j, i) / rho(k);
    }

    KOKKOS_INLINE_FUNCTION Real
    f3_at_z(int j, int i) const noexcept {
        return f_at_z(j, i);
    }
};

CanonicalVorticityFields
bind_vorticity_fields(const Core::State& state) {
    CanonicalVorticityFields fields{};

    fields.omega1 = state.get_field<3>("xi_con").get_device_data();
    fields.negative_omega2 = state.get_field<3>("eta_con").get_device_data();
    fields.omega3 = state.get_field<3>("zeta").get_device_data();

    fields.f_at_z = state.get_field<2>("f_2d").get_device_data();
    fields.rho = state.get_field<1>("rhobar").get_device_data();
    fields.rho_up = state.get_field<1>("rhobar_up").get_device_data();

    return fields;
}

struct CanonicalHorizontalDeformationFields : CanonicalVorticityFields {
    Volume u1, u2;
    ProductProfile fn1, fn2;
    InverseSpacing inverse_spacing;
};

CanonicalHorizontalDeformationFields
bind_horizontal_deformation_fields(const Core::State& state, const Core::Parameters& params) {
    CanonicalHorizontalDeformationFields fields{};
    static_cast<CanonicalVorticityFields&>(fields) = bind_vorticity_fields(state);

    fields.u1 = state.get_field<3>("u_con").get_device_data();
    fields.u2 = state.get_field<3>("v_con").get_device_data();

    fields.fn1 = {params.fact1_xi_eta.get_device_data(), fields.rho, 1};
    fields.fn2 = {params.fact2_xi_eta.get_device_data(), fields.rho, 0};

    fields.inverse_spacing = {params.flex_height_coef_up.get_device_data(), params.rdz};

    return fields;
}

// In the component transport equation, twice the velocity gradient can
// be replaced in the vorticity contraction by
// 2 d_b u^a + g^ac (d_c u_b - d_b u_c). The antisymmetric term contracts
// to zero with the curl. Its diagonal terms matter on a skew grid.
struct TakacsTwistingFunctor {
    CanonicalHorizontalDeformationFields f;
    Volume w, output;
    using Field = Core::Geometry::GeometryField2D;
    Field g11_u, g12_u, g12_v, g22_v;
    Core::Geometry::InverseMetricCoefficient g12inv_u, g21inv_v, g12inv_z, g21inv_z;
    Field g11_z, g12_z, g22_z;
    Kokkos::View<Real> fact1_zeta, fact2_zeta;
    Real rdx, rdy;
    int component;
    bool evaluate = true;

    KOKKOS_INLINE_FUNCTION Real
    dw1(int k, int j, int i) const {
        return (w(k, j, i + 1) - w(k, j, i)) * rdx;
    }

    KOKKOS_INLINE_FUNCTION Real
    dw2(int k, int j, int i) const {
        return (w(k, j + 1, i) - w(k, j, i)) * rdy;
    }

    KOKKOS_INLINE_FUNCTION Real
    raised_eta(int k, int j, int i) const {
        const Real d1 = dw1(k, j, i);
        const Real d2 = real(0.25) * (dw2(k, j, i) + dw2(k, j - 1, i) +
            dw2(k, j, i + 1) + dw2(k, j - 1, i + 1));
        const Real dz = g11_u(j, i) * (f.u1(k + 1, j, i) - f.u1(k, j, i)) * f.inverse_spacing(k);
        return (d1 + dz) / g11_u(j, i) +
               g12inv_u(j, i) * (d2 - g12_u(j, i) * d1 / g11_u(j, i));
    }

    KOKKOS_INLINE_FUNCTION Real
    raised_xi(int k, int j, int i) const {
        const Real d2 = dw2(k, j, i);
        const Real d1 = real(0.25) * (dw1(k, j, i) + dw1(k, j, i - 1) +
            dw1(k, j + 1, i) + dw1(k, j + 1, i - 1));
        const Real dz = g22_v(j, i) * (f.u2(k + 1, j, i) - f.u2(k, j, i)) * f.inverse_spacing(k);
        return (d2 + dz) / g22_v(j, i) +
               g21inv_v(j, i) * (d1 - g12_v(j, i) * d2 / g22_v(j, i));
    }

    KOKKOS_INLINE_FUNCTION Real
    cross_u(int k, int j, int i) const {
        return Core::Geometry::weighted_cross<true>(f.u2, g12_v, k, j, i);
    }

    KOKKOS_INLINE_FUNCTION Real
    cross_v(int k, int j, int i) const {
        return Core::Geometry::weighted_cross<false>(f.u1, g12_u, k, j, i);
    }

    KOKKOS_INLINE_FUNCTION Real
    r_eta(int k, int j, int i) const {
        return dw1(k, j, i) +
               g11_u(j, i) * (f.u1(k + 1, j, i) - f.u1(k, j, i)) * f.inverse_spacing(k) +
               (cross_u(k + 1, j, i) - cross_u(k, j, i)) * f.inverse_spacing(k);
    }

    KOKKOS_INLINE_FUNCTION Real
    r_xi(int k, int j, int i) const {
        return dw2(k, j, i) +
               g22_v(j, i) * (f.u2(k + 1, j, i) - f.u2(k, j, i)) * f.inverse_spacing(k) +
               (cross_v(k + 1, j, i) - cross_v(k, j, i)) * f.inverse_spacing(k);
    }

    struct HorizontalShear {
        Real cross, diagonal;
    };

    template <bool First>
    KOKKOS_INLINE_FUNCTION HorizontalShear
    horizontal(int k, int j, int i) const {
        const Real south = f.u1(k, j, i), north = f.u1(k, j + 1, i);
        const Real west = f.u2(k, j, i), east = f.u2(k, j, i + 1);
        const Real g11 = g11_z(j, i), g22 = g22_z(j, i);
        const Real du = g11 * (north - south) * rdy;
        const Real dv = g22 * (east - west) * rdx;
        const Real correction =
            ((g22_v(j, i + 1) - g22) * east - (g22_v(j, i) - g22) * west) * rdx -
            ((g11_u(j + 1, i) - g11) * north - (g11_u(j, i) - g11) * south) * rdy +
            (cross_v(k, j, i + 1) - cross_v(k, j, i)) * rdx -
            (cross_u(k, j + 1, i) - cross_u(k, j, i)) * rdy;
        const Real curl = dv - du + correction;
        const Real g12 = g12inv_z(j, i), g21 = g21inv_z(j, i);
        // Expand g^11 and g^22 using g^ai g_ib = delta^a_b to keep the
        // symmetric shear in the same order as the original Takacs stencil.
        if constexpr (First) {
            return {(du + dv + correction - g12 * g12_z(j, i) * curl) / g11, -g12 * curl};
        }
        return {(du + dv - correction + g21 * g12_z(j, i) * curl) / g22, g21 * curl};
    }

    KOKKOS_INLINE_FUNCTION Real
    xi_pair(int k, int j, int i) const {
        return f.omega1_over_rho(k, j, i) + f.omega1_over_rho(k, j, i + 1);
    }

    KOKKOS_INLINE_FUNCTION Real
    eta_pair(int k, int j, int i) const {
        return -f.omega2_over_rho(k, j, i) - f.omega2_over_rho(k, j + 1, i);
    }

    KOKKOS_INLINE_FUNCTION Real
    zeta_pair(int k, int j, int i) const {
        return f.rho_up(k) * (f.omega3_over_rho(k, j, i) + f.omega3_over_rho(k + 1, j, i));
    }

    KOKKOS_INLINE_FUNCTION Real
    top_term(int k, int j, int i) const {
        return xi_pair(k, j, i) * (r_eta(k, j, i) + r_eta(k, j + 1, i)) -
               eta_pair(k, j, i) * (r_xi(k, j, i) + r_xi(k, j, i + 1));
    }

    KOKKOS_INLINE_FUNCTION void
    operator()(int k, int j, int i) const {
        if (!evaluate) {
            return;
        }
        Real value = real(0.0);
        if (component == 0) {
            for (int ii = i - 1; ii <= i; ++ii) {
                const auto lo = horizontal<true>(k, j, ii);
                const auto hi = horizontal<true>(k + 1, j, ii);
                const Real cross = f.fn2(k) * lo.cross + f.fn1(k) * hi.cross;
                const Real diag = f.fn2(k) * lo.diagonal + f.fn1(k) * hi.diagonal;
                const Real re = raised_eta(k, j, ii) + raised_eta(k, j + 1, ii);
                value += -eta_pair(k, j, ii) * cross + zeta_pair(k, j, ii) * re +
                         xi_pair(k, j, ii) * diag;
            }
        }
        else if (component == 1) {
            for (int jj = j - 1; jj <= j; ++jj) {
                const auto lo = horizontal<false>(k, jj, i);
                const auto hi = horizontal<false>(k + 1, jj, i);
                const Real cross = f.fn2(k) * lo.cross + f.fn1(k) * hi.cross;
                const Real diag = f.fn2(k) * lo.diagonal + f.fn1(k) * hi.diagonal;
                const Real rx = raised_xi(k, jj, i) + raised_xi(k, jj, i + 1);
                value -= xi_pair(k, jj, i) * cross + zeta_pair(k, jj, i) * rx -
                         eta_pair(k, jj, i) * diag;
            }
        }
        else {
            value = fact1_zeta() * top_term(k, j, i) + fact2_zeta() * top_term(k - 1, j, i);
        }
        output(k, j, i) += real(0.0625) * value;
    }
};

struct TopFields : CanonicalVorticityFields {
    Volume u1, u2, w;
    InverseSpacing inverse_spacing_mid, inverse_spacing_up;
};

TopFields
bind_top_fields(const Core::State& state, const Core::Parameters& params) {
    TopFields fields{};
    static_cast<CanonicalVorticityFields&>(fields) = bind_vorticity_fields(state);

    fields.u1 = state.get_field<3>("u_con").get_device_data();
    fields.u2 = state.get_field<3>("v_con").get_device_data();
    fields.w = state.get_field<3>("w").get_device_data();

    fields.inverse_spacing_mid = {params.flex_height_coef_mid.get_device_data(), params.rdz};
    fields.inverse_spacing_up = {params.flex_height_coef_up.get_device_data(), params.rdz};

    return fields;
}

struct HorizontalTransportFunctor {
    Kokkos::View<const GeneralizedHorizontalVorticityTransportDeviceView> transport;

    CanonicalHorizontalTransportFields fields;

    Volume output;

    bool first_component = true;
    int begin = 0;
    int end = 0;
    bool evaluate = true;

    KOKKOS_INLINE_FUNCTION
    void
    operator()(int k, int j, int i) const {

        if (!evaluate) {
            return;
        }

        const auto t =
            first_component
                ? transport().calculate_omega1_at_v(fields, fields.w, k, j, i, begin, end)
                : transport().calculate_omega2_at_u(fields, fields.w, k, j, i, begin, end);

        // Convert true omega^2 tendency to the
        // historical VVM eta_con = -omega^2 sign.
        const Real sign = first_component ? real(1.0) : real(-1.0);

        output(k, j, i) += sign * (t.q1 + t.q2 + t.vertical);
    }
};

// Select the term on the host so inlining can eliminate the unused strain
// calculations and their stencil loads/divisions from each GPU kernel.
template <Term SelectedTerm>
struct HorizontalDeformationFunctor {
    GeneralizedHorizontalDeformationDeviceView deformation;
    CanonicalHorizontalDeformationFields fields;
    Volume output;

    bool first_component = true;
    bool evaluate = true;

    KOKKOS_INLINE_FUNCTION
    void
    operator()(int k, int j, int i) const {
        if (!evaluate) {
            return;
        }

        const auto t = first_component ? deformation.calculate_omega1_at_v(fields, k, j, i)
                                       : deformation.calculate_omega2_at_u(fields, k, j, i);

        const Real value = SelectedTerm == Term::Stretching ? t.stretching : t.planetary;

        const Real sign = first_component ? real(1.0) : real(-1.0);

        output(k, j, i) += sign * value;
    }
};

template <Term SelectedTerm>
struct TopTendencyFunctor {
    Kokkos::View<const GeneralizedTopTransportDeviceView> transport;
    GeneralizedTopDeformationDeviceView deformation;
    TopFields fields;
    Volume output;

    bool evaluate = true;

    KOKKOS_INLINE_FUNCTION
    void
    operator()(int k, int j, int i) const {

        if (!evaluate) {
            return;
        }

        Real value = real(0.0);

        if constexpr (SelectedTerm == Term::Transport || SelectedTerm == Term::Planetary) {
            const auto t =
                transport().calculate_at_z(fields, k, j, i, SelectedTerm == Term::Planetary);

            value = t.q1 + t.q2 + t.vertical;
        }

        if constexpr (SelectedTerm != Term::Transport) {
            const auto t = deformation.calculate_at_z(fields, k, j, i);

            value += SelectedTerm == Term::Stretching ? t.stretching : t.planetary;
        }

        output(k, j, i) += value;
    }
};

template <Term SelectedTerm>
void
prepare_term_execution() {
    const auto policy = Kokkos::Experimental::require(Policy({0, 0, 0}, {1, 1, 1}),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);

    if constexpr (SelectedTerm == Term::Twisting) {
        TakacsTwistingFunctor twisting{};
        twisting.evaluate = false;
        Kokkos::parallel_for("PrepareTakacsTwisting", policy, twisting);
        return;
    }

    if constexpr (SelectedTerm != Term::Transport) {
        HorizontalDeformationFunctor<SelectedTerm> preparation{};
        preparation.evaluate = false;
        Kokkos::parallel_for("PrepareGeneralizedHorizontalDeformation", policy, preparation);
    }

    TopTendencyFunctor<SelectedTerm> preparation{};
    preparation.evaluate = false;
    Kokkos::parallel_for("PrepareGeneralizedTopVorticityTendency", policy, preparation);
}

} // namespace

GeneralizedVorticityTendency::GeneralizedVorticityTendency(
    const Core::Geometry::HorizontalGeometry& geometry)
    : horizontal_transport_("Generalized horizontal vorticity transport"),
      top_transport_("Generalized top vorticity transport"),
      horizontal_deformation_(make_generalized_horizontal_deformation_device_view(geometry)),
      top_deformation_(make_generalized_top_deformation_device_view(geometry)) {
    auto ht = Kokkos::create_mirror_view(horizontal_transport_);
    ht() = make_generalized_horizontal_vorticity_transport_device_view(geometry);
    Kokkos::deep_copy(horizontal_transport_, ht);

    auto tt = Kokkos::create_mirror_view(top_transport_);
    tt() = make_generalized_top_transport_device_view(geometry);
    Kokkos::deep_copy(top_transport_, tt);

    prepare_execution();
}

void
GeneralizedVorticityTendency::prepare_execution() {
    HorizontalTransportFunctor transport_preparation{};
    transport_preparation.evaluate = false;

    Kokkos::parallel_for("PrepareGeneralizedHorizontalVorticityTransport",
        Kokkos::Experimental::require(Policy({0, 0, 0}, {1, 1, 1}),
            Kokkos::Experimental::WorkItemProperty::HintLightWeight),
        transport_preparation);

    // Warm every specialized functor before CUDA graph capture.
    prepare_term_execution<Term::Transport>();
    prepare_term_execution<Term::Stretching>();
    prepare_term_execution<Term::Twisting>();
    prepare_term_execution<Term::Planetary>();

    Kokkos::fence();
}

void
GeneralizedVorticityTendency::add_from_canonical_state(const Core::State& state,
    const Core::Grid& grid,
    const Core::Parameters& params,
    Core::Field<3>& output,
    const std::string& variable,
    Term term) const {

    const int component = variable == "xi"     ? 0
                          : variable == "eta"  ? 1
                          : variable == "zeta" ? 2
                                               : -1;

    if (component < 0) {
        throw std::invalid_argument("Generalized vorticity tendencies "
                                    "require xi, eta or zeta.");
    }

    if (term != Term::Transport && term != Term::Stretching && term != Term::Twisting &&
        term != Term::Planetary) {

        throw std::invalid_argument("Invalid generalized vorticity "
                                    "tendency term.");
    }

    const int h = grid.get_halo_cells();
    const int nz = grid.get_local_total_points_z();
    const int ny = grid.get_local_total_points_y();
    const int nx = grid.get_local_total_points_x();
    const int top = nz - h - 1;

    if (h < 2 || top - h < 2 || ny <= 2 * h || nx <= 2 * h) {

        throw std::invalid_argument("Generalized vorticity tendencies "
                                    "require two horizontal halos, "
                                    "a nonempty horizontal domain and "
                                    "at least three wind levels.");
    }

    const auto data = output.get_device_data();

    if (data.extent(0) != static_cast<std::size_t>(nz) ||
        data.extent(1) != static_cast<std::size_t>(ny) ||
        data.extent(2) != static_cast<std::size_t>(nx)) {

        throw std::invalid_argument("Vorticity tendency output does "
                                    "not match the Grid extent.");
    }

    using Core::Geometry::HorizontalLocation;
    const auto& geometry = grid.geometry();
    if (term == Term::Twisting) {
        const auto gu = geometry.device_view(HorizontalLocation::U);
        const auto gv = geometry.device_view(HorizontalLocation::V);
        const auto gz = geometry.device_view(HorizontalLocation::Z);
        const int begin = component == 2 ? top : h;
        const int end = component == 2 ? top + 1 : top;
        Kokkos::parallel_for("TakacsTwisting",
            Kokkos::Experimental::require(Policy({begin, h, h}, {end, ny - h, nx - h}),
                Kokkos::Experimental::WorkItemProperty::HintLightWeight),
            TakacsTwistingFunctor{bind_horizontal_deformation_fields(state, params),
                state.get_field<3>("w").get_device_data(),
                output.get_mutable_device_data(),
                gu.g_cov.a11,
                gu.g_cov.a12,
                gv.g_cov.a12,
                gv.g_cov.a22,
                {gu.sqrt_g_g_contra.a12, gu.inv_sqrt_g},
                {gv.sqrt_g_g_contra.a21, gv.inv_sqrt_g},
                {gz.sqrt_g_g_contra.a12, gz.inv_sqrt_g},
                {gz.sqrt_g_g_contra.a21, gz.inv_sqrt_g},
                gz.g_cov.a11,
                gz.g_cov.a12,
                gz.g_cov.a22,
                params.fact1_zeta.get_device_data(),
                params.fact2_zeta.get_device_data(),
                gu.rdq1,
                gv.rdq2,
                component});
        return;
    }

    if (component != 2) {
        const auto policy = Kokkos::Experimental::require(Policy({h, h, h}, {top, ny - h, nx - h}),
            Kokkos::Experimental::WorkItemProperty::HintLightWeight);

        if (term == Term::Transport) {
            Kokkos::parallel_for("GeneralizedHorizontalVorticityTransport",
                policy,
                HorizontalTransportFunctor{horizontal_transport_,
                    bind_horizontal_transport_fields(state, params),
                    output.get_mutable_device_data(),
                    component == 0,
                    h,
                    top});
        }
        else {
            const auto launch = [&](auto selection) {
                constexpr Term selected = decltype(selection)::value;
                Kokkos::parallel_for("GeneralizedHorizontalDeformation",
                    policy,
                    HorizontalDeformationFunctor<selected>{horizontal_deformation_,
                        bind_horizontal_deformation_fields(state, params),
                        output.get_mutable_device_data(),
                        component == 0});
            };
            switch (term) {
            case Term::Stretching:
                launch(std::integral_constant<Term, Term::Stretching>{});
                break;
            case Term::Twisting:
                break;
            case Term::Planetary:
                launch(std::integral_constant<Term, Term::Planetary>{});
                break;
            case Term::Transport:
                break;
            }
        }

        return;
    }

    const auto launch = [&](auto selection) {
        constexpr Term selected = decltype(selection)::value;
        Kokkos::parallel_for("GeneralizedTopVorticityTendency",
            Kokkos::Experimental::require(Policy({top, h, h}, {top + 1, ny - h, nx - h}),
                Kokkos::Experimental::WorkItemProperty::HintLightWeight),
            TopTendencyFunctor<selected>{top_transport_,
                top_deformation_,
                bind_top_fields(state, params),
                output.get_mutable_device_data()});
    };
    switch (term) {
    case Term::Transport:
        launch(std::integral_constant<Term, Term::Transport>{});
        break;
    case Term::Stretching:
        launch(std::integral_constant<Term, Term::Stretching>{});
        break;
    case Term::Twisting:
        break;
    case Term::Planetary:
        launch(std::integral_constant<Term, Term::Planetary>{});
        break;
    }
}

} // namespace VVM::Dynamics::Operators
