#include <disper26/api.hpp>
#include <cassert>
#include <cmath>
#include <type_traits>

using namespace disper26::api;

namespace {

constexpr double g = 9.80665e-3;
constexpr auto dry_warning = "No fluid layers are present. The applied gravity is zero.";
const auto water = create_fluid_parameters(1.5, 1.03);
const auto crust = create_isotropic_parameters(3.2, 5.8, 2.7);
const auto hs = create_isotropic_parameters(4.5, 8., 3.3);

Material horizontal(Material p) {
    p.A *= 1.08;
    p.F *= .96;
    p.N *= 1.06;
    return p;
}

void check_capability(const Model& model, bool supported, const char* wave = "Rayleigh") {
    int matches = 0;
    for (const auto& cap : get_capabilities(model, wave)) {
        if (cap.operation != "dispersion_cowling_rayleigh") continue;
        ++matches;
        assert(cap.method == "cowling_local" && cap.basis.empty());
        assert(cap.supported == supported && cap.reason.empty() == supported);
    }
    assert(matches == 1);
}

void check_diagnostics(const CowlingRayleighResult& r, bool ok) {
    const auto& d = r.diagnostics;
    assert(d.method == "cowling_local" && d.backend == "native");
    assert(d.status == (ok ? "ok" : "missing") && d.missing_reason.empty() == ok);
    assert(d.convergence == "not_evaluated" && std::isnan(d.relative_error));
    assert(!d.mode_verified && d.level_mode_verified.empty() && r.reference_mode_verified == ok);
    assert(!d.messages.empty() && !d.messages.back().empty());
    assert(d.fallback_count == 0 && d.fallback_reasons.empty());
    for (const char* q : {"reference_phase_velocity", "phase_velocity", "group_velocity", "residual"}) {
        assert(d.availability.at(q) == (ok ? "computed" : "missing"));
        assert(d.convergence_by_quantity.at(q) == (ok ? "not_evaluated" : "missing"));
    }
}

void check_pair(const CowlingRayleighResult& r, double c, double u) {
    check_diagnostics(r, true);
    assert(r.reference_phase_velocity > 0. && std::isfinite(r.reference_phase_velocity));
    assert(std::abs(r.phase_velocity - c) <= 1.e-9 * std::abs(c));
    assert(std::abs(r.group_velocity - u) <= 1.e-9 * std::abs(u));
    assert(r.residual >= 0. && r.residual <= 1.e-12 && r.local_evaluations > 0);
}

void held(const CowlingRayleighResult& r, const char* reason, bool tried) {
    check_diagnostics(r, false);
    assert(r.diagnostics.missing_reason == reason);
    assert(std::isnan(r.reference_phase_velocity) && std::isnan(r.phase_velocity));
    assert(std::isnan(r.group_velocity) && std::isnan(r.residual));
    assert(tried ? r.local_evaluations > 0 : r.local_evaluations == 0);
}

template<class Call>
void error(const char* code, Call call) {
    try { call(); }
    catch (const Error& e) {
        assert(e.code == code && *e.what());
        return;
    }
    throw std::runtime_error("Expected an API error");
}

void ocean() {
    // Independent 75-digit determinant values in fixtures/solid_cowling_modes.hpp.
    const auto m = create_layer_cake_model({water, water, crust}, {1., 2., 20.}, hs);
    check_capability(m, true);
    check_capability(m, false, "Love");
    const auto solid = compute_dispersion_cowling_rayleigh(m, 100.);
    assert(solid.period == 100. && solid.reference_mode == 0);
    assert(solid.gravity == g && solid.region == "solid");
    check_pair(solid, 4.04599876140675, 3.9649328014038883);
    const auto all = compute_dispersion_cowling_rayleigh(m, 100., 0, g, "all");
    const auto fluid = compute_dispersion_cowling_rayleigh(m, 100., 0, g, "fluid");
    const auto zero = compute_dispersion_cowling_rayleigh(m, 100., 0, 0., "all");
    check_pair(all, 4.045995999533634, 3.9649015712676383);
    check_pair(fluid, 4.050578413831592, 3.96891097772839);
    assert(fluid.diagnostics.messages.front() != dry_warning);
    check_pair(zero, 4.050581190363335, 3.968942345000505);
    assert(all.region == "all" && fluid.region == "fluid" && zero.gravity == 0.);
    for (const auto* r : {&solid, &fluid, &all, &zero})
        assert(std::abs(r->reference_phase_velocity - zero.phase_velocity) <= 1.e-9 * zero.phase_velocity);
    for (const auto& p : m.data().materials) assert(p.gravity == 0.);
    assert(m.data().halfspace.gravity == 0.);
    const auto ordinary = compute_dispersion(m, 100.);
    assert(std::abs(ordinary.phase_velocity() - zero.phase_velocity) <= 1.e-9 * zero.phase_velocity);
    const auto single = create_pancake_model({water, crust}, {3., 20.}, hs);
    check_capability(single, true);
    check_pair(compute_dispersion_cowling_rayleigh(single, 100., 0, g, "all"),
               all.phase_velocity, all.group_velocity);
    const auto vti = create_layer_cake_model({water, horizontal(crust)}, {3., 20.}, hs);
    check_capability(vti, true);
    check_pair(compute_dispersion_cowling_rayleigh(vti, 100., 0, g, "all"),
               4.059958531391447, 3.990722961436686);
}

void land() {
    // Same independent 100-digit traction zeros as test_cowling_rayleigh_local.
    const auto layered = create_layer_cake_model({crust}, {20.}, hs);
    check_pair(compute_dispersion_cowling_rayleigh(layered, 100.), 4.054841182727214, 3.982382042227073);
    const auto bare = create_layer_cake_model({}, {}, hs);
    check_capability(bare, true);
    check_capability(bare, false, "Love");
    check_pair(compute_dispersion_cowling_rayleigh(bare, 100.), 4.151316714312679, 4.151931503717042);
    check_pair(compute_dispersion_cowling_rayleigh(bare, 100., 0, g, "all"),
               4.151316714312679, 4.151931503717042);
    const auto fluid = compute_dispersion_cowling_rayleigh(bare, 100., 0, g, "fluid");
    check_pair(fluid, 4.150909460643234, 4.150909460643234);
    assert(fluid.region == "fluid" && fluid.gravity == g && fluid.diagnostics.messages.size() >= 2);
    assert(fluid.diagnostics.messages.front() == dry_warning);
    const auto zero = compute_dispersion_cowling_rayleigh(bare, 100., 0, 0.);
    check_pair(zero, fluid.phase_velocity, fluid.group_velocity);
    assert(zero.diagnostics.messages.front() != dry_warning);
    const auto half = horizontal(hs);
    check_pair(compute_dispersion_cowling_rayleigh(create_layer_cake_model({}, {}, half), 100.),
               4.194322494566881, 4.195293599571032);
    const auto mixed = create_layer_cake_model(
        {create_isotropic_parameters(1.2, 2.8, 2.2), horizontal(crust)}, {1., 20.}, half);
    check_capability(mixed, true);
    const auto overtone = compute_dispersion_cowling_rayleigh(mixed, 1., 1);
    assert(overtone.reference_mode == 1);
    check_pair(overtone, 2.1671701263000083, 1.6313327344334638);
    assert(std::abs(overtone.reference_phase_velocity - 2.1671650238929825) <= 1.e-9 * 2.1671650238929825);
}

void holds() {
    const auto bare = create_layer_cake_model({}, {}, hs);
    const auto missing = compute_dispersion_cowling_rayleigh(bare, 100., 1);
    held(missing, "reference_not_found", false);
    assert(missing.period == 100. && missing.reference_mode == 1 && missing.gravity == g);
    const auto dry_fluid = compute_dispersion_cowling_rayleigh(bare, 100., 1, g, "fluid");
    held(dry_fluid, "reference_not_found", false);
    assert(dry_fluid.diagnostics.messages.front() == dry_warning);
    const Material oblique{2., 3., 8., -4., 4., .5};
    held(compute_dispersion_cowling_rayleigh(create_layer_cake_model({}, {}, oblique), 100.),
         "reference_unverified", false);
    const auto soft = create_layer_cake_model({create_isotropic_parameters(.05, 1.6, 1.7)}, {1.}, hs);
    held(compute_dispersion_cowling_rayleigh(soft, 5., 1), "neighbor_unverified", false);
    held(compute_dispersion_cowling_rayleigh(bare, 100., 0, 1.), "window_untrapped", false);
    const auto wet = create_layer_cake_model({water, crust}, {3., 20.}, hs);
    held(compute_dispersion_cowling_rayleigh(wet, 100., 0, 1., "fluid"), "ambiguous_match", false);
    held(compute_dispersion_cowling_rayleigh(bare, 900.), "no_local_crossing", true);
    // A resolved phase zero can still have an unresolved halfspace tangent.
    const auto dry = create_layer_cake_model({crust}, {20.}, hs);
    held(compute_dispersion_cowling_rayleigh(dry, 10., 1), "precision_unresolved", true);
}

void validation() {
    const auto bare = create_layer_cake_model({}, {}, hs);
    for (double x : {-1., std::numeric_limits<double>::infinity(), missing_value}) {
        error("invalid_argument", [&] { compute_dispersion_cowling_rayleigh(bare, x); });
        error("invalid_argument", [&] { compute_dispersion_cowling_rayleigh(bare, 100., 0, x); });
    }
    for (double x : {0., std::numeric_limits<double>::min()})
        error("invalid_argument", [&] { compute_dispersion_cowling_rayleigh(bare, x); });
    error("invalid_argument", [&] { compute_dispersion_cowling_rayleigh(bare, 100., 0, g, "water"); });
    error("invalid_argument", [&] { compute_dispersion_cowling_rayleigh({}, 100.); });
    // Bad mode indices must be detected before surface stiffness overflow.
    const auto extreme = create_layer_cake_model({}, {}, create_isotropic_parameters(1., std::sqrt(3.), 1.e200));
    // The structure is eligible even when numerical precision is insufficient.
    check_capability(extreme, true);
    for (int n : {-1, std::numeric_limits<int>::max() - 1, std::numeric_limits<int>::max()})
        error("invalid_argument", [&] { compute_dispersion_cowling_rayleigh(extreme, 100., n); });
    held(compute_dispersion_cowling_rayleigh(extreme, 100.), "precision_unresolved", false);

    // Near the bare Rayleigh root at 1 s, scaling by the wavenumber
    // exponent halves g. This takes the smallest normal double below
    // the normal range required by the VTI halfspace calculation.
    error("numerical_failure", [&] {
        compute_dispersion_cowling_rayleigh(bare, 1., 0, std::numeric_limits<double>::min());
    });

    auto reject = [](const Model& m, const char* code = "unsupported") {
        check_capability(m, false);
        error(code, [&] { compute_dispersion_cowling_rayleigh(m, 100., 0, 0.); });
    };
    reject(create_grid_model({0., 20.}, {crust, hs}, "stiffness"));
    reject(create_layer_cake_model({crust, water}, {20., 3.}, hs));
    reject(create_layer_cake_model({}, {}, water));
    reject(create_layer_cake_model({water, create_fluid_parameters(1.6, 1.03)}, {1., 2.}, hs));
    reject(create_layer_cake_model({water, create_fluid_parameters(1.5, 1.05)}, {1., 2.}, hs));
    auto nonacoustic = water;
    nonacoustic.F *= .9;
    reject(create_layer_cake_model({nonacoustic}, {3.}, hs), "invalid_argument");
    auto loaded = water;
    loaded.gravity = g;
    reject(create_layer_cake_model({water, loaded}, {1., 2.}, hs), "invalid_argument");
    auto solid = hs;
    solid.gravity = g;
    reject(create_layer_cake_model({}, {}, solid), "invalid_argument");
    reject(create_layer_cake_model({solid}, {1.}, hs), "invalid_argument");
    auto scaled = water;
    scaled.gravity_surface_scale = 1.;
    reject(create_layer_cake_model({scaled}, {3.}, hs));
    scaled = hs;
    scaled.gravity_internal_scale = .5;
    reject(create_layer_cake_model({}, {}, scaled));
    auto bad = crust;
    bad.F = bad.C;
    reject(create_layer_cake_model({bad}, {20.}, hs), "invalid_argument");
    reject(create_layer_cake_model({water}, {3.}, bad), "invalid_argument");

    const auto spherical = create_layer_cake_model({crust}, {20.}, hs, {"spherical_cps"});
    reject(spherical);
    reject(earth_flattening_transformation(spherical, "Love"), "invalid_argument");
    const auto flat = earth_flattening_transformation(spherical, "Rayleigh");
    check_capability(flat, true);
    const auto& d = flat.data();
    const auto explicit_flat = create_layer_cake_model(d.materials, d.thicknesses, d.halfspace);
    const auto expected = compute_dispersion_cowling_rayleigh(explicit_flat, 100.);
    check_pair(compute_dispersion_cowling_rayleigh(flat, 100.), expected.phase_velocity, expected.group_velocity);

    // The direct operation must respect the same Q-period binding as ordinary dispersion.
    const auto corrected = apply_mineos_physical_dispersion(bare, {600.}, {300.}, 1., 100.);
    check_capability(corrected, true);
    error("invalid_argument", [&] { compute_dispersion_cowling_rayleigh(corrected, 50.); });
    const auto fixed = create_layer_cake_model({}, {}, corrected.data().halfspace);
    const auto direct = compute_dispersion_cowling_rayleigh(fixed, 100.);
    check_pair(compute_dispersion_cowling_rayleigh(corrected, 100.), direct.phase_velocity, direct.group_velocity);
}

} // namespace

int main() {
    static_assert(!std::is_convertible_v<CowlingRayleighResult, ModeSolution>);
    ocean();
    land();
    holds();
    validation();
}
