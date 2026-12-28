#pragma once

#include "../core/model.hpp"
#include "../cowling_rayleigh.hpp"
#include <cmath>
#include <limits>

namespace disper26::api {
namespace detail {

// Check the geometry before preparing the model. Explicitly flattened input
// keeps its wave binding and uses gravity in the supplied flat coordinates.
inline VelocityGridRefinement cowling_rayleigh_stack(const Model& model) {
    const auto& data = model.data();
    if (!is_layer_cake_kind(data.kind) || data.geometry.kind != "flat")
        unsupported("Direct Cowling Rayleigh dispersion requires a flat Layer-cake model.");
    auto grid = mesh(PreparedModel(model, "Rayleigh").solver, 0);
    auto unloaded = [](const psv::Material& p) {
        require(p.gravity == 0., "Supply a gravity-free model and set gravity on the call.");
        if (p.gravity_internal_scale != 1. || p.gravity_surface_scale != 0.)
            unsupported("Direct Cowling dispersion requires the default gravity scales.");
    };
    unloaded(grid.halfspace);
    if (isLiquidLayer(grid.halfspace))
        unsupported("Direct Cowling dispersion requires a solid halfspace.");
    bool solid = false;
    for (const auto& p : grid.layers) {
        unloaded(p);
        if (!isLiquidLayer(p)) {
            solid = true;
            continue;
        }
        const auto& top = grid.layers.front();
        if (solid || !psv::same(p.rho, top.rho, top.rho) || !psv::same(p.c33, top.c33, top.c33))
            unsupported("Only a uniform surface ocean is supported.");
    }
    return grid;
}

inline std::string cowling_rayleigh_reason(const Model& model, const std::string& wave) {
    namespace sc = psv::coupled::solid_cowling;
    if (wave != "Rayleigh") return "Direct Cowling dispersion requires Rayleigh waves.";
    try {
        const auto grid = cowling_rayleigh_stack(model);
        sc::validate_media({grid.layers, grid.thicknesses, grid.halfspace}, sc::SolidSymmetry::VTI);
    } catch (const Error& e) {
        return e.what();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

inline const char* cowling_missing_reason(const psv::coupled::solid_cowling::RayleighFailure& e) {
    using Issue = psv::coupled::solid_cowling::MatchIssue;
    switch (e.issue) {
        case Issue::Missing:   return "reference_not_found";
        case Issue::Count:     return "reference_unverified";
        case Issue::Neighbor:  return "neighbor_unverified";
        case Issue::Untrapped: return "window_untrapped";
        case Issue::Lost:      return "no_local_crossing";
        case Issue::Ambiguous: return "ambiguous_match";
        case Issue::Precision: return "precision_unresolved";
        case Issue::Numerical: break;
    }
    throw Error("numerical_failure", e.what());
}

} // namespace detail

CowlingRayleighResult compute_dispersion_cowling_rayleigh(const Model& model, double period,
    int reference_mode, double gravity, const std::string& region) {
    namespace sc = psv::coupled::solid_cowling;
    detail::positive(period, "period");
    detail::require(reference_mode >= 0 && reference_mode < std::numeric_limits<int>::max() - 1,
        "reference_mode must be nonnegative and leave room for the upper neighbor");
    detail::require(std::isfinite(gravity) && gravity >= 0.,
        "gravity must be a finite nonnegative magnitude in km/s^2");
    detail::require(region == "solid" || region == "fluid" || region == "all",
        "region must be all, solid or fluid");
    const double omega = 2. * M_PI / period;
    detail::positive(omega, "angular frequency");
    detail::check_q_period(model.data(), period);

    CowlingRayleighResult out;
    out.period = period;
    out.reference_mode = reference_mode;
    out.gravity = gravity;
    out.region = region;
    auto& diag = out.diagnostics;
    diag = detail::diagnostic("cowling_local", {});
    auto grid = detail::cowling_rayleigh_stack(model);
    const psv::Stack stack(grid.layers, grid.thicknesses, grid.halfspace);
    if (region != "solid")
        for (int i = 0; i < stack.first; ++i) grid.layers[i].gravity = gravity;
    if (region == "fluid" && stack.first == 0)
        diag.messages.push_back("No fluid layers are present. The applied gravity is zero.");
    try {
        const sc::SolidGravity solid(region == "fluid" ? 0. : gravity);
        const auto result = sc::rayleigh_candidate(stack, omega, solid, reference_mode);
        out.reference_phase_velocity = result.reference.c;
        out.reference_mode_verified = true;
        out.phase_velocity = result.c;
        out.group_velocity = result.group_velocity;
        out.residual = result.residual;
        out.local_evaluations = result.evaluations;
        diag.messages.push_back("Only the gravity-free reference mode was verified.");
    } catch (const sc::RayleighFailure& e) {
        diag.missing_reason = detail::cowling_missing_reason(e);
        diag.status = "missing";
        diag.messages.push_back(e.what());
        out.local_evaluations = e.evaluations;
    } catch (const std::invalid_argument& e) {
        throw Error("invalid_argument", e.what());
    } catch (const std::logic_error& e) {
        throw Error("numerical_failure", e.what());
    } catch (const std::runtime_error& e) {
        throw Error("numerical_failure", e.what());
    }
    for (const char* quantity : {"reference_phase_velocity", "phase_velocity", "group_velocity", "residual"})
        diag.availability[quantity] = diag.status == "ok" ? "computed" : "missing";
    detail::finish(diag, false);
    return out;
}

} // namespace disper26::api
