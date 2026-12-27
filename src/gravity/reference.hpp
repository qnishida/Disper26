#pragma once

#include "../core/verification.hpp"

namespace disper26::api::detail {

inline const SolutionData& gravity_reference(const ModeSolution& solution,
                                             double gravity, const std::string& region) {
    const auto& data = Access::solution(solution);
    if (data.eft.cps_corrected)
        unsupported("Use the uncorrected flat solution for the separate gravity correction.");
    if (data.wave != "Rayleigh")
        unsupported("The gravity correction is applicable to Rayleigh waves only.");
    if (!is_layer_cake_kind(data.model.data().kind) || data.model.data().geometry.kind != "flat")
        unsupported("The adopted gravity correction requires a flat Layer-cake model.");
    require(std::isfinite(gravity) && gravity >= 0.0,
        "gravity must be a finite nonnegative magnitude in km/s^2");
    require(region == "all" || region == "solid" || region == "fluid",
        "region must be all, solid or fluid");
    return data;
}

inline VelocityGridRefinement gravity_stack(const ModeSolution& solution) {
    auto stack = mesh(Access::solution(solution).solver, 0);
    require(stack.halfspace.gravity == 0.0,
        "Gravity correction requires a non-gravitating reference model.");
    for (const auto& material : stack.layers)
        require(material.gravity == 0.0,
            "Gravity correction requires a non-gravitating reference model.");
    try {
        ensure_mode_verified(solution);
    } catch (const ModeOrderRootNotFound& error) {
        // An existing local root cannot represent an absent requested mode.
        throw Error("mode_mismatch", error.what());
    }
    return stack;
}

} // namespace disper26::api::detail
