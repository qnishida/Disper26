#pragma once

#include "../core/verification.hpp"

namespace disper26::api {

namespace detail {
// Direct port of the adopted inversion/disper26_inv/gravity.py calculation.
// Preserve its integration, neighboring-frequency tracking and polishing;
// this is a post-correction and does not modify the underlying solution.
inline double gravity_polish_root(const VelocityGridRefinement& stack,
    double omega, double root) {
    auto f = [&](double c) { return py_calculateDispersionValue(stack.layers,
        stack.thicknesses, stack.halfspace, omega, c, "Rayleigh"); };
    double lo = root * (1.0 - 1e-7), hi = root * (1.0 + 1e-7);
    double f_lo = f(lo), f_hi = f(hi);
    if (!std::isfinite(f_lo) || !std::isfinite(f_hi) || f_lo * f_hi > 0.0) return root;
    for (int iteration = 0; iteration < 200; ++iteration) {
        const double mid = 0.5 * (lo + hi);
        if (hi - lo <= 1e-15 * mid) break;
        const double f_mid = f(mid);
        if (!std::isfinite(f_mid)) return root;
        if (f_lo * f_mid <= 0.0) { hi = mid; f_hi = f_mid; }
        else { lo = mid; f_lo = f_mid; }
    }
    return 0.5 * (lo + hi);
}

inline double gravity_delta_c(const VelocityGridRefinement& stack, double omega,
    double c, double u, double gravity, const std::string& region, int subdivisions) {
    const auto points = computeRayleighEigenfunctions(stack.layers,
        stack.thicknesses, stack.halfspace, omega, c, subdivisions);
    const double i1 = computeRayleighEnergyIntegrals(points, stack.layers,
        stack.thicknesses, stack.halfspace, omega, c).I1;
    if (!std::isfinite(i1) || std::abs(i1) <= 1e-30 ||
        !std::isfinite(u) || std::abs(u) <= 1e-30)
        throw Error("numerical_failure", "Gravity correction requires finite nonzero I1 and group velocity.");
    const double k = omega / c;
    const double prefactor = c * c / (omega * omega * u * i1);
    double total = 0.0;
    for (size_t index = 0; index + 1 < points.size(); ++index) {
        const auto& left = points[index]; const auto& right = points[index + 1];
        const double dz = right.depth - left.depth;
        if (dz <= 0.0) continue;
        const double midpoint = 0.5 * (left.depth + right.depth);
        const PhysicalParameters<double>* material = &stack.halfspace;
        double top = 0.0;
        for (size_t layer = 0; layer < stack.layers.size(); ++layer) {
            if (midpoint <= top + stack.thicknesses[layer] + 1e-10) {
                material = &stack.layers[layer]; break;
            }
            top += stack.thicknesses[layer];
        }
        const bool fluid = material->c44 <= 0.0;
        if ((region == "solid" && fluid) || (region == "fluid" && !fluid)) continue;
        const double y1 = 0.5 * (left.uz.real() + right.uz.real());
        const double y3 = 0.5 * (left.ur.real() + right.ur.real());
        total += prefactor * material->rho * k * y1 * y3 * gravity * dz;
    }
    return total;
}
} // namespace detail

GravityCorrection compute_gravity_correction(const ModeSolution& solution,
    double gravity, const std::string& region, int num_sub_layers,
    double domega_relative) {
    const auto& data = Access::solution(solution);
    if (data.eft.cps_corrected)
        detail::unsupported("Use the uncorrected flat solution for the separate gravity correction.");
    if (data.wave != "Rayleigh")
        detail::unsupported("The gravity correction is applicable to Rayleigh waves only.");
    if (!detail::is_layer_cake_kind(data.model.data().kind) || data.model.data().geometry.kind != "flat")
        detail::unsupported("The adopted gravity correction requires a flat Layer-cake model.");
    detail::require(std::isfinite(gravity) && gravity >= 0.0,
        "gravity must be a finite nonnegative magnitude in km/s^2");
    detail::require(region == "all" || region == "solid" || region == "fluid",
        "region must be all, solid or fluid");
    detail::require(num_sub_layers > 0, "num_sub_layers must be positive");
    detail::require(std::isfinite(domega_relative) && domega_relative > 0.0 &&
        domega_relative < 1.0, "domega_relative must lie strictly between zero and one");
    const auto stack = detail::mesh(data.solver, 0);
    detail::require(stack.halfspace.gravity == 0.0,
        "Gravity correction requires a non-gravitating reference model.");
    for (const auto& material : stack.layers)
        detail::require(material.gravity == 0.0,
            "Gravity correction requires a non-gravitating reference model.");
    detail::ensure_mode_verified(solution);
    auto at = [&](double omega, double near) {
        const auto roots = py_searchRoots(stack.layers, stack.thicknesses,
            stack.halfspace, omega, near * 0.99, near * 1.01, 6000, "Rayleigh");
        if (roots.empty()) throw Error("numerical_failure",
            "Gravity correction could not track the root within one percent of the reference velocity.");
        const auto found = std::min_element(roots.begin(), roots.end(),
            [near](double a, double b) { return std::abs(a - near) < std::abs(b - near); });
        const double c = detail::gravity_polish_root(stack, omega, *found);
        const double u = calculateGroupVelocityFullAD(stack.layers, stack.thicknesses,
            stack.halfspace, omega, c, WaveType::Rayleigh);
        const double delta = detail::gravity_delta_c(stack, omega, c, u,
            gravity, region, num_sub_layers);
        return std::make_tuple(c, u, delta);
    };
    const double omega = 2.0 * M_PI / data.period;
    const auto centre = at(omega, data.c);
    GravityCorrection out;
    out.phase_velocity = std::get<0>(centre);
    out.group_velocity = std::get<1>(centre);
    out.delta_c = std::get<2>(centre);
    const double high = std::get<2>(at(omega * (1.0 + domega_relative), out.phase_velocity));
    const double low = std::get<2>(at(omega * (1.0 - domega_relative), out.phase_velocity));
    out.omega_delta_c_omega_derivative = (high - low) / (2.0 * domega_relative);
    const double c = out.phase_velocity, u = out.group_velocity;
    out.delta_u = (u * u / (c * c)) *
        ((2.0 * c / u - 1.0) * out.delta_c + out.omega_delta_c_omega_derivative);
    if (!std::isfinite(out.delta_c) || !std::isfinite(out.delta_u))
        throw Error("numerical_failure", "Gravity correction contains nonfinite values.");
    out.region = region;
    out.diagnostics = detail::diagnostic("gravity_kg", data.options);
    out.diagnostics.mode_verified = true;
    out.diagnostics.messages.push_back(
        "First-order correction to subtract from observations, in km/s; "
        "the reference solution and its derivatives remain unchanged.");
    out.diagnostics.messages.push_back(
        "Group correction uses a central frequency difference with relative step " +
        std::to_string(domega_relative) + "; neighboring roots are tracked within one percent in velocity.");
    for (const char* quantity : {"phase_velocity", "group_velocity", "delta_c", "delta_u",
            "omega_delta_c_omega_derivative"})
        out.diagnostics.availability[quantity] = "computed";
    detail::finish(out.diagnostics, false);
    return out;
}

} // namespace disper26::api
