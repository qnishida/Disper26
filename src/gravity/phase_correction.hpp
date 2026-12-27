#pragma once

#include "analytical.hpp"
#include "reference.hpp"

namespace disper26::api {

GravityPhaseCorrection compute_gravity_phase_correction(const ModeSolution& solution,
    double gravity, const std::string& region) {
    const auto& data = detail::gravity_reference(solution, gravity, region);
    const double omega = 2.0 * M_PI / data.period;
    GravityPhaseCorrection out;
    out.phase_velocity = data.c;
    out.gravity = gravity;
    out.region = region;
    try {
        const auto stack = detail::gravity_stack(solution);
        out.group_velocity = data.u ? *data.u : forward_group_velocity(stack.layers,
            stack.thicknesses, stack.halfspace, omega, data.c, WaveType::Rayleigh);
        auto sensitivity = disper26::gravity::phase_sensitivity(
            {stack.layers, stack.thicknesses, stack.halfspace}, omega, data.c, out.group_velocity);
        out.layer_coefficients = std::move(sensitivity.layers);
        out.fluid_coefficient = sensitivity.fluid;
        out.solid_layers_coefficient = sensitivity.solid_layers;
        out.halfspace_coefficient = sensitivity.halfspace;
        out.solid_coefficient = sensitivity.solid_layers + sensitivity.halfspace;
        out.total_coefficient = sensitivity.total();
    } catch (const Error&) {
        throw;
    } catch (const std::invalid_argument& error) {
        throw Error("invalid_argument", error.what());
    } catch (const std::logic_error& error) {
        throw Error("numerical_failure", error.what());
    } catch (const std::runtime_error& error) {
        throw Error("numerical_failure", error.what());
    }
    const double coefficient = region == "solid" ? out.solid_coefficient :
        region == "fluid" ? out.fluid_coefficient : out.total_coefficient;
    out.delta_c = gravity * coefficient;
    if (!std::isfinite(out.solid_coefficient) || !std::isfinite(out.delta_c))
        throw Error("numerical_failure", "Nonfinite analytical gravity phase correction.");

    out.diagnostics = detail::diagnostic("gravity_phase_analytical", data.options);
    out.diagnostics.mode_verified = true;
    out.diagnostics.messages.push_back(data.u ? "Reused the saved reference group velocity." :
        "Computed the reference group velocity by AD at the saved root.");
    for (const char* quantity : {"phase_velocity", "group_velocity", "layer_coefficients",
            "fluid_coefficient", "solid_layers_coefficient", "halfspace_coefficient",
            "solid_coefficient", "total_coefficient", "delta_c"})
        out.diagnostics.availability[quantity] = "computed";
    detail::finish(out.diagnostics, false);
    return out;
}

} // namespace disper26::api
