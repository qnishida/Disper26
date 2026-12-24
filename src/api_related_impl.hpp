#pragma once

// Included by api_impl.hpp after its shared model, solution and trace helpers.
namespace disper26 { namespace api {
namespace detail {
inline int related_level(const ModeSolution& solution) {
    return solution.model().data().kind == "grid"
        ? std::max(0, solution.diagnostics().accepted_level) : 0;
}

inline Diagnostics related_diagnostic(const ModeSolution& solution,
    const std::string& method, const Options& options, int level) {
    auto out = diagnostic(method, options);
    if (solution.model().data().kind == "grid") {
        out.accepted_level = level;
        out.generated_level = level;
        out.messages.push_back("Evaluated on the refined GRID mesh at level " +
            std::to_string(level) + " using its own root; wavefields and energy "
            "integrals are not extrapolated.");
    }
    return out;
}

inline void related_require_method(const Options& options,
    const std::string& allowed) {
    check_options(options);
    if (options.method != "standard" && options.method != allowed)
        unsupported("This operation supports method='standard' or '" + allowed + "'.");
}

inline bool related_has_fluid(const VelocityGridRefinement& stack) {
    return hasLiquidLayer(stack.layers) || isLiquidLayer(stack.halfspace);
}
} // namespace detail

Eigenfunctions compute_eigenfunctions(const ModeSolution& solution, int num_sub_layers) {
    detail::require(num_sub_layers > 0, "num_sub_layers must be positive");
    const auto& data = Access::solution(solution);
    const int level = detail::related_level(solution);
    const auto stack = detail::mesh(data.solver, level);
    const double root = detail::trace_roots(solution, level).at(level);
    const double omega = 2.0 * M_PI / data.period;
    Eigenfunctions out;
    out.diagnostics = detail::related_diagnostic(
        solution, "eigenfunctions", data.options, level);
    if (data.wave == "Love") {
        if (detail::related_has_fluid(stack))
            detail::unsupported("Love eigenfunctions require solid materials.");
        const auto points = computeLoveEigenfunctions(stack.layers,
            stack.thicknesses, stack.halfspace, omega, root, num_sub_layers);
        for (const auto& point : points) {
            out.depth.push_back(point.depth);
            out.components["uy"].push_back(point.uy);
            out.components["tyz"].push_back(point.tyz);
            out.is_fluid.push_back(false);
        }
    } else {
        const auto points = computeRayleighEigenfunctions(stack.layers,
            stack.thicknesses, stack.halfspace, omega, root, num_sub_layers);
        for (const auto& point : points) {
            out.depth.push_back(point.depth);
            out.components["ur"].push_back(point.ur);
            out.components["uz"].push_back(point.uz);
            out.components["szz"].push_back(point.szz);
            out.components["szr"].push_back(point.szr);
            out.is_fluid.push_back(point.is_fluid);
        }
    }
    for (const auto& entry : out.components) {
        for (const auto& value : entry.second)
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                throw Error("numerical_failure", "Eigenfunctions contain nonfinite values.");
        out.diagnostics.availability[entry.first] = "computed";
    }
    detail::finish(out.diagnostics, false);
    return out;
}

EnergyIntegrals compute_energy_integrals(const ModeSolution& solution,
    const Options& options) {
    detail::related_require_method(options, "energy");
    const auto& data = Access::solution(solution);
    const int level = detail::related_level(solution);
    const auto stack = detail::mesh(data.solver, level);
    const double root = detail::trace_roots(solution, level).at(level);
    const double omega = 2.0 * M_PI / data.period;
    const bool fluid = detail::related_has_fluid(stack);
    std::size_t top_fluid = 0;
    while (top_fluid < stack.layers.size() && isLiquidLayer(stack.layers[top_fluid])) ++top_fluid;
    const bool fluid_top_only = !isLiquidLayer(stack.halfspace) &&
        std::none_of(stack.layers.begin() + top_fluid, stack.layers.end(),
            [](const PhysicalParameters<double>& p) { return isLiquidLayer(p); });
    const bool analytical = options.integration == "analytical" ||
        (options.integration == "auto" && fluid_top_only);
    if (options.integration != "auto" && options.integration != "analytical" &&
        options.integration != "trapezoidal")
        throw Error("invalid_argument", "integration must be auto, analytical or trapezoidal");
    EnergyIntegralResult<double> integral{};
    auto copy_integrals = [&](const EnergyIntegralResult<double>& result) {
        // Analytical results leave groupVelocity_Energy unset; copy only the
        // defined integrals and form the group velocity below.
        integral.I1 = result.I1; integral.I2 = result.I2; integral.I3 = result.I3;
    };
    if (data.wave == "Love") {
        if (fluid) detail::unsupported("Love energy integrals require solid materials.");
        const auto points = computeLoveEigenfunctions(stack.layers,
            stack.thicknesses, stack.halfspace, omega, root, options.num_sub_layers);
        if (analytical)
            copy_integrals(computeLoveEnergyIntegrals_Analytical(points, stack.layers,
                stack.thicknesses, stack.halfspace, omega, root));
        else
            copy_integrals(computeLoveEnergyIntegrals(points, omega, root, stack.layers,
                stack.thicknesses, stack.halfspace));
    } else if (analytical && disper26::psv::coupled::cowling_ocean(stack.layers,stack.halfspace)) {
        const disper26::psv::Stack ocean(stack.layers,stack.thicknesses,stack.halfspace);
        if (disper26::psv::coupled::gravity_range(stack.layers,stack.halfspace,omega,root))
            copy_integrals(disper26::psv::coupled::gravity_energy(ocean,omega,root));
        else
            copy_integrals(disper26::psv::coupled::oscillatory_energy(
                ocean,omega,root,computeRayleighLayerIntegrals_Analytical<double>));
    } else if (analytical) {
        // Bound k * dz by pi even when a slow mode needs more intervals
        // than the public eigenfunction sampler returns.
        const double max_solid_step = M_PI * root / omega;
        if (!(max_solid_step > 0.0 && std::isfinite(max_solid_step)))
            throw Error("numerical_failure", "Invalid Rayleigh energy integration step.");
        try {
            if (fluid) {
                // Propagate and integrate on the same mesh, retaining both
                // states at each fluid interface.
                const auto mesh = buildAdaptiveRayleighVirtualLayers(stack.layers,
                    stack.thicknesses, omega, 1, rayleigh_energy_max_splits, max_solid_step);
                const auto states = propagateRayleighEigenstates<double>(mesh.layers,
                    mesh.thicknesses, stack.halfspace, omega, root, 1, false);
                const auto energy = computeRayleighEnergyIntegrals_Analytical<double>(states,
                    mesh.layers, mesh.thicknesses, stack.halfspace, omega, root, false);
                integral.I1 = energy.I1; integral.I2 = energy.I2; integral.I3 = energy.I3;
            } else {
                const int samples = std::min(options.num_sub_layers, rayleigh_max_virtual_splits);
                const auto points = computeRayleighEigenfunctions(stack.layers,
                    stack.thicknesses, stack.halfspace, omega, root, samples,
                    rayleigh_energy_max_splits, max_solid_step);
                copy_integrals(computeRayleighEnergyIntegrals_Analytical(points, stack.layers,
                    stack.thicknesses, stack.halfspace, omega, root));
            }
        } catch (const std::length_error& error) {
            throw Error("numerical_failure", error.what());
        }
    } else {
        const auto points = computeRayleighEigenfunctions(stack.layers,
            stack.thicknesses, stack.halfspace, omega, root, options.num_sub_layers);
        copy_integrals(computeRayleighEnergyIntegrals(points, stack.layers,
            stack.thicknesses, stack.halfspace, omega, root));
    }
    EnergyIntegrals out;
    out.I1 = integral.I1; out.I2 = integral.I2; out.I3 = integral.I3;
    out.phase_velocity = root;
    out.group_velocity = integral.I3 / (root * integral.I1);
    if (data.eft.cps_corrected) {
        const double factor = detail::CpsScaling(data, root).factor;
        out.phase_velocity /= factor;
        out.group_velocity *= factor;
    }
    out.diagnostics = detail::related_diagnostic(solution,
        analytical ? "analytical" : "trapezoidal", options, level);
    if (!std::isfinite(out.I1) || !std::isfinite(out.I2) ||
        !std::isfinite(out.I3) || !std::isfinite(out.group_velocity))
        throw Error("numerical_failure", "Energy integrals contain nonfinite values.");
    for (const char* quantity : {"I1", "I2", "I3", "phase_velocity", "group_velocity"})
        out.diagnostics.availability[quantity] = "computed";
    detail::finish(out.diagnostics, options.strict);
    return out;
}

FrequencyCurvature compute_frequency_curvature(const ModeSolution& solution,
    const Options& options) {
    detail::related_require_method(options, "ad");
    detail::ensure_mode_verified(solution);
    const auto& data = Access::solution(solution);
    const auto type = parseWaveType(data.wave);
    FrequencyCurvature out;
    out.diagnostics = detail::diagnostic("ad", options);
    out.diagnostics.mode_verified = true;
    const double omega = 2.0 * M_PI / data.period;
    if (detail::is_layer_cake_kind(data.model.data().kind)) {
        const auto stack = detail::mesh(data.solver, 0);
        const auto result = compute_frequency_curvature_ad_level(stack.layers,
            stack.thicknesses, stack.halfspace, omega, data.c, type);
        out.phase_velocity = data.c;
        out.group_velocity = result.group_velocity;
        out.group_velocity_omega_derivative = result.group_velocity_omega_derivative;
        out.wavenumber_omega_second_derivative =
            -result.group_velocity_omega_derivative /
            (result.group_velocity * result.group_velocity);
    } else {
        const auto roots = detail::trace_roots(solution, options.max_steps);
        auto refiner = [&](int level) { return detail::mesh(data.solver, level); };
        auto find_root = [&](const VelocityGridRefinement&, double, double,
                             const std::vector<double>& history) {
            return roots.at(history.size());
        };
        auto residual = [type](const VelocityGridRefinement& stack, double w, double c) {
            return std::abs(calculateDispersionPhaseValueDouble(stack.layers,
                stack.thicknesses, stack.halfspace, w, c, type));
        };
        auto curvature = [type](const VelocityGridRefinement& stack, double w, double c) {
            return compute_frequency_curvature_ad_level(stack.layers,
                stack.thicknesses, stack.halfspace, w, c, type);
        };
        const auto result = compute_frequency_curvature_with_romberg_core(refiner,
            data.period, data.c, find_root, residual, curvature, options.max_steps);
        if (result.status != FrequencyCurvatureStatus::Ok)
            throw Error("numerical_failure", result.status == FrequencyCurvatureStatus::UnsafeRoot
                ? "Frequency curvature encountered an unsafe root."
                : "Frequency curvature encountered an unsafe derivative.");
        out.phase_velocity = result.phase_velocity;
        out.group_velocity = result.group_velocity;
        out.group_velocity_omega_derivative = result.group_velocity_omega_derivative;
        out.wavenumber_omega_second_derivative = result.wavenumber_omega_second_derivative;
        out.diagnostics.accepted_level = result.accepted_level;
        out.diagnostics.generated_level = static_cast<int>(roots.size()) - 1;
        out.diagnostics.messages.push_back(
            "Curvature uses its own Romberg stopping rule with the solution's shared roots; "
            "its returned phase velocity can differ from the original solution.");
        // The existing curvature engine reports a step estimate, not a derivative
        // convergence test. A small phase step is not derivative convergence.
        out.diagnostics.messages.push_back("Derivative extrapolation absolute step: " +
            std::to_string(result.group_velocity_omega_derivative_error));
    }
    if (data.eft.cps_corrected) {
        // k_s^2 = k_f^2 + a^2. This calculation has its own accepted c and U.
        const detail::CpsScaling f(data, out.phase_velocity);
        out.phase_velocity /= f.factor;
        const double k = omega / out.phase_velocity;
        const double u = out.group_velocity;
        out.wavenumber_omega_second_derivative =
            out.wavenumber_omega_second_derivative/f.factor + f.a*f.a/(k*k*k*u*u);
        out.group_velocity *= f.factor;
        out.group_velocity_omega_derivative =
            -out.group_velocity*out.group_velocity*out.wavenumber_omega_second_derivative;
    }
    if (!std::isfinite(out.phase_velocity) || !std::isfinite(out.group_velocity) ||
        !std::isfinite(out.group_velocity_omega_derivative) ||
        !std::isfinite(out.wavenumber_omega_second_derivative))
        throw Error("numerical_failure", "Frequency curvature contains nonfinite values.");
    for (const char* quantity : {"phase_velocity", "group_velocity",
            "group_velocity_omega_derivative", "wavenumber_omega_second_derivative"})
        out.diagnostics.availability[quantity] = "computed";
    detail::finish(out.diagnostics, options.strict);
    return out;
}

Model earth_flattening_transformation(const Model& model) {
    return earth_flattening_transformation(model, {});
}

Model earth_flattening_transformation(const Model& model, const std::string& wave) {
    ModelData out = model.data();
    detail::require(!out.flattened, "The model has already been earth-flattened.");
    detail::require(out.geometry.kind != "flat",
        "EFT requires a spherical model with an explicit flattening policy.");
    out.eft = resolve_eft(out.geometry, wave);
    detail::require(std::isfinite(out.eft.flattening_exponent),
        "Specify wave or a fixed flattening_exponent for EFT");
    out.eft.flattened = true;
    const auto policy = make_grid_refinement_policy(out.geometry.kind,
        out.geometry.planet_radius, out.eft.flattening_exponent);
    const bool experimental = policy.kind == GridRefinementPolicyKind::SphericalExperimentalDensity;
    std::vector<PhysicalParameters<double>> materials;
    for (const auto& material : out.materials) materials.push_back(detail::unpack(material));
    std::vector<PhysicalParameters<double>> transformed;
    if (out.kind == "grid") {
        auto result = experimental
            ? py_earthFlatteningGridExperimentalDensity(out.depths, materials,
                out.discontinuities, policy.planet_radius, policy.flattening_exponent)
            : py_earthFlatteningGrid(out.depths, materials, out.discontinuities,
                policy.planet_radius, policy.flattening_exponent);
        out.depths = std::get<0>(result);
        transformed = std::get<1>(result);
        out.halfspace = detail::pack(transformed.back());
    } else {
        double bottom_depth = 0.0;
        for (double thickness : out.thicknesses) bottom_depth += thickness;
        detail::require(bottom_depth < policy.planet_radius,
            "The halfspace top must lie above the planet center.");
        auto result = experimental
            ? py_earthFlatteningLayersExperimentalDensity(materials, out.thicknesses,
                policy.planet_radius, policy.flattening_exponent)
            : py_earthFlatteningLayers(materials, out.thicknesses,
                policy.planet_radius, policy.flattening_exponent);
        transformed = std::get<0>(result);
        out.thicknesses = std::get<1>(result);
        // A homogeneous halfspace is scaled at its top, rather than extending
        // a spherical halfspace through the planet center.
        const auto halfspace = detail::unpack(out.halfspace);
        out.halfspace = detail::pack(experimental
            ? applyEarthFlatteningScaleExperimentalDensity(halfspace,
                policy.planet_radius - bottom_depth, policy.planet_radius,
                policy.flattening_exponent)
            : applyEarthFlatteningScaleBA97(halfspace,
                policy.planet_radius - bottom_depth, policy.planet_radius,
                policy.flattening_exponent));
    }
    out.materials.clear();
    for (const auto& material : transformed) out.materials.push_back(detail::pack(material));
    out.flattening_policy = out.geometry.kind;
    out.geometry.flattening_exponent = policy.flattening_exponent;
    out.geometry.kind = "flat";
    out.flattened = true;
    for (const auto& material : out.materials) detail::check_material(material);
    detail::check_material(out.halfspace);
    return Access::model(std::move(out));
}

Model apply_mineos_physical_dispersion(const Model& reference_model,
    const std::vector<double>& qkappa, const std::vector<double>& qmu,
    double reference_period, double period) {
    ModelData out = reference_model.data();
    detail::require(!out.q_period.has_value(),
        "Q dispersion requires the uncorrected reference model, not a previously corrected model.");
    detail::require(std::isfinite(reference_period) && reference_period > 0.0 &&
        std::isfinite(period) && period > 0.0, "Reference and target periods must be positive and finite.");
    const size_t expected = out.materials.size() + (detail::is_layer_cake_kind(out.kind) ? 1 : 0);
    detail::require(qkappa.size() == expected && qmu.size() == expected,
        "Q arrays must contain one value per material, including the halfspace "
        "(the final node for GRID, one extra entry for Layer-cake).");
    for (size_t index = 0; index < expected; ++index)
        detail::require(std::isfinite(qkappa[index]) && std::isfinite(qmu[index]),
            "Q values must be finite; nonpositive values retain the Mineos inverse-Q convention.");
    for (size_t index = 0; index < out.materials.size(); ++index)
        out.materials[index] = detail::pack(py_applyMineosPhysicalDispersion(
            detail::unpack(out.materials[index]), qkappa[index], qmu[index],
            reference_period, period));
    if (detail::is_layer_cake_kind(out.kind))
        out.halfspace = detail::pack(py_applyMineosPhysicalDispersion(
            detail::unpack(out.halfspace), qkappa.back(), qmu.back(), reference_period, period));
    else
        out.halfspace = out.materials.back();
    // Recompute eta where Q changes the elastic ratios. At a persistent
    // 0/0 node the supplied eta still represents the corrected stiffness.
    for(size_t i=0;i<out.velocity_eta.size();++i) {
        const auto& p=i<out.materials.size()?out.materials[i]:out.halfspace;
        const auto& old=i<out.materials.size()?reference_model.data().materials[i]:reference_model.data().halfspace;
        if(p.A==old.A && p.L==old.L && p.F==old.F) continue;
        if(p.A!=2*p.L) out.velocity_eta[i]=p.F/(p.A-2*p.L);
        else if(p.F!=0 || old.A!=2*old.L || old.F!=0)
            out.velocity_eta[i]=missing_value;
    }
    out.q_period = period;
    out.q_reference_period = reference_period;
    for (const auto& material : out.materials) detail::check_material(material);
    detail::check_material(out.halfspace);
    auto corrected = Access::model(std::move(out));
    if (corrected.data().interpolation == "velocity")
        (void)detail::velocities(corrected);
    return corrected;
}

}} // namespace disper26::api
