#pragma once

// Included by api_impl.hpp after the immutable model and solution helpers.
namespace disper26 { namespace api {
namespace detail {

// Layer-cake material axes are A,C,F,L,N,rho, including the halfspace.
// Use the same scales as the forward transform (also for water and the
// experimental policy). The nonlinear basis map is evaluated afterwards
// at the original spherical material values.
inline void pull_back_layer_materials(const ModeSolution& s, DerivativeResult& result) {
    const auto& data = Access::solution(s);
    if (!is_layer_cake_kind(data.model.data().kind) || data.model.data().geometry.kind == "flat") return;
    const auto source = parameter_materials(data.model);
    const auto flat = parameter_materials(data.solver);
    const size_t n = 6 * source.size();
    std::vector<double> scale(n);
    for (size_t i = 0; i < source.size(); ++i) {
        std::fill_n(scale.begin() + 6*i, 5, flat[i].C / source[i].C);
        scale[6*i+5] = flat[i].rho / source[i].rho;
    }
    for (auto& entry : result.gradients)
        for (size_t i = 0; i < n; ++i) entry.second[i] *= scale[i];
    if (!result.hessian.empty())
        for (size_t j = 0; j < n; ++j)
            for (size_t i = 0; i < n; ++i)
                result.hessian[j*n+i] *= scale[i] * scale[j];
}

inline ModeSolution uncorrected_solution(const ModeSolution& solution) {
    if (!solution.eft().cps_corrected) return solution;
    auto data = Access::solution(solution);
    data.eft.cps_corrected = false;
    data.eft.correction_factor = 1.0;
    return Access::solution(std::move(data));
}

// An isolated interface displacement changes flat depth, both adjacent
// midpoint radii and, at the last interface, the halfspace's top radius.
inline void pull_back_layer_interfaces(const ModeSolution& s, const Options& options,
                                       std::vector<double>& jumps) {
    const auto& d = s.model().data();
    if (d.geometry.kind == "flat" || jumps.empty()) return;
    Options material = options;
    material.method = "standard";
    material.strict = false;
    const auto g = compute_kernels(uncorrected_solution(s), "stiffness",
                                   {"phase_velocity"}, material).gradients.at("phase_velocity");
    const auto& eft = s.eft();
    const auto ps = parameter_materials(s.model());
    const double R = eft.planet_radius;
    double depth = 0;
    for (size_t i = 0; i < ps.size(); ++i) {
        const bool halfspace = i == d.materials.size();
        const double top = R - depth;
        if (!halfspace) {
            depth += d.thicknesses[i];
            jumps[i] *= R / (R - depth);
        }
        const auto& p = ps[i];
        const auto* v = g.data() + 6*i;
        const double elastic = p.A*v[0] + p.C*v[1] + p.F*v[2] + p.L*v[3] + p.N*v[4];
        const double motion = -(eft.p*elastic + eft.q*p.rho*v[5]) /
                              (halfspace ? top : top + (R-depth));
        if (i > 0) jumps[i-1] += motion;
        if (!halfspace) jumps[i] += motion;
    }
}

// Output mapping only. Never use a corrected speed as a dispersion root.
struct CpsScaling {
    double a, b, factor, first, second;
    CpsScaling(const SolutionData& data, double c)
        : a((data.wave == "Love" ? 1.5 : 0.5) / data.eft.planet_radius),
          b(std::pow(a * data.period / (2*M_PI), 2)),
          factor(std::sqrt(1.0 + b*c*c)), first(1.0 / (factor*factor*factor)),
          second(-3.0*b*c*first / (factor*factor)) {}
};

// A phase-only solution can still be queried for a group kernel. Evaluate
// U on the saved, accepted prefix without launching another mode search.
inline double flat_group_speed(const SolutionData& data) {
    if (data.u) return *data.u;
    const int last = data.model.data().kind == "grid" ? data.diagnostics.accepted_level : 0;
    std::vector<double> values;
    for (int level = 0; level <= last; ++level) {
        const auto stack = mesh(data.solver, level);
        values.push_back(calculateGroupVelocityFullAD(stack.layers, stack.thicknesses,
            stack.halfspace, 2*M_PI/data.period, data.roots.at(level), parseWaveType(data.wave)));
    }
    return last == 0 ? values.front() : neville_extrapolation(values).first;
}

inline void correct_derivatives(const ModeSolution& solution, DerivativeResult& result) {
    const auto& data = Access::solution(solution);
    if (!data.eft.cps_corrected || !result.gradients.count("phase_velocity")) return;
    const CpsScaling f(data, data.c);
    auto& g = result.gradients.at("phase_velocity");
    if (result.gradients.count("group_velocity")) {
        auto& u = result.gradients.at("group_velocity");
        const double mixed = f.b*data.c*flat_group_speed(data) / f.factor;
        for (size_t i = 0; i < g.size(); ++i) u[i] = f.factor*u[i] + mixed*g[i];
    }
    if (!result.hessian.empty()) {
        for (size_t j = 0; j < g.size(); ++j)
            for (size_t i = 0; i < g.size(); ++i) {
                auto& h = result.hessian[j*g.size()+i];
                h = f.first*h + f.second*g[i]*g[j];
            }
    }
    for (auto& x : g) x *= f.first;
    result.diagnostics.messages.push_back("CPS output correction applied. Refinement diagnostics refer to flat quantities.");
}

inline void correct_interface_row(const ModeSolution& solution, const Options& options,
                                  int index, DerivativeResult& row) {
    if (!solution.eft().cps_corrected) return;
    const auto flat = uncorrected_solution(solution);
    Options opts = options;
    opts.method = "standard";
    opts.strict = false;
    const auto depth = compute_interface_kernels(flat, opts).gradients.at("phase_velocity");
    if (flat.model().data().geometry.kind != "flat") opts.method = "ad";
    auto g = compute_kernels(flat, row.basis, {"phase_velocity"}, opts).gradients.at("phase_velocity");
    g.insert(g.end(), depth.begin(), depth.end());
    const CpsScaling f(Access::solution(flat), flat.phase_velocity());
    for (size_t j = 0; j < g.size(); ++j)
        row.hessian[j] = f.first*row.hessian[j] + f.second*depth.at(index)*g[j];
}
} // namespace detail

ModeSolution apply_cps_spherical_correction(const ModeSolution& solution) {
    auto data = Access::solution(solution);
    detail::require(data.eft.policy == "spherical_cps", "CPS correction requires spherical_cps provenance");
    detail::require(!data.eft.cps_corrected, "CPS spherical correction was already applied");
    data.eft.cps_corrected = true;
    data.eft.correction_factor = detail::CpsScaling(data, data.c).factor;
    if (std::isfinite(data.c) && !std::isfinite(data.eft.correction_factor))
        throw Error("numerical_failure", "Nonfinite CPS correction factor");
    data.diagnostics.messages.push_back("CPS output correction applied. Roots and convergence diagnostics remain flat.");
    return Access::solution(std::move(data));
}

DispersionCurve apply_cps_spherical_correction(const DispersionCurve& curve) {
    detail::require(!curve.periods.empty() && curve.periods.size() == curve.solutions.size(),
                    "Expected one solution per period");
    DispersionCurve out;
    out.periods = curve.periods;
    for (const auto& s : curve.solutions) out.solutions.push_back(apply_cps_spherical_correction(s));
    return out;
}
}} // namespace disper26::api
