#pragma once

#include "coupled/ocean_count.hpp"
#include <optional>

inline double eval_cubic(double a0, double a1, double a2, double a3, double t) {
    return a0 + t * (a1 + t * (a2 + t * a3));
}

inline double eval_cubic_derivative(double a1, double a2, double a3, double t) {
    return a1 + t * (2.0 * a2 + t * 3.0 * a3);
}

inline void add_unique_unit_interval_point(
    std::array<double, 4>& points,
    size_t& point_count,
    double t
) {
    constexpr double eps = 1.0e-12;
    if (t < -eps || t > 1.0 + eps) return;
    t = std::min(1.0, std::max(0.0, t));
    for (size_t i = 0; i < point_count; ++i) {
        if (std::abs(points[i] - t) < 1.0e-10) return;
    }
    points[point_count++] = t;
}

// Exact cubic Bezier convex-hull early exit on [0, 1]:
// The Hermite cubic lies inside the convex hull of its four Bernstein control
// points {y1, y1 + h*dy1/3, y2 - h*dy2/3, y2}.  When all four strictly exceed
// both the Horner rounding bound and the 1e-150 product-underflow floor with
// the same sign, v_left * v_right is strictly positive on every subinterval.
// NaN/Inf inputs make margin nonfinite and return false (safe fallback).
inline bool hermiteCubicGuaranteedSameSign(
    double y1,
    double y2,
    double dy1,
    double dy2,
    double h
) {
    if ((y1 > 0.0 && y2 > 0.0) || (y1 < 0.0 && y2 < 0.0)) {
        const double h_dy1 = h * dy1;
        const double h_dy2 = h * dy2;
        const double p1 = y1 + h_dy1 * (1.0 / 3.0);
        const double p2 = y2 - h_dy2 * (1.0 / 3.0);
        const double scale =
            std::abs(y1) + std::abs(y2) + std::abs(h_dy1) + std::abs(h_dy2);
        const double margin = std::max(
            1.0e-150, 64.0 * std::numeric_limits<double>::epsilon() * scale);
        return (y1 > margin && y2 > margin && p1 > margin && p2 > margin) ||
               (y1 < -margin && y2 < -margin && p1 < -margin && p2 < -margin);
    }
    return false;
}

template <typename ConjugateProvider>
EIGEN_DONT_INLINE int countBranHermiteCrossingsSlow(
    double y1,
    double y2,
    double dy1,
    double dy2,
    ConjugateProvider& provide_conjugate,
    double step_len,
    int layer_index,
    double local_depth_start,
    double* last_crossing_depth,
    std::vector<BranCrossingInfo>* crossings
) {
    const double h = step_len;
    const double a0 = y1;
    const double a1 = h * dy1;
    const double a2 = -h * (2.0 * dy1 + dy2) + 3.0 * (y2 - y1);
    const double a3 = h * (dy1 + dy2) - 2.0 * (y2 - y1);

    std::array<double, 4> points{0.0, 1.0, 0.0, 0.0};
    size_t point_count = 2;
    const double qa = 3.0 * a3;
    const double qb = 2.0 * a2;
    const double qc = a1;
    if (std::abs(qa) > 1.0e-30) {
        const double disc = qb * qb - 4.0 * qa * qc;
        if (disc >= 0.0) {
            const double sqrt_disc = std::sqrt(disc);
            add_unique_unit_interval_point(points, point_count, (-qb + sqrt_disc) / (2.0 * qa));
            add_unique_unit_interval_point(points, point_count, (-qb - sqrt_disc) / (2.0 * qa));
        }
    } else if (std::abs(qb) > 1.0e-30) {
        add_unique_unit_interval_point(points, point_count, -qc / qb);
    }
    if (point_count > 2) {
        std::sort(points.begin(), points.begin() + static_cast<std::ptrdiff_t>(point_count));
    }

    int signed_count = 0;
    constexpr double value_eps = 1.0e-14;
    constexpr double depth_eps = 1.0e-8;

    bool have_conjugate = false;
    double b0 = 0.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double b3 = 0.0;

    for (size_t i = 1; i < point_count; ++i) {
        const double left = points[i - 1];
        const double right = points[i];
        const double v_left = eval_cubic(a0, a1, a2, a3, left);
        const double v_right = eval_cubic(a0, a1, a2, a3, right);

        bool bracketed = (v_left == 0.0 || v_right == 0.0 || v_left * v_right <= 0.0);
        if (!bracketed) continue;

        double root = 0.5 * (left + right);
        if (std::abs(v_left) < value_eps) {
            root = left;
        } else if (std::abs(v_right) < value_eps) {
            root = right;
        } else {
            double lo = left;
            double hi = right;
            double vlo = v_left;
            for (int iter = 0; iter < 30; ++iter) {
                const double vmid = eval_cubic(a0, a1, a2, a3, root);
                const double dmid = eval_cubic_derivative(a1, a2, a3, root);
                double candidate = root;
                if (std::abs(dmid) > 1.0e-30) {
                    candidate = root - vmid / dmid;
                }
                if (candidate <= lo || candidate >= hi || !std::isfinite(candidate)) {
                    candidate = 0.5 * (lo + hi);
                }
                const double vcand = eval_cubic(a0, a1, a2, a3, candidate);
                if (std::abs(vcand) < value_eps) {
                    root = candidate;
                    break;
                }
                if (vlo * vcand <= 0.0) {
                    hi = candidate;
                } else {
                    lo = candidate;
                    vlo = vcand;
                }
                root = candidate;
            }
        }

        const double local_depth = local_depth_start + root * h;
        if (last_crossing_depth && std::abs(local_depth - *last_crossing_depth) < depth_eps) {
            continue;
        }

        if (!have_conjugate) {
            double c1 = 0.0;
            double c2 = 0.0;
            double dc1 = 0.0;
            double dc2 = 0.0;
            provide_conjugate(c1, c2, dc1, dc2);
            b0 = c1;
            b1 = h * dc1;
            b2 = -h * (2.0 * dc1 + dc2) + 3.0 * (c2 - c1);
            b3 = h * (dc1 + dc2) - 2.0 * (c2 - c1);
            have_conjugate = true;
        }

        const double yprime_t = eval_cubic_derivative(a1, a2, a3, root);
        const double conjugate = eval_cubic(b0, b1, b2, b3, root);
        const double test_value = conjugate * yprime_t;
        int contribution = 0;
        if (test_value < 0.0) contribution = 1;
        if (test_value > 0.0) contribution = -1;
        if (contribution == 0) continue;

        signed_count += contribution;
        if (last_crossing_depth) *last_crossing_depth = local_depth;
        if (crossings) {
            BranCrossingInfo info;
            info.layer_index = layer_index;
            info.local_depth_km = local_depth;
            info.contribution = contribution;
            info.secular = eval_cubic(a0, a1, a2, a3, root);
            info.secular_derivative = yprime_t / h;
            info.conjugate = conjugate;
            info.test_value = test_value;
            crossings->push_back(info);
        }
    }

    return signed_count;
}

template <typename ConjugateProvider>
inline int countBranHermiteCrossingsLazy(
    double y1,
    double y2,
    double dy1,
    double dy2,
    ConjugateProvider&& provide_conjugate,
    double step_len,
    int layer_index,
    double local_depth_start,
    double* last_crossing_depth,
    std::vector<BranCrossingInfo>* crossings
) {
    if (step_len <= 0.0 ||
        hermiteCubicGuaranteedSameSign(y1, y2, dy1, dy2, step_len)) {
        return 0;
    }
    return countBranHermiteCrossingsSlow(
        y1, y2, dy1, dy2, provide_conjugate, step_len,
        layer_index, local_depth_start, last_crossing_depth, crossings);
}

inline int countBranHermiteCrossings(
    double y1,
    double y2,
    double dy1,
    double dy2,
    double c1,
    double c2,
    double dc1,
    double dc2,
    double step_len,
    int layer_index,
    double local_depth_start,
    double* last_crossing_depth,
    std::vector<BranCrossingInfo>* crossings
) {
    return countBranHermiteCrossingsLazy(
        y1, y2, dy1, dy2,
        [&](double& out_c1, double& out_c2, double& out_dc1, double& out_dc2) {
            out_c1 = c1;
            out_c2 = c2;
            out_dc1 = dc1;
            out_dc2 = dc2;
        },
        step_len, layer_index, local_depth_start, last_crossing_depth, crossings);
}

inline int estimateRayleighBranSubsteps(
    const PhysicalParameters<double>& layerParams,
    double omega,
    double k,
    double thickness
) {
    if (!(thickness > 0.0) || !std::isfinite(thickness)) {
        return 1;
    }

    const double rho = get_val(layerParams.rho);
    const double C = get_val(layerParams.c33);
    const double L = get_val(layerParams.c44);
    const double A = get_val(layerParams.c11);
    const double F = get_val(layerParams.c13);

    // Scale substeps dimensionlessly by the dominant vertical oscillation rate
    // max(|Im(nu1)|, |Im(nu3)|) and, when both modes decay, the slower (SV-like)
    // vertical decay rate min(|Re(nu1)|, |Re(nu3)|) supplemented by a coarse
    // guard on the faster (P-like) decay rate near SV critical speeds.  When
    // disc < 0 produces complex-conjugate wavenumbers nu = kappa +/- i*q, use
    // the compound rates 2*q and 2*kappa.  This eliminates excess steps on thin
    // Romberg sublayers without over-subdividing thick evanescent caps.
    double q_eff = 0.0;
    double kappa_slow = 0.0;
    double kappa_fast = 0.0;
    bool have_vti_rates = false;

    if (rho > 1.0e-10 && C > 1.0e-10 && L > 1.0e-10) {
        const double k2 = k * k;
        const double rw2 = rho * (omega * omega);
        const double x = rw2 - L * k2;
        const double y = rw2 - A * k2;
        const double coupling = (F + L) * k;
        const double CL = C * L;
        const double m1 = L * x + C * y + coupling * coupling;
        const double m2 = x * y;
        const double disc = m1 * m1 - 4.0 * CL * m2;
        if (std::isfinite(disc) && std::isfinite(CL) && CL > 0.0) {
            const double inv2CL = 0.5 / CL;
            if (disc >= 0.0) {
                const double root = std::sqrt(disc);
                const double plus = -m1 + root;
                const double minus = -m1 - root;
                double n1 = 0.0;
                double n3 = 0.0;
                if (std::abs(plus) < std::abs(minus)) {
                    n3 = minus * inv2CL;
                    const double denom = CL * n3;
                    n1 = (denom != 0.0 && std::isfinite(denom)) ? (m2 / denom) : (plus * inv2CL);
                } else {
                    n1 = plus * inv2CL;
                    const double denom = CL * n1;
                    n3 = (denom != 0.0 && std::isfinite(denom)) ? (m2 / denom) : (minus * inv2CL);
                }
                const double q1 = (n1 < 0.0) ? std::sqrt(-n1) : 0.0;
                const double q3 = (n3 < 0.0) ? std::sqrt(-n3) : 0.0;
                const double kap1 = (n1 > 0.0) ? std::sqrt(n1) : 0.0;
                const double kap3 = (n3 > 0.0) ? std::sqrt(n3) : 0.0;
                q_eff = std::max(q1, q3);
                if (n1 > 0.0 && n3 > 0.0) {
                    kappa_slow = std::min(kap1, kap3);
                    kappa_fast = std::max(kap1, kap3);
                } else {
                    kappa_slow = 0.0;
                    kappa_fast = std::max(kap1, kap3);
                }
                have_vti_rates = std::isfinite(q_eff) &&
                                 std::isfinite(kappa_slow) &&
                                 std::isfinite(kappa_fast);
            } else {
                const double alpha = -m1 * inv2CL;
                const double beta = std::sqrt(-disc) * inv2CL;
                const double abs_n = std::hypot(alpha, beta);
                const double kappa = std::sqrt(std::max(0.0, 0.5 * (abs_n + alpha)));
                const double q = std::sqrt(std::max(0.0, 0.5 * (abs_n - alpha)));
                q_eff = 2.0 * q;
                kappa_slow = 2.0 * kappa;
                kappa_fast = 0.0;
                have_vti_rates = std::isfinite(q_eff) && std::isfinite(kappa_slow);
            }
        }
    }

    if (!have_vti_rates) {
        q_eff = 0.0;
        kappa_slow = 0.0;
        kappa_fast = 0.0;
        const double beta_v_sq = (rho > 1.0e-10) ? L / rho : 0.0;
        const double alpha_v_sq = (rho > 1.0e-10) ? C / rho : 0.0;
        if (beta_v_sq > 1.0e-10) {
            const double r_beta_sq = (omega * omega) / beta_v_sq - k * k;
            if (r_beta_sq > 0.0) q_eff = std::sqrt(r_beta_sq);
            else kappa_slow = std::sqrt(std::max(0.0, -r_beta_sq));
        }
        if (alpha_v_sq > 1.0e-10) {
            const double r_alpha_sq = (omega * omega) / alpha_v_sq - k * k;
            if (r_alpha_sq > 0.0) q_eff = std::max(q_eff, std::sqrt(r_alpha_sq));
            else kappa_fast = std::sqrt(std::max(0.0, -r_alpha_sq));
        }
    }

    constexpr double kMaxPhaseStep = 0.02;
    constexpr double kMaxSlowDecayStep = 0.1;
    constexpr double kMaxFastDecayStep = 0.5;
    const double max_steps_d = static_cast<double>(std::numeric_limits<int>::max() - 1);
    const double phase = q_eff * thickness;
    const double decay_slow = kappa_slow * thickness;
    const double decay_fast = kappa_fast * thickness;
    const int steps_by_phase = (phase > kMaxPhaseStep)
        ? static_cast<int>(std::min(phase / kMaxPhaseStep, max_steps_d)) + 1
        : 1;
    const int steps_by_slow_decay = (decay_slow > kMaxSlowDecayStep)
        ? static_cast<int>(std::min(decay_slow / kMaxSlowDecayStep, max_steps_d)) + 1
        : 1;
    const int steps_by_fast_decay = (decay_fast > kMaxFastDecayStep)
        ? static_cast<int>(std::min(decay_fast / kMaxFastDecayStep, max_steps_d)) + 1
        : 1;
    return std::max({1, steps_by_phase, steps_by_slow_decay, steps_by_fast_decay});
}

inline int estimateLiquidBranSubsteps(
    const PhysicalParameters<double>& layerParams,
    double omega,
    double k,
    double thickness
) {
    if (!(thickness > 0.0) || !std::isfinite(thickness)) {
        return 1;
    }

    const double rho = get_val(layerParams.rho);
    const double c33 = get_val(layerParams.c33);
    const double alpha_sq = (rho > 1.0e-10) ? c33 / rho : 0.0;
    double nu_sq = 0.0;
    if (alpha_sq > 1.0e-10) {
        nu_sq = k * k - (omega * omega) / alpha_sq;
    }

    double delta_sq = nu_sq;
    const double effective_gravity =
        get_val(layerParams.gravity) * get_val(layerParams.gravity_internal_scale);
    if (std::abs(effective_gravity) > 0.0 && rho > 1.0e-10 && omega != 0.0) {
        const double omega_sq = omega * omega;
        const double k_sq = k * k;
        const double rho_omega_sq = rho * omega_sq;
        const double kg = (k_sq * effective_gravity) / omega_sq;
        const double b = -nu_sq / rho_omega_sq;
        const double c = -rho_omega_sq + (k_sq * rho * effective_gravity * effective_gravity) / omega_sq;
        const double cowling_delta_sq = kg * kg + b * c;
        if (std::isfinite(cowling_delta_sq)) {
            delta_sq = cowling_delta_sq;
        }
    }

    constexpr double kMaxPhaseStep = 0.02;
    constexpr double kMaxDecayStep = 0.1;
    const double max_steps_d = static_cast<double>(std::numeric_limits<int>::max() - 1);
    if (delta_sq < 0.0) {
        const double phase = std::sqrt(-delta_sq) * thickness;
        const int steps_by_phase = (phase > kMaxPhaseStep)
            ? static_cast<int>(std::min(phase / kMaxPhaseStep, max_steps_d)) + 1
            : 1;
        return std::max(1, steps_by_phase);
    }
    const double decay = std::sqrt(std::max(0.0, delta_sq)) * thickness;
    const int steps_by_decay = (decay > kMaxDecayStep)
        ? static_cast<int>(std::min(decay / kMaxDecayStep, max_steps_d)) + 1
        : 1;
    return std::max(1, steps_by_decay);
}

inline BranModeCountResult calculateBranModeCountRayleighSolid(
    const std::vector<PhysicalParameters<double>>& layers,
    const std::vector<double>& thicknesses,
    const PhysicalParameters<double>& halfSpaceParams,
    double omega,
    double phaseVelocity
) {
    using disper26::psv::SolidPropagation;
    BranModeCountResult result;
    if (layers.size() != thicknesses.size()) {
        result.nan_or_radiative = true;
        return result;
    }
    if (isLiquidLayer(halfSpaceParams)) {
        result.unsupported_liquid = true;
        return result;
    }

    const double k = omega / phaseVelocity;
    WaveVariables<double> wave;
    wave.omega = omega;
    wave.k = k;
    wave.z = 0.0;
    double initial_secular_scale = 0.0;
    Eigen::Matrix<double, 5, 1> Y = SolidPropagation::initial(
        halfSpaceParams, wave, &initial_secular_scale);
    for (int i = 0; i < 5; ++i) {
        if (!std::isfinite(Y(i))) {
            result.nan_or_radiative = true;
            return result;
        }
    }

    // The layer propagator is the matrix exponential of a z-independent
    // generator, B(z) = exp(A z), so B(0) = I and B'(z) = A B(z).  Closed-form
    // real generators compute A directly from the layer parameters without AD,
    // and only B(dz) needs to be evaluated once per layer.
    //
    // Contract with the state last, matching the AD path: forming the needed
    // rows of D_dz = A B(dz) first and dotting with Y afterwards keeps the
    // near-zero secular component a result of the final cancellation rather
    // than an input that the generator would amplify (docs/mode_counting.md).
    const int ocean = disper26::psv::fluid::acoustic_ocean(layers);
    auto build_solid_step_propagator = [&](const PhysicalParameters<double>& layer, double dz) {
        WaveVariables<double> wave_z;
        wave_z.omega = omega;
        wave_z.k = k;
        wave_z.z = dz;
#if defined(DISPER26_EXPERIMENTAL_REAL_RAYLEIGH) && DISPER26_EXPERIMENTAL_REAL_RAYLEIGH
        return SolidPropagation::reduced<true>(layer, wave_z, ocean != 0);
#else
        return SolidPropagation::reduced(layer, wave_z, ocean != 0);
#endif
    };
    auto build_liquid_step_propagator = [&](const PhysicalParameters<double>& layer, double dz) {
        WaveVariables<double> wave_z;
        wave_z.omega = omega;
        wave_z.k = k;
        wave_z.z = dz;
        return computeLayerMatrixLiquid(layer, wave_z);
    };

    // The decaying halfspace compound vector is an eigenvector of its
    // propagator: depth only multiplies it by a positive exponential. It has
    // no depth crossings to discover by inverse-propagating a virtual layer
    // (that ill-conditioned operation can instead create spurious crossings).
    // With computeInitialVector's Y_12 >= 0 orientation, Y_24 changes from
    // positive to negative across the halfspace Rayleigh root. The halfspace
    // then contributes -1, the same signed convention as solid-layer crossings.
    // Keep this boundary contribution separate from the actual crossing log.
    result.initial_signed_count = Y(I24) < 0.0 ? -1 : 0;
    const double initial_zero_tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * initial_secular_scale;
    const bool initial_boundary_zero = std::abs(Y(I24)) <= initial_zero_tolerance;
    if (layers.empty()) {
        // Here the halfspace boundary IS the free surface: resolve numerical
        // zero on the lower-count side. Allow 64 eps of the uncancelled secular
        // terms for rounding, independent of frequency scaling. With finite
        // layers this boundary is internal: retain its exact sign so the seed
        // and any crossing entering/leaving the bottom layer cancel together.
        if (initial_boundary_zero) result.initial_signed_count = 0;
    }
    double last_crossing_depth = -std::numeric_limits<double>::infinity();
    auto exclude_exterior_initial_crossing = [&](double secular, double derivative) {
        // At an initial zero, only count the crossing on the interior side
        // consistent with the seed. A positive starting secular approaching
        // zero enters the layer when its derivative is negative, and vice
        // versa. For exact zero the seed chooses the positive starting side.
        // Mark an exterior crossing as already consumed by the existing depth
        // deduplication, without adding a fictitious event to the crossing log.
        if (initial_boundary_zero && std::abs(secular) <= initial_zero_tolerance &&
            ((result.initial_signed_count == 0 && derivative > 0.0) ||
             (result.initial_signed_count == -1 && derivative < 0.0))) {
            last_crossing_depth = 0.0;
        }
    };
    bool in_liquid_mode = false;
    // Fluid-regime share of signed_count. The solid and fluid regimes use
    // different state variables whose crossing orientations can differ, so the
    // ocean label combines per-regime signed sums instead of one global sum.
    int signed_liquid = 0;
    Eigen::Matrix<double, 2, 1> Z;

    // Track final free-surface secular value, derivative, and conjugate so an
    // exiting crossing shifted just outside z=0 by roundoff (matching Love's
    // 1e-8 km boundary tolerance) is still recognized on exact cap-over-LVZ roots.
    double surface_secular = 0.0;
    double surface_derivative = 0.0;
    double surface_conjugate = 0.0;
    bool have_surface_state = false;

    // Crossing depths are tracked as cumulative height above the halfspace top
    // so that the dedup in countBranHermiteCrossings compares positions in one
    // global coordinate; per-layer local depths would collide across layers.
    double depth_offset = 0.0;
    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {
        bool current_layer_is_liquid = isLiquidLayer(layers[i]);

        if (!in_liquid_mode && !current_layer_is_liquid) {
            int num_steps = estimateRayleighBranSubsteps(layers[i], omega, k, thicknesses[i]);
            double dz = thicknesses[i] / static_cast<double>(num_steps);
            const Eigen::Matrix<double, 5, 5> gen_layer =
                SolidPropagation::generator(layers[i], omega, k);
            const Eigen::Matrix<double, 5, 5> B_dz =
                build_solid_step_propagator(layers[i], dz);
            const Eigen::Matrix<double, 5, 1> d24 =
                (gen_layer(I24, I14) * B_dz.row(I14) +
                 gen_layer(I24, I23) * B_dz.row(I23)).transpose();
            bool have_conj_rows = false;
            Eigen::Matrix<double, 5, 1> d14;
            Eigen::Matrix<double, 5, 1> d23;
            auto ensure_conj_rows = [&]() {
                if (!have_conj_rows) {
                    d14 = (gen_layer(I14, I12) * B_dz.row(I12) +
                           gen_layer(I14, I13) * B_dz.row(I13) +
                           gen_layer(I14, I24) * B_dz.row(I24)).transpose();
                    d23 = (gen_layer(I23, I12) * B_dz.row(I12) +
                           gen_layer(I23, I13) * B_dz.row(I13) +
                           gen_layer(I23, I24) * B_dz.row(I24)).transpose();
                    have_conj_rows = true;
                }
            };

            // At z = 0, B(0) = I_5 and B'(0) = gen_layer, so step 0 starts
            // directly from Y without a z = 0 propagator build.  Subsequent
            // substeps reuse the previous top state and secular derivative,
            // computing conjugate values/derivatives lazily only on crossings.
            Eigen::Matrix<double, 5, 1> prev_Y;
            double prev_scale = 1.0;
            double dy1 = gen_layer(I24, I14) * Y(I14) + gen_layer(I24, I23) * Y(I23);
            if (i == static_cast<int>(layers.size()) - 1) {
                exclude_exterior_initial_crossing(Y(I24), dy1);
            }
            for (int step = 0; step < num_steps; ++step) {
                const Eigen::Matrix<double, 5, 1> top_val = B_dz * Y;
                const double y1 = Y(I24);
                const double y2 = top_val(I24);
                const double dy2 = d24.dot(Y);

                result.signed_count += countBranHermiteCrossingsLazy(
                    y1, y2, dy1, dy2,
                    [&](double& c1, double& c2, double& dc1, double& dc2) {
                        ensure_conj_rows();
                        c1 = -(Y(I23) + Y(I14));
                        c2 = -(top_val(I23) + top_val(I14));
                        if (step == 0) {
                            const double gen_y23 =
                                gen_layer(I23, I12) * Y(I12) +
                                gen_layer(I23, I13) * Y(I13) +
                                gen_layer(I23, I24) * Y(I24);
                            const double gen_y14 =
                                gen_layer(I14, I12) * Y(I12) +
                                gen_layer(I14, I13) * Y(I13) +
                                gen_layer(I14, I24) * Y(I24);
                            dc1 = -(gen_y23 + gen_y14);
                        } else {
                            dc1 = -((d23.dot(prev_Y) * prev_scale) +
                                    (d14.dot(prev_Y) * prev_scale));
                        }
                        dc2 = -(d23.dot(Y) + d14.dot(Y));
                    },
                    dz, i, depth_offset + step * dz,
                    &last_crossing_depth, &result.crossings);

                if (i == 0 && step == num_steps - 1) {
                    surface_secular = y2;
                    surface_derivative = dy2;
                    surface_conjugate = -(top_val(I23) + top_val(I14));
                    have_surface_state = true;
                }

                prev_Y = Y;
                Y = top_val;
                dy1 = dy2;
                prev_scale = 1.0;
                double max_val = 0.0;
                for (int m = 0; m < 5; ++m) max_val = std::max(max_val, std::abs(Y(m)));
                if (max_val > 1.0e10) {
                    prev_scale = 1.0 / max_val;
                    Y *= prev_scale;
                    dy1 *= prev_scale;
                }
            }
        } else if (!in_liquid_mode && current_layer_is_liquid) {
            if (disper26::psv::coupled::cowling_ocean(layers,halfSpaceParams)) {
                return disper26::psv::coupled::count_ocean(std::move(result),
                    {layers,thicknesses,halfSpaceParams},omega,phaseVelocity,depth_offset);
            }
            Z(0) = Y(I14);
            Z(1) = Y(I24);
            in_liquid_mode = true;
        } else if (in_liquid_mode && !current_layer_is_liquid) {
            result.unsupported_liquid = true;
            return result;
        }

        if (in_liquid_mode && current_layer_is_liquid) {
            int num_steps = estimateLiquidBranSubsteps(layers[i], omega, k, thicknesses[i]);
            double dz = thicknesses[i] / static_cast<double>(num_steps);
            const Eigen::Matrix<double, 2, 2> gen_liquid =
                computeRayleighLiquidGenerator(layers[i], omega, k);
            const Eigen::Matrix<double, 2, 2> B_liq =
                build_liquid_step_propagator(layers[i], dz);
            const Eigen::Matrix<double, 2, 2> D_liq = gen_liquid * B_liq;
            const Eigen::Matrix<double, 2, 1> d0 = D_liq.row(0).transpose();
            const Eigen::Matrix<double, 2, 1> d1 = D_liq.row(1).transpose();

            // Same z = 0 simplification and lazy conjugate evaluation as the solid loop.
            Eigen::Matrix<double, 2, 1> prev_Z;
            double prev_scale = 1.0;
            double dy1 = gen_liquid(1, 0) * Z(0) + gen_liquid(1, 1) * Z(1);
            if (i == static_cast<int>(layers.size()) - 1) {
                exclude_exterior_initial_crossing(Z(1), dy1);
            }
            for (int step = 0; step < num_steps; ++step) {
                const Eigen::Matrix<double, 2, 1> top_val = B_liq * Z;
                const double y1 = Z(1);
                const double y2 = top_val(1);
                const double dy2 = d1.dot(Z);

                int step_crossings = countBranHermiteCrossingsLazy(
                    y1, y2, dy1, dy2,
                    [&](double& c1, double& c2, double& dc1, double& dc2) {
                        c1 = Z(0);
                        c2 = top_val(0);
                        if (step == 0) {
                            dc1 = gen_liquid(0, 0) * Z(0) + gen_liquid(0, 1) * Z(1);
                        } else {
                            dc1 = d0.dot(prev_Z) * prev_scale;
                        }
                        dc2 = d0.dot(Z);
                    },
                    dz, i, depth_offset + step * dz,
                    &last_crossing_depth, &result.crossings);
                result.signed_count += step_crossings;
                signed_liquid += step_crossings;

                prev_Z = Z;
                Z = top_val;
                dy1 = dy2;
                prev_scale = 1.0;
                const double max_val = std::max(std::abs(Z(0)), std::abs(Z(1)));
                if (max_val > 1.0e10) {
                    prev_scale = 1.0 / max_val;
                    Z *= prev_scale;
                    dy1 *= prev_scale;
                }
            }
        }
        depth_offset += thicknesses[i];
    }

    constexpr double kFreeSurfaceDepthTolKm = 1.0e-6;
    constexpr double kExitingExteriorTolKm = 1.0e-8;
    bool surface_crossing = false;
    // The initial contribution already accounts for the halfspace Rayleigh
    // root, so use the same surface convention on both sides of that root.
    // Subtract a free-surface crossing only when it is an entering crossing
    // (contribution < 0 for solid Rayleigh, contribution > 0 for supercritical
    // fluid Rayleigh); retain exiting crossings in an evanescent cap over an LVZ.
    if (!result.crossings.empty() && !layers.empty()) {
        const auto& last = result.crossings.back();
        // depth_offset now equals the total stack height, i.e. the free surface.
        if (last.layer_index == 0 && std::abs(last.local_depth_km - depth_offset) < kFreeSurfaceDepthTolKm) {
            surface_crossing = true;
        }
    }
    if (in_liquid_mode) {
        // Combine per-regime signed sums: the raw cross-regime total can
        // cancel between the solid minors and the fluid [w, Tzz] state, but a
        // signed sum within each regime still cancels spurious +/- crossing
        // pairs (e.g. grazing zeros) that an unsigned tally would count.
        int s_solid = result.initial_signed_count + result.signed_count - signed_liquid;
        int s_liquid = signed_liquid;
        if (surface_crossing && result.crossings.back().contribution > 0) {
            // The free-surface crossing (layer 0) belongs to the fluid regime.
            s_liquid -= result.crossings.back().contribution;
        } else if (s_liquid == 1) {
            // An evanescent uniform ocean has at most one traction zero.
            // On a bed-localized root, upward roundoff can place that zero
            // well inside the water. Keep the raw crossings for diagnostics,
            // but use the bed equation for the lower-side endpoint convention.
            if (ocean && k*k > layers.front().rho*omega*omega/layers.front().c33 &&
                std::abs(disper26::psv::fluid::acoustic_secular(
                    layers, thicknesses, ocean, omega, k, Y(I14), Y(I24), -Y(I12))) <= 0.1) {
                // A few ulps can remain inside the cancellation noise of
                // the solid minors. Probe at the default root resolution.
                constexpr double dc = disper26::psv::fluid::acoustic_root_tolerance;
                auto f = [&](double c) {
                    return disper26::psv::coupled::rayleigh_phase_value(
                        layers, thicknesses, halfSpaceParams, omega, c);
                };
                const double cap = std::nextafter(halfSpaceParams.vs(), 0.);
                const double lo = f(std::max(.5*phaseVelocity,phaseVelocity-dc));
                const double hi = f(std::min(cap,phaseVelocity+dc));
                if (std::isfinite(lo) && std::isfinite(hi) &&
                    (lo == 0 || hi == 0 || std::signbit(lo) != std::signbit(hi)))
                    s_liquid = 0;
            }
        }
        int crossing_count = std::abs(s_solid) + std::abs(s_liquid);
        int sign = (result.initial_signed_count + result.signed_count < 0) ? -1 : 1;
        result.calibrated_signed_count = sign * crossing_count;
        result.n_integer = crossing_count;
    } else {
        result.calibrated_signed_count = result.initial_signed_count + result.signed_count;
        if (surface_crossing && result.crossings.back().contribution < 0) {
            result.calibrated_signed_count -= result.crossings.back().contribution;
        } else if (!surface_crossing && have_surface_state &&
                   std::abs(surface_derivative) > 1.0e-30 &&
                   surface_conjugate * surface_derivative < 0.0) {
            // An exiting crossing (conjugate * dy < 0 -> contribution +1)
            // sitting at z = 0 can be nudged past the free surface by substep
            // roundoff or 1-2 ULP root quantization on a steep cap-over-LVZ
            // root.  Retain it within the 1e-8 km baseline window, or -- within a
            // split-invariant cap depth gate -- when the unsubdivided dispersion
            // residual places the zero within 16*eps (~3.55e-15 relative)
            // below phaseVelocity, leaving resolved off-root probes untouched
            // and accounting honestly for any secular evaluations performed.
            const double s_ext = -surface_secular / surface_derivative;
            if (s_ext > 0.0) {
                bool retain_exiting = (s_ext < kExitingExteriorTolKm);
                if (!retain_exiting && !layers.empty()) {
                    double evanescent_cap_km = 0.0;
                    for (size_t j = 0; j < layers.size(); ++j) {
                        if (isLiquidLayer(layers[j])) break;
                        const double rho_j = layers[j].rho;
                        const double c44_j = layers[j].c44;
                        if (!(rho_j > 0.0) || !(c44_j > 0.0)) break;
                        if (!(phaseVelocity * phaseVelocity < c44_j / rho_j)) break;
                        evanescent_cap_km += thicknesses[j];
                    }
                    if (s_ext < std::min(1.0e-2, 0.05 * evanescent_cap_km)) {
                        const double f_c = disper26::psv::coupled::rayleigh_phase_value(
                            layers, thicknesses, halfSpaceParams,
                            omega, phaseVelocity);
                        if (std::isfinite(f_c) && std::abs(f_c) <= 0.1) {
                            if (f_c == 0.0 ||
                                std::signbit(f_c) != std::signbit(surface_secular)) {
                                retain_exiting = true;
                            } else {
                                constexpr double kSavedRootRelWindow =
                                    16.0 * std::numeric_limits<double>::epsilon();
                                const double c_lo =
                                    phaseVelocity * (1.0 - kSavedRootRelWindow);
                                if (c_lo > 0.0) {
                                    const double f_lo =
                                        disper26::psv::coupled::rayleigh_phase_value(
                                            layers, thicknesses, halfSpaceParams,
                                            omega, c_lo);
                                    retain_exiting =
                                        std::isfinite(f_lo) &&
                                        (f_lo == 0.0 ||
                                         std::signbit(f_lo) !=
                                             std::signbit(surface_secular));
                                }
                            }
                        }
                    }
                }
                if (retain_exiting) {
                    result.calibrated_signed_count += 1;
                }
            }
        }
        result.n_integer = std::abs(result.calibrated_signed_count);
    }
    return result;
}

namespace disper26::psv::coupled {

inline int rayleigh_mode_count(const Layers& layers, const std::vector<double>& h,
                               const Material& hs, double w, double c) {
    return checked_mode_count(calculateBranModeCountRayleighSolid(layers,h,hs,w,c));
}

// Certify a single coupled mode using independent off-root evaluations.
// Shrink the interval near neighbouring modes and the trapped-wave cap.
inline std::optional<int> coupled_mode_index(const Stack& m,
                                             double w,double c) {
    auto count=[&](double v) {
        return rayleigh_mode_count(m.layers,m.h,m.hs,w,v);
    };
    auto secular=[&](double v) {
        return rayleigh_phase_value(m.layers,m.h,m.hs,w,v);
    };
    for (double dc=std::min(1.e-5*c,.5*(m.hs.vs()-c));
         dc>64*std::numeric_limits<double>::epsilon()*c;dc*=.5) {
        const int lo=count(c-dc), hi=count(c+dc);
        const double a=secular(c-dc), b=secular(c+dc);
        if (lo>=0 && hi==lo+1 && std::isfinite(a) && std::isfinite(b) &&
            std::signbit(a)!=std::signbit(b)) return lo;
    }
    return std::nullopt;
}

} // namespace disper26::psv::coupled
