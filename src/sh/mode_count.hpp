#pragma once

#include "propagation.hpp"
#include "../core/mode_count_types.hpp"

inline int estimateLoveBranSubsteps(
    const PhysicalParameters<double>& layerParams,
    double omega,
    double k,
    double thickness
) {
    double rho = get_val(layerParams.rho);
    double c44 = get_val(layerParams.c44);
    double c66 = get_val(layerParams.c66);
    double r_sh_sq = 0.0;
    if (c44 > 1.0e-10) {
        r_sh_sq = (rho * omega * omega - c66 * k * k) / c44;
    }

    int num_steps = 10;
    if (r_sh_sq > 0.0) {
        double nu = std::sqrt(r_sh_sq);
        double phase = std::abs(nu * thickness);
        int steps_by_phase = (phase > 0.02) ? static_cast<int>(phase / 0.02) + 1 : 1;
        int steps_by_nu = (nu < 1.0) ? static_cast<int>(10.0 / (nu + 0.1)) : 1;
        num_steps = std::max({num_steps, steps_by_phase, steps_by_nu});
    } else {
        double decay_rate = std::sqrt(std::max(0.0, -r_sh_sq));
        double decay_length = decay_rate * thickness;
        int steps_by_decay = (decay_length > 0.1) ? static_cast<int>(decay_length / 0.1) + 1 : 1;
        int steps_by_kappa = (decay_rate < 1.0) ? static_cast<int>(10.0 / (decay_rate + 0.1)) : 1;
        num_steps = std::max({num_steps, steps_by_decay, steps_by_kappa});
    }
    return std::max(1, num_steps);
}

inline BranModeCountResult calculateBranModeCountLoveSolid(
    const std::vector<PhysicalParameters<double>>& layers,
    const std::vector<double>& thicknesses,
    const PhysicalParameters<double>& halfSpaceParams,
    double omega,
    double phaseVelocity
) {
    BranModeCountResult result;
    if (layers.size() != thicknesses.size()) {
        result.nan_or_radiative = true;
        return result;
    }
    if (isLiquidLayer(halfSpaceParams)) {
        result.unsupported_liquid = true;
        return result;
    }
    for (const auto& layer : layers) {
        if (isLiquidLayer(layer)) {
            result.unsupported_liquid = true;
            return result;
        }
    }

    const double k = omega / phaseVelocity;
    WaveVariables<double> wave;
    wave.omega = omega;
    wave.k = k;
    wave.z = 0.0;
    Eigen::Matrix<double, 2, 1> Y = computeInitialVectorSH(halfSpaceParams, wave, &phaseVelocity);
    for (int i = 0; i < 2; ++i) {
        if (!std::isfinite(Y(i))) {
            result.nan_or_radiative = true;
            return result;
        }
    }

    // The SH propagator is analytic in the layer coordinate, so the endpoint
    // derivative does not need automatic differentiation.  With
    //
    //   A(z) = [[C, S/eta], [eta*S, C]],  C = cosh(nu z), S = sinh(nu z),
    //   eta = c44 nu,
    //
    // and dC/dz = nu S, dS/dz = nu C,
    //
    //   dA/dz = [[nu S, C/c44], [c44 nu^2 C, nu S]].
    //
    // Both derivative entries stay regular as nu -> 0 (nu S -> nu^2 z and
    // c44 nu^2 C -> 0), so no separate small-nu form is needed for them.  The
    // values use the same entire functions as computeLayerMatrixSH, including
    // the regular z/c44 off-diagonal limit and its z derivative 1/c44.
    // Love uses z positive upward: upward travel s has z=s and d/ds=d/dz.
    struct SHLayerCore {
        std::complex<double> nu_sq;
        std::complex<double> num;
        double c44 = 0.0;
    };
    auto make_sh_core = [](const PhysicalParameters<double>& p, double omega_in, double k_in) {
        using CT = std::complex<double>;
        SHLayerCore core;
        CT c44_c(p.c44, 0.0);
        CT c66_c(p.c66, 0.0);
        CT rho_c(p.rho, 0.0);
        CT k_c(k_in, 0.0);
        CT w_c(omega_in, 0.0);
        CT num = c66_c * k_c * k_c - rho_c * w_c * w_c;
        core.nu_sq = num / c44_c;
        core.num = num;
        core.c44 = p.c44;
        return core;
    };
    auto evaluate_endpoint = [](const SHLayerCore& core, const Eigen::Matrix<double, 2, 1>& Y0, double s) {
        using CT = std::complex<double>;
        const double z = s;
        const auto cs = disper26_math::compute_entire_cs(CT(core.nu_sq*z*z));
        const CT sinh_over_nu = z*cs.s;

        // Value matrix, matching computeLayerMatrixSH entry for entry.
        const double a00 = cs.c.real();
        const double a01 = (sinh_over_nu/core.c44).real();
        const double a10 = (core.num*sinh_over_nu).real();
        const double a11 = a00;

        // d/ds = d/dz, with the same expression at nu=0.
        const CT nu_S = core.nu_sq*sinh_over_nu;
        const double d00 = nu_S.real();
        const double d01 = cs.c.real()/core.c44;
        const double d10 = (core.num*cs.c).real();
        const double d11 = d00;

        std::pair<Eigen::Matrix<double, 2, 1>, Eigen::Matrix<double, 2, 1>> out;
        out.first(0) = a00 * Y0(0) + a01 * Y0(1);
        out.first(1) = a10 * Y0(0) + a11 * Y0(1);
        out.second(0) = d00 * Y0(0) + d01 * Y0(1);
        out.second(1) = d10 * Y0(0) + d11 * Y0(1);
        return out;
    };

    // Closed-form crossing enumeration.
    //
    // In a homogeneous SH layer the state [W, T] = [u_y, tau_yz] obeys
    // dW/ds = T/c44 and dT/ds = -c44 r^2 W with
    //
    //   r^2 = (rho omega^2 - c66 k^2) / c44 = -nu^2,
    //
    // so T'' = -r^2 T and the secular variable is a single harmonic (or a
    // single hyperbolic) in the layer.  Its zeros are therefore known in closed
    // form and do not have to be searched for on a substep mesh.
    //
    //   r^2 > 0:  T(s) = R cos(r s - phi),   R = hypot(T0, c44 r W0),
    //                                        phi = atan2(-c44 r W0, T0),
    //             zeros at s = (phi + pi/2 + m pi) / r.
    //   r^2 < 0:  T(s) = T0 cosh(kappa s) + c44 kappa W0 sinh(kappa s),
    //             one zero at s = atanh(-T0 / (c44 kappa W0)) / kappa, when that
    //             argument lies in (0, tanh(kappa d)].
    //
    // The crossing orientation is fixed by the regime rather than evaluated:
    // at a zero of T, test_value = W dT/ds = -c44 r^2 W^2. Love uses
    // contribution=sign(test_value): every oscillatory crossing contributes -1
    // and every evanescent one +1. This preserves the Love signed sequence;
    // Solid and fluid Rayleigh states use the opposite sign rule in countBranHermiteCrossings.
    // W cannot vanish where T does
    // except for the trivial solution.
    //
    // Zeros are enumerated on the half-open interval (0, d]: a zero sitting on
    // a layer interface belongs to the layer below, which is the same rule the
    // substep dedup enforced.  The dedup is still applied as a guard.
    const double half_pi = 0.5 * M_PI;
    // Range control only: an evanescent layer is walked in pieces short enough
    // that cosh(kappa ds) cannot overflow the rescaling guard.  This has
    // nothing to do with resolving crossings, so the pieces are long.
    const double max_decay_per_piece = 20.0;

    double last_crossing_depth = -std::numeric_limits<double>::infinity();
    // Cumulative height above the halfspace top; see the Rayleigh counter for
    // why the dedup must not use per-layer local depths.
    double depth_offset = 0.0;
    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {
        const PhysicalParameters<double>& layer = layers[i];
        const double thickness = thicknesses[i];
        const double c44 = layer.c44;
        const SHLayerCore core = make_sh_core(layer, omega, k);
        const double r_sq = (c44 > 1.0e-10)
            ? (layer.rho * omega * omega - layer.c66 * k * k) / c44
            : 0.0;

        int pieces = 1;
        if (r_sq < 0.0) {
            const double kappa = std::sqrt(-r_sq);
            const double decay = kappa * thickness;
            if (decay > max_decay_per_piece) {
                pieces = static_cast<int>(decay / max_decay_per_piece) + 1;
            }
        }
        const double ds = thickness / static_cast<double>(pieces);

        for (int piece = 0; piece < pieces; ++piece) {
            const double piece_base = depth_offset + piece * ds;
            const double W0 = Y(0);
            const double T0 = Y(1);

            auto emit = [&](double s_star, int contribution) {
                const double local_depth = piece_base + s_star;
                if (std::abs(local_depth - last_crossing_depth) < 1.0e-8) return;
                result.signed_count += contribution;
                last_crossing_depth = local_depth;
                BranCrossingInfo info;
                info.layer_index = i;
                info.local_depth_km = local_depth;
                info.contribution = contribution;
                info.secular = 0.0;
                const Eigen::Matrix<double, 2, 1> state = evaluate_endpoint(core, Y, s_star).first;
                info.conjugate = state(0);
                info.secular_derivative = -c44 * r_sq * state(0);
                info.test_value = info.conjugate * info.secular_derivative;
                result.crossings.push_back(info);
            };

            // A zero sitting on an interface must be reported by exactly one
            // side.  Testing the window strictly would let rounding push such a
            // zero just outside both neighbours and lose it, so the window is
            // opened by the dedup tolerance on both ends and the dedup in emit()
            // discards the duplicate.
            constexpr double window_tol = 1.0e-8;
            auto in_window = [&](double s_star) {
                return s_star > -window_tol && s_star <= ds + window_tol;
            };

            if (r_sq > 0.0) {
                const double r = std::sqrt(r_sq);
                const double phi = std::atan2(-c44 * r * W0, T0);
                // Integers m with 0 < (phi + pi/2 + m pi) / r <= ds, widened by
                // one on each side so a boundary zero is always a candidate.
                const double lower = -(phi + half_pi) / M_PI;
                const double upper = (r * ds - phi - half_pi) / M_PI;
                const long m_begin = static_cast<long>(std::floor(lower));
                const long m_end = static_cast<long>(std::floor(upper)) + 1;
                for (long m = m_begin; m <= m_end; ++m) {
                    const double s_star = (phi + half_pi + static_cast<double>(m) * M_PI) / r;
                    if (!in_window(s_star)) continue;
                    emit(s_star, -1);
                }
            } else if (r_sq < 0.0) {
                const double kappa = std::sqrt(-r_sq);
                const double denom = c44 * kappa * W0;
                if (denom != 0.0) {
                    const double ratio = -T0 / denom;
                    if (ratio >= 0.0 && ratio < 1.0) {
                        const double s_star = std::atanh(ratio) / kappa;
                        if (in_window(s_star)) emit(s_star, 1);
                    }
                }
            }
            // r_sq == 0 leaves T constant, so it has no interior zero.

            Y = evaluate_endpoint(core, Y, ds).first;
            const double max_val = std::max(std::abs(Y(0)), std::abs(Y(1)));
            if (max_val > 1.0e10) Y *= (1.0 / max_val);
        }
        depth_offset += thickness;
    }

    result.calibrated_signed_count = result.signed_count;
    if (!result.crossings.empty() && !layers.empty()) {
        const auto& last = result.crossings.back();
        // depth_offset now equals the total stack height, i.e. the free surface.
        // Subtract only entering crossings (contribution < 0); retain exiting
        // crossings (contribution > 0) in an evanescent cap over an LVZ.
        if (last.layer_index == 0 &&
            std::abs(last.local_depth_km - depth_offset) < 1.0e-6 &&
            last.contribution < 0) {
            result.calibrated_signed_count -= last.contribution;
        }
    }
    result.n_integer = std::abs(result.calibrated_signed_count);
    return result;
}
