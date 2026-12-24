#pragma once

#include "halfspace.hpp"

// SH state [W,T] = [u_y,c44*du_y/dz], with z positive upward.
// A(v.z) advances this state by the signed upward coordinate increment v.z.
template <typename T>
Eigen::Matrix<T, 2, 2> computeLayerMatrixSH(
    const PhysicalParameters<T>& p,
    const WaveVariables<T>& v
) {
    using CT = typename ComplexType<T>::type;

    // VTI SH propagation obeys d^2 u / dz^2 = nu^2 u, with
    // nu^2 = (c66 k^2 - rho omega^2) / c44 = -k_z^2.

    CT c44_c = toComplex(p.c44);
    CT c66_c = toComplex(p.c66);
    CT rho_c = toComplex(p.rho);
    CT k_c   = toComplex(v.k);
    CT w_c   = toComplex(v.omega);

    CT num = c66_c * k_c * k_c - rho_c * w_c * w_c;
    CT nu_sq = num / c44_c;
    const CT z = toComplex(v.z);
    const auto cs = disper26_math::compute_entire_cs(CT(nu_sq*z*z));
    const CT sinh_over_nu = z*cs.s;
    Eigen::Matrix<T, 2, 2> A;
    A(0, 0) = cs.c.real();
    // sinh(nu*z)/(c44*nu) -> z/c44, including its AD derivatives.
    A(0, 1) = (sinh_over_nu/c44_c).real();
    A(1, 0) = (num*sinh_over_nu).real();
    A(1, 1) = cs.c.real();

    return A;
}

// The finite-layer series uses the signed propagation distance, while the
// choice of representation depends only on the dimensionless squared argument.
template <typename T>
bool loveSmallStep(const T& nu_sq, const T& dz) {
    return std::abs(get_val(nu_sq) * get_val(dz) * get_val(dz)) <= 0.25;
}

// Love Wave Logic Implementation
// intermediateStates: physical [u_y,c44*du_y/dz] at each boundary (z upward,
// bottom-up order). The return vector stores -T at index I24 for the surface residual.
//   states[0] = halfspace initial, states[1] = after bottom layer, ..., states[N] = surface.
template <typename T>
Eigen::Matrix<T, 5, 1> calculateLoveDispersion(
     const std::vector<PhysicalParameters<T>>& layers,
     const std::vector<T>& thicknesses,
     const PhysicalParameters<T>& halfSpace,
     T omega,
     T phaseVelocity,
     NormalizationMode normMode = NormalizationMode::None,
     std::vector<double>* sFactors = nullptr,
     size_t* sIdx = nullptr,
     std::vector<Eigen::Matrix<T, 2, 1>>* intermediateStates = nullptr
) {
    ++disper26_stats::dispersion_evals_total;
    if constexpr (std::is_same_v<T, double>) ++disper26_stats::dispersion_evals_double;

    T k = omega / phaseVelocity;

    WaveVariables<T> wave;
    wave.omega = omega;
    wave.k = k;
    wave.z = make_zero_like(omega);

    // 1. Initial Vector (Half Space)
    // Y [2x1] = [Displacement, Stress]^T
    Eigen::Matrix<T, 2, 1> Y = computeInitialVectorSH(halfSpace, wave, &phaseVelocity);

    // Check for radiative failure (NaN)
    if (std::isnan(get_magnitude(Y(0)))) {
         Eigen::Matrix<T, 5, 1> Y_nan;
         Y_nan.setConstant(make_nan<T>());
         return Y_nan;
    }

    if (intermediateStates) {
        intermediateStates->clear();
        intermediateStates->push_back(Y);  // halfspace initial
    }

    // 2. Propagate Upward
    for (int i = layers.size() - 1; i >= 0; --i) {
        wave.z = thicknesses[i]; // Positive upward coordinate increment
        Eigen::Matrix<T, 2, 2> A = computeLayerMatrixSH(layers[i], wave);
        Y = A * Y;

        // --- Scaling / Normalization ---
        if (sFactors) {
            double scale = 1.0;
            if (normMode == NormalizationMode::Provided && sIdx) {
                if (*sIdx < sFactors->size()) scale = (*sFactors)[(*sIdx)++];
            } else {
                double m = get_magnitude(Y(0)) + get_magnitude(Y(1));
                if (m > 1e-20) scale = 1.0 / m;
                if (!sIdx) sFactors->push_back(scale);
            }
            Y = Y * T(scale);
        } else if (normMode == NormalizationMode::VectorNorm) {
            using std::sqrt;
            T norm = sqrt(Y(0)*Y(0) + Y(1)*Y(1));
            if (get_magnitude(norm) > 1e-20) Y = Y / norm;
        } else if (normMode == NormalizationMode::Vertical) {
            T val = Y(0);
            if (get_magnitude(val) > 1e-20) Y = Y / val;
        } else {
            // NormalizationMode::None: overflow guard only
            double max_val = 0.0;
            for(int m=0; m<2; ++m) {
                double v = get_magnitude(Y(m));
                if(v > max_val) max_val = v;
            }
            const double THRESHOLD = 1e10;
            if (max_val > THRESHOLD) Y = Y * T(1.0 / max_val);
        }

        if (intermediateStates) {
            intermediateStates->push_back(Y);  // state after passing through layer i
        }
    }

    // 3. Map to 5x1 Vector Result
    // Constraint is Stress = 0 at surface.
    // Index I24 holds the secular residual for both wave types. Its value is
    // Y_24 for a solid Rayleigh free surface and -T at the Love free surface.
    // This reflection is only for the root residual, never intermediateStates.

    Eigen::Matrix<T, 5, 1> Y_full;
    Y_full.setZero();

    Y_full(I12) = Y(0); // Displacement (u_y)
    Y_full(I24) = -Y(1); // Historical Love secular residual, -T_surface

    return Y_full;
}

// Real-valued double Love phase residual evaluator (-T_surface).
// Avoids std::complex<double> and polar complex square roots while preserving
// the halfspace decay threshold, overflow rescaling guard, and eval counters.
// Disable implicit contraction so (c66 * k) * k - (rho * omega) * omega matches the
// non-contracted real-axis subtraction of computeLayerMatrixSH and make_sh_core
// even when Python bindings are compiled with -march=native.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
EIGEN_DONT_INLINE inline double calculateLovePhaseValueRealDouble(
    const std::vector<PhysicalParameters<double>>& layers,
    const std::vector<double>& thicknesses,
    const PhysicalParameters<double>& halfSpace,
    double omega,
    double phaseVelocity
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    ++disper26_stats::dispersion_evals_total;
    ++disper26_stats::dispersion_evals_double;

    if (!(halfSpace.rho > 0.0) || !(halfSpace.c66 >= 0.0) || !(halfSpace.c44 > 0.0) ||
        phaseVelocity == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double k = omega / phaseVelocity;

    // Factor V_SH - c via loveHalfspaceNuSquared as an exact cutoff guard so
    // c >= V_SH returns NaN even under FMA contraction, while matching the
    // real-axis rounding of computeInitialVectorSH and computeLayerMatrixSH
    // at trapped speeds c < V_SH.
    const double nu_sq_cutoff = loveHalfspaceNuSquared(halfSpace, omega, phaseVelocity);
    if (!(nu_sq_cutoff > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double num_hs = (halfSpace.c66 * k) * k - (halfSpace.rho * omega) * omega;
    double nu_sq_hs = disper26_math::divide_real_like_complex(num_hs, halfSpace.c44);
    if (!(nu_sq_hs > 0.0)) {
        nu_sq_hs = nu_sq_cutoff;
    }
    const double nu_hs = std::sqrt(nu_sq_hs);
    if (!(nu_hs > 1e-8)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double y0 = 1.0;
    double y1 = halfSpace.c44 * nu_hs;

    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {
        const auto& p = layers[i];
        const double z = thicknesses[i];
        const double num = (p.c66 * k) * k - (p.rho * omega) * omega;
        const double nu_sq = disper26_math::divide_real_like_complex(num, p.c44);
        const double q = (nu_sq * z) * z;
        const auto cs = disper26_math::compute_entire_cs_real(q);
        const double sinh_over_nu = z * cs.s;
        const double a01 = disper26_math::divide_real_like_complex(sinh_over_nu, p.c44);
        const double a10 = num * sinh_over_nu;

        // Match the SH matrix-vector product on each target. The second
        // product is fused on FMA builds and rounded separately otherwise.
        // This distinction matters when the surface traction nearly cancels.
#ifdef FP_FAST_FMA
        const double next_y0 = std::fma(a01, y1, cs.c * y0);
        const double next_y1 = std::fma(cs.c, y1, a10 * y0);
#else
        const double next_y0 = cs.c * y0 + a01 * y1;
        const double next_y1 = a10 * y0 + cs.c * y1;
#endif

        double max_val = 0.0;
        const double abs0 = std::abs(next_y0);
        const double abs1 = std::abs(next_y1);
        if (abs0 > max_val) max_val = abs0;
        if (abs1 > max_val) max_val = abs1;
        constexpr double THRESHOLD = 1e10;
        if (max_val > THRESHOLD) {
            const double scale = 1.0 / max_val;
            y0 = next_y0 * scale;
            y1 = next_y1 * scale;
        } else {
            y0 = next_y0;
            y1 = next_y1;
        }
    }

    return -y1;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
