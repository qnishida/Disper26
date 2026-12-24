#pragma once

#include "../stack.hpp"

template <typename T>
struct DerivedComplexValues {
    typename ComplexType<T>::type d1, d2, d3, d4, d5, d6;
    typename ComplexType<T>::type C1, C3, S1, S3;
    typename ComplexType<T>::type eps1, eps3;
    typename ComplexType<T>::type nu1, nu3;
    typename ComplexType<T>::type nu1_sq, nu3_sq;
    bool nu1_sq_from_vieta;

    DerivedComplexValues()
        : d1(), d2(), d3(), d4(), d5(), d6(),
          C1(), C3(), S1(), S3(),
          eps1(), eps3(),
          nu1(), nu3(), nu1_sq(), nu3_sq(), nu1_sq_from_vieta(false) {}
};

// --- Matrix Calculation Logic (from Ikeda_Matsuoka_complex.cpp) ---

template <typename T>
DerivedComplexValues<T> computeDerivedValues(
    const PhysicalParameters<T>& p,
    const WaveVariables<T>& v
) {
    using CT = typename ComplexType<T>::type;

    T rho_omega2 = p.rho * v.omega * v.omega;
    T c44_k2     = p.c44 * v.k * v.k;
    T c11_k2     = p.c11 * v.k * v.k;

    T c13_plus_c44 = p.c13 + p.c44;
    T term_k_sq = v.k * v.k;

    T ref_zero = make_zero_like(p.rho);
    T val_4 = ref_zero + 4.0;
    T val_2 = ref_zero + 2.0;

    CT M1 = toComplex<T>(
          p.c44 * (rho_omega2 - c44_k2)
        + p.c33 * (rho_omega2 - c11_k2)
        + c13_plus_c44 * c13_plus_c44 * term_k_sq
    );

    CT M2 = toComplex<T>(
        (rho_omega2 - c44_k2) * (rho_omega2 - c11_k2)
    );

    // nu calculation
    CT discriminant = M1 * M1 - toComplex<T>(val_4 * p.c33 * p.c44) * M2;
    CT sqrt_discriminant = safe_complex_sqrt(discriminant);

    CT numerator1 = -M1 + sqrt_discriminant;
    CT numerator3 = -M1 - sqrt_discriminant;
    CT denominator = toComplex<T>(val_2 * p.c33 * p.c44);

    // Recover only the strongly cancellation-prone P root.  The direct-value
    // guard keeps the established c≈Vs branch unchanged even when its other
    // root happens to be small in a different layer.
    const double numerator1_mag =
        std::abs(get_val(numerator1.real())) + std::abs(get_val(numerator1.imag()));
    const double numerator3_mag =
        std::abs(get_val(numerator3.real())) + std::abs(get_val(numerator3.imag()));
    const CT direct_nu1_sq = numerator1 / denominator;
    const double direct_nu1_mag = std::sqrt(
        std::abs(get_val(direct_nu1_sq.real())) +
        std::abs(get_val(direct_nu1_sq.imag())));
    CT nu1_sq, nu3_sq;
    bool nu1_sq_from_vieta = false;
    if (direct_nu1_mag < 1e-5 &&
        numerator1_mag < 1e-4 * numerator3_mag && numerator3_mag > 1e-300) {
        CT root_product = M2 / toComplex<T>(p.c33 * p.c44);
        nu3_sq = numerator3 / denominator;
        nu1_sq = root_product / nu3_sq;
        nu1_sq_from_vieta = true;
    } else {
        nu1_sq = direct_nu1_sq;
        nu3_sq = numerator3 / denominator;
    }


    CT nu1 = safe_complex_sqrt(nu1_sq);
    CT nu3 = safe_complex_sqrt(nu3_sq);

    // epsilon calculation with c=Vp singularity handling
    auto compute_epsilon = [&](CT nu, CT nu_sq) {
        CT num = toComplex<T>((p.c13 + p.c44) * v.k) * nu;
        CT den_real_part = toComplex<T>(c11_k2 - rho_omega2);
        CT den_complex_part = toComplex<T>(p.c44) * nu_sq;
        CT denominator = den_real_part - den_complex_part;

        // Check for near-singularity (c ≈ Vp)
        // Use relative threshold: if |denominator| < eps * |numerator|
        double denom_mag = std::abs(get_val(denominator.real())) + std::abs(get_val(denominator.imag()));
        double num_mag = std::abs(get_val(num.real())) + std::abs(get_val(num.imag()));

        const double SINGULARITY_THRESHOLD = 1e-10;

        if (denom_mag < SINGULARITY_THRESHOLD * (num_mag + 1.0)) {
            // At c ≈ Vp (P-wave velocity), use limiting form
            // For isotropic media: epsilon ≈ k / nu
            CT k_c = toComplex(v.k);
            double nu_mag = std::abs(get_val(nu.real())) + std::abs(get_val(nu.imag()));
            if (nu_mag > 1e-15) {
                return k_c / nu;
            } else {
                // Both nu and denominator near zero - use finite value
                return toComplex<T>(T(1.0));
            }
        }

        return num / denominator;
    };

    CT eps1 = compute_epsilon(nu1, nu1_sq);
    CT eps3 = compute_epsilon(nu3, nu3_sq);

    DerivedComplexValues<T> res;
    // Evaluate the layer propagator over the signed increment v.z.
    disper26_math::compute_cosh_sinh(nu1 * toComplex(v.z), res.C1, res.S1);
    disper26_math::compute_cosh_sinh(nu3 * toComplex(v.z), res.C3, res.S3);

    CT c33_c = toComplex(p.c33);
    CT c13_k_c = toComplex<T>(p.c13 * v.k);

    res.d1 = c33_c * nu1 - c13_k_c * eps1;
    res.d2 = c33_c * nu3 - c13_k_c * eps3;
    res.d3 = toComplex(v.k) + nu1 * eps1;
    res.d4 = toComplex(v.k) + nu3 * eps3;
    res.d5 = nu1 * eps1 - nu3 * eps3;
    res.d6 = nu3 * eps1 - nu1 * eps3;

    res.eps1 = eps1;
    res.eps3 = eps3;
    res.nu1 = nu1;
    res.nu3 = nu3;
    res.nu1_sq = nu1_sq;
    res.nu3_sq = nu3_sq;
    res.nu1_sq_from_vieta = nu1_sq_from_vieta;

    return res;
}

// --- Half-Space Initial Vector Calculation ---

template <typename T>
Eigen::Matrix<T, 5, 1> computeInitialVector(
    const PhysicalParameters<T>& bottomParams,
    const WaveVariables<T>& waveVars, // z is irrelevant here, usually 0
    double* secular_roundoff_scale = nullptr
) {
    // For half-space, we don't multiply by a layer matrix.
    // We compute the eigenvector components corresponding to decaying modes.
    // Unnormalized half-space minors [Y_12, Y_13, Y_14, Y_23, Y_24] =
    //       [d2-d1, eps3-eps1, -c44*d5, -c33*d6, c44*(d1*d4-d2*d3)]

    DerivedComplexValues<T> v = computeDerivedValues(bottomParams, waveVars);

    // Radiative Regime Check (User's Request):
    // If Re(nu) is non-positive, the wave does not decay at infinity.
    // This region should be skipped for surface wave searching.
    if (!(get_val(v.nu1.real()) > 1e-10 && get_val(v.nu3.real()) > 1e-10)) {
        Eigen::Matrix<T, 5, 1> Y_radiative;
        Y_radiative.setConstant(make_nan<T>());
        return Y_radiative;
    }

    using CT = typename ComplexType<T>::type;

    CT val1 = v.d2 - v.d1;
    CT val2 = v.eps3 - v.eps1;
    CT val3 = -toComplex(bottomParams.c44) * v.d5;
    CT val4 = -toComplex(bottomParams.c33) * v.d6;
    CT val5 = toComplex(bottomParams.c44) * (v.d1 * v.d4 - v.d2 * v.d3);
    if (secular_roundoff_scale) {
        // Scale the cancellation in the traction determinant itself, not by
        // other minors with different units/frequency scaling. The real/imag
        // absolute sum also works for either phase rotation below.
        const CT first = v.d1 * v.d4;
        const CT second = v.d2 * v.d3;
        *secular_roundoff_scale = std::abs(get_val(bottomParams.c44)) * (
            std::abs(get_val(first.real())) + std::abs(get_val(first.imag())) +
            std::abs(get_val(second.real())) + std::abs(get_val(second.imag())));
    }

    Eigen::Matrix<T, 5, 1> Y0;
    // The vector should be real for non-attenuative media in the Delta matrix formulation?
    // Usually Dunkin's vector is real. Let's assume we take the real part or it naturally becomes real.
    // Note: The terms above involve d1, d2 etc which are complex.
    // However, for Rayleigh waves in propagative regime, they might be real or purely imaginary.
    // In the evanescent regime (half space), they are complex.
    // The plan implied "dunkin's method", where the compound matrix is real.
    // Let's store as T (real) if possible, or std::complex<T> if needed.
    // The original code used Eigen::Matrix<T, 5, 5> where T was auto-diff scalar (real-like).
    // So we likely need the real parts.

    // Logic Validation (User's Insight):
    // The initial vector Y0 (eigenvector in half-space) is physically constrained to be either
    // Purely Real or Purely Imaginary (standing wave vs evanescent).
    // Since the Dunkin Matrix B describes real-valued operations (in non-attenuative media),
    // we must ensure Y0 is real.
    // If Y0 is Purely Imaginary, we rotate it by multiplying by -1j (taking the imaginary part).

    // Sum magnitudes of Real vs Imag parts to detect phase
    double sum_real = std::abs(get_val(val1.real())) + std::abs(get_val(val2.real())) + std::abs(get_val(val3.real())) + std::abs(get_val(val4.real())) + std::abs(get_val(val5.real()));
    double sum_imag = std::abs(get_val(val1.imag())) + std::abs(get_val(val2.imag())) + std::abs(get_val(val3.imag())) + std::abs(get_val(val4.imag())) + std::abs(get_val(val5.imag()));



    if (sum_imag > sum_real) {
        // Purely imaginary -> Rotate by -i (effectively take imaginary part)
        // Y_real = Y_complex * (-i) = (i * Y_imag) * (-i) = Y_imag
        Y0(I12) = val1.imag();
        Y0(I13) = val2.imag();
        Y0(I14) = val3.imag();
        Y0(I23) = val4.imag();
        Y0(I24) = val5.imag();
    } else {
        // Purely real
        Y0(I12) = val1.real();
        Y0(I13) = val2.real();
        Y0(I14) = val3.real();
        Y0(I23) = val4.real();
        Y0(I24) = val5.real();
    }


    // --- Canonical Sign Enforcement ---
    // Ensure the vector doesn't arbitrarily flip sign as parameters change.
    // Orient the half-space vector so the mixed minor Y_12 is nonnegative.

    if (get_val(Y0(I12)) < 0) {
        Y0 = -Y0;
    }

    return Y0;
}

namespace disper26::psv {

// For the decaying halfspace, [Tzz,Tzr] = Z [w,r]. Rationalize
// (c/Vs)^2 / (1-p*s) before evaluation. The two exponential modes
// themselves are almost linearly dependent at gravity-wave speeds.
inline Two impedance(const Material& m, double k, double c) {
    const double b = m.rho*c*c/m.c44;
    if (!(b<1)) throw std::domain_error("The solid P-SV solution requires a decaying halfspace");
    const double a = m.c44/m.c33;
    const double p = std::sqrt(1-a*b), s = std::sqrt(1-b);
    const double d = (1+p*s)/(1+a*s*s);
    Two z;
    z << s*d, 2-d, 2-d, p*d;
    return (k*m.c44)*z;
}

} // namespace disper26::psv
