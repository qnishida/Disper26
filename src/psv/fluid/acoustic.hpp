#pragma once

#include "cowling.hpp"

// Compute the 2x2 propagator for an acoustic fluid layer.
// State [w, Tzz]^T: w is upward displacement and Tzz is Lagrangian
// normal traction, positive in tension (Lagrangian pressure change = -Tzz).
// For raw (unscaled) variables.
template <typename T>
Eigen::Matrix<T, 2, 2> computeLayerMatrixLiquid(
    const PhysicalParameters<T>& p,
    const WaveVariables<T>& v
) {
    using CT = typename ComplexType<T>::type;

    CT k_c = toComplex(v.k);
    CT omega_c = toComplex(v.omega);
    CT rho_c = toComplex(p.rho);
    CT c33_c = toComplex(p.c33);  // = rho * Vp^2

    // Phase velocity
    CT c_c = omega_c / k_c;

    // P-wave velocity: alpha = sqrt(c33/rho)
    CT alpha_sq = c33_c / rho_c;

    // Squared acoustic propagation exponent: nu^2 = -k_z^2 for exp(i*k_z*z).
    CT nu_sq = k_c * k_c * (toComplex(T(1.0)) - c_c * c_c / alpha_sq);

    // With z positive upward, the zero-gravity system is
    // dw/dz   = -(nu^2 / (rho omega^2)) * Tzz
    // dTzz/dz = -rho omega^2 * w

    CT omega_sq = omega_c * omega_c;
    CT z_c = toComplex(v.z);

    T effective_gravity = p.gravity * p.gravity_internal_scale;
    if (get_magnitude(effective_gravity) > 0.0) {
        return disper26::psv::fluid::cowling_matrix(
            effective_gravity, k_c, omega_sq, rho_c, nu_sq, z_c);
    }

    const auto cs = disper26_math::compute_entire_cs(CT(nu_sq*z_c*z_c));
    const CT sinh_over_nu = z_c*cs.s;
    Eigen::Matrix<T, 2, 2> B;
    B(0, 0) = cs.c.real();
    // At nu^2=0 B01=0, while B10=-rho*omega^2*z. Keeping the
    // entire functions also preserves the nonzero parameter derivatives.
    B(0, 1) = (-nu_sq*sinh_over_nu/(rho_c*omega_sq)).real();
    B(1, 0) = (-rho_c*omega_sq*sinh_over_nu).real();
    B(1, 1) = cs.c.real();

    return B;
}

// Closed-form z-derivative generator A = B'(0) of the 2x2 acoustic fluid
// propagator B(z) = exp(A z) for [w, Tzz]^T, matching computeLayerMatrixLiquid
// in both zero-gravity and Cowling constant-gravity regimes.
inline Eigen::Matrix<double, 2, 2> computeRayleighLiquidGenerator(
    const PhysicalParameters<double>& p,
    double omega,
    double k
) {
    const double omega_sq = omega * omega;
    const double k_sq = k * k;
    const double rho_omega_sq = p.rho * omega_sq;
    const double c = omega / k;
    const double alpha_sq = p.c33 / p.rho;
    const double nu_sq = k_sq * (1.0 - (c * c) / alpha_sq);
    const double b = -nu_sq / rho_omega_sq;

    const double effective_gravity = p.gravity * p.gravity_internal_scale;
    if (std::abs(effective_gravity) > 0.0) {
        return disper26::psv::fluid::cowling_generator(
            p, effective_gravity, k_sq, omega_sq, rho_omega_sq, b);
    }
    Eigen::Matrix<double, 2, 2> A;
    A(0, 0) = 0.0;
    A(0, 1) = b;
    A(1, 0) = -rho_omega_sq;
    A(1, 1) = 0.0;
    return A;
}

template <typename T>
typename ComplexType<T>::type computeFluidHorizontalDisplacement(
    const PhysicalParameters<T>& layer,
    const typename ComplexType<T>::type& uz,
    const typename ComplexType<T>::type& tzz,
    T omega,
    T phaseVelocity
) {
    using CT = typename ComplexType<T>::type;
    T k = omega / phaseVelocity;
    T omega_sq = omega * omega;
    T effective_gravity = layer.gravity * layer.gravity_internal_scale;
    T denom = layer.rho * omega_sq;
    if (get_magnitude(denom) < 1e-30) return CT(T(0.0));
    T factor = k / denom;
    T gravity_coeff = layer.rho * effective_gravity;
    // Saito's horizontal displacement y3 = k*p'/(rho*omega^2), with
    // Eulerian pressure p' = rho*effective_gravity*w - Tzz (w = y1, Tzz = y2).
    return toComplex(factor) * (toComplex(gravity_coeff) * uz - tzz);
}
