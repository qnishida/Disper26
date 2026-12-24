#pragma once

#include "../core/physics.hpp"

template <typename T>
T loveHalfspaceNuSquared(const PhysicalParameters<T>& p, const T& omega, const T& cp) {
    using std::sqrt;
    const T vsh = sqrt(p.c66 / p.rho);
    const T k = omega / cp;
    // Factor the difference so a supplied c=V_SH is exactly the endpoint.
    return (p.rho / p.c44) * k * k * (vsh - cp) * (vsh + cp);
}

template <typename T>
T loveHalfspaceDecay(const T& nu_sq) {
    using std::sqrt;
    if (!(get_val(nu_sq) > 0.0))
        throw std::domain_error("Love energy integrals require a decaying half-space");
    return sqrt(nu_sq);
}

// Compute Initial Vector for SH Halfspace (Decaying Mode)
template <typename T>
Eigen::Matrix<T, 2, 1> computeInitialVectorSH(
    const PhysicalParameters<T>& halfSpace,
    const WaveVariables<T>& wave,
    const T* phaseVelocity = nullptr
) {
    using CT = typename ComplexType<T>::type;

    // nu^2 = (c66 k^2 - rho w^2) / c44
    // Condition for decay: Re(nu) > 0.
    if (!(get_val(halfSpace.rho) > 0.0) || !(get_val(halfSpace.c66) >= 0.0) ||
        !(get_val(halfSpace.c44) > 0.0)) {
        Eigen::Matrix<T, 2, 1> Y_nan;
        Y_nan.setConstant(make_nan<T>());
        return Y_nan;
    }

    CT c44_c = toComplex(halfSpace.c44);
    CT nu_sq;
    if (phaseVelocity != nullptr) {
        if (get_val(*phaseVelocity) == 0.0) {
            Eigen::Matrix<T, 2, 1> Y_nan;
            Y_nan.setConstant(make_nan<T>());
            return Y_nan;
        }
        // Factor V_SH - c as an exact cutoff/radiative guard so c >= V_SH
        // (including exact c = V_SH) returns NaN consistently across the
        // dispersion residual and mode counters, while preserving the legacy
        // complex-division rounding of nu_sq at interior trapped speeds c < V_SH.
        const T nu_sq_cutoff = loveHalfspaceNuSquared(halfSpace, wave.omega, *phaseVelocity);
        if (!(get_val(nu_sq_cutoff) > 0.0)) {
            Eigen::Matrix<T, 2, 1> Y_nan;
            Y_nan.setConstant(make_nan<T>());
            return Y_nan;
        }
        CT c66_c = toComplex(halfSpace.c66);
        CT rho_c = toComplex(halfSpace.rho);
        CT k_c   = toComplex(wave.k);
        CT w_c   = toComplex(wave.omega);
        CT num   = c66_c * k_c * k_c - rho_c * w_c * w_c;
        nu_sq = num / c44_c;
        if (!(get_val(nu_sq.real()) > 0.0)) {
            nu_sq = toComplex(nu_sq_cutoff);
        }
    } else {
        CT c66_c = toComplex(halfSpace.c66);
        CT rho_c = toComplex(halfSpace.rho);
        CT k_c   = toComplex(wave.k);
        CT w_c   = toComplex(wave.omega);
        CT num = c66_c * k_c * k_c - rho_c * w_c * w_c;
        nu_sq = num / c44_c;
    }
    CT nu = safe_complex_sqrt(nu_sq); // Polar form sqrt for AD compatibility

    // Radiative Check
    if (get_val(nu.real()) <= 1e-8) {
        // Not decaying (propagating or growing). return NaN to signal skip.
        Eigen::Matrix<T, 2, 1> Y_nan;
        Y_nan.setConstant(make_nan<T>());
        return Y_nan;
    }

    CT eta = c44_c * nu;

    // z increases upward, so the decaying halfspace solution is exp(+nu*z)
    // below its top (z<=0). T=c44*du/dz=+eta*u.

    Eigen::Matrix<T, 2, 1> Y0;
    Y0(0) = T(1.0); // u
    Y0(1) = eta.real(); // T

    return Y0;
}
