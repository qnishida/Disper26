#pragma once

#include "core/physics.hpp"

template<typename T>
std::complex<T> ad_exp(const std::complex<T>& z) { return std::exp(z); }

// ===========================================================================
// Stable small-argument helpers for exponential/hyperbolic layer integrals.
//
// These replace naive (exp(x)-1)/x forms whose relative accuracy degrades as
// O(eps/|x|) near x=0, and provide the closed forms needed to make the
// Rayleigh ν₃≈0 (c≈Vs) layer integrals exact for every ν₃ instead of only to
// linear order.
//
// All switch thresholds are DIMENSIONLESS (a wavenumber-like quantity times
// the layer thickness h) and evaluated via get_val, so branch selection is
// identical across double / autodiff::dual / AutoDiffScalar<...> — required
// for AD backend parity (see docs/Weakform_AD_Hessian.md §13, §4.6).
// ===========================================================================

// L1 magnitude of a complex-capable AD scalar's *value*. Branch selection
// only; never differentiated.
template <typename CT>
inline double ad_cmag1(const CT& z) {
    return std::abs(get_val(z.real())) + std::abs(get_val(z.imag()));
}

// Builds a real CT constant from an existing, fully-initialized `zero`
// (typically `x - x` for some in-scope CT value `x`) by adding `value` to
// its real component only. `std::complex<T>` has no `operator+(T, double)`
// when T isn't itself `double` (no implicit double->T conversion is
// considered through the template), so this goes through T's own `+double`
// directly on the already-safe `zero.real()`/`zero.imag()` components rather
// than constructing a fresh CT from a bare double (see the note above
// ad_phi1 for why that is unsafe for Eigen::AutoDiffScalar).
template <typename CT>
inline CT ad_const(const CT& zero, double value) {
    return CT(zero.real() + value, zero.imag());
}

constexpr double AD_SINHC_TAYLOR_THRESHOLD = 1.0;
constexpr double AD_PSI_TAYLOR_THRESHOLD = 0.5;
constexpr double AD_KS_SERIES_THRESHOLD = 0.05;

// Dimensionless switch between the standard 4-mode Cramer solve and the exact
// cosh/sinhc ν₃≈0 formulation in computeRayleighLayerIntegrals_Analytical
// (both accurate to ≲1e-13 across |ν3|h ∈ [0.05, 3] — see that function).
constexpr double RAYLEIGH_NU3H_EXACT_THRESHOLD = 0.5;

// Same switch for the mirror ν₁≈0 (c≈Vp) branch. Verified independently
// (Python + mpmath + numerical quadrature, docs/Weakform_AD_Hessian.md §4.6)
// against the standard 4-mode path away from degeneracy and against
// numerical quadrature near/at degeneracy.
constexpr double RAYLEIGH_NU1H_EXACT_THRESHOLD = 0.5;

// φ₁(x) = (e^x − 1)/x = Σ_{j≥0} x^j/(j+1)!. Also ψ₀ in the ψ_m family below.
// A "constant" CT is built via `ad_const(zero, literal)` throughout this
// block, NEVER as a bare `CT(literal)`. Reason: `std::complex<T>`'s
// single-argument constructor defaults the imaginary part to `T()` — for
// `Eigen::AutoDiffScalar` (T here whenever no ComplexType<T> specialization
// exists, e.g. the fixed-width vectorized Hessian backend), `T()` runs the
// *empty* default constructor, leaving BOTH value and derivatives as
// uninitialized memory (unlike `T(0.0)`, which zeros them). `ADComplex<T>`
// (used for autodiff::dual) already zeros its imaginary part explicitly and
// would not need this, but the helpers here are generic over both complex
// wrappers, so they follow the pattern that is safe for both.
template <typename CT>
inline CT ad_phi1(const CT& x) {
    CT zero = x - x;
    if (ad_cmag1(x) < AD_PSI_TAYLOR_THRESHOLD) {
        CT sum = ad_const(zero, 1.0);
        CT xp = ad_const(zero, 1.0);
        double fact = 1.0;
        for (int j = 1; j <= 12; ++j) {
            xp = xp * x;
            fact *= double(j + 1);
            sum = sum + xp / ad_const(zero, fact);
        }
        return sum;
    }
    return (ad_exp(x) - ad_const(zero, 1.0)) / x;
}

// sinh(w)/w — even, entire. Taylor for |w| < 1, closed form otherwise.
template <typename CT>
inline CT ad_sinhc(const CT& w) {
    CT zero = w - w;
    if (ad_cmag1(w) < AD_SINHC_TAYLOR_THRESHOLD) {
        CT w2 = w * w;
        CT sum = ad_const(zero, 1.0);
        CT wp = ad_const(zero, 1.0);
        double fact = 1.0;  // (2n+1)! at n=0
        for (int n = 1; n <= 8; ++n) {
            wp = wp * w2;
            fact *= (2.0 * n) * (2.0 * n + 1.0);
            sum = sum + wp / ad_const(zero, fact);
        }
        return sum;
    }
    return ad_sinh(w) / w;
}

// (sinhc(w) − 1)/w² = Σ_{n≥0} w^{2n}/(2n+3)!. Removes the sinhc≈1 cancellation
// that a direct (ad_sinhc(w)-1)/(w*w) would hit for small w.
template <typename CT>
inline CT ad_sinhc_m1_w2(const CT& w) {
    CT zero = w - w;
    if (ad_cmag1(w) < AD_SINHC_TAYLOR_THRESHOLD) {
        CT w2 = w * w;
        CT sum = ad_const(zero, 1.0 / 6.0);
        CT wp = ad_const(zero, 1.0);
        double fact = 6.0;  // 3! at n=0
        for (int n = 1; n <= 8; ++n) {
            wp = wp * w2;
            fact *= (2.0 * n + 2.0) * (2.0 * n + 3.0);
            sum = sum + wp / ad_const(zero, fact);
        }
        return sum;
    }
    return (ad_sinhc(w) - ad_const(zero, 1.0)) / (w * w);
}

// ψ_m(x) = ∫₀¹ tᵐ e^{xt} dt for m = 0..7, all at once. Closed form via the
// stable recursion ψ_m = (e^x − m·ψ_{m−1})/x for |x| not small (no
// cancellation there: e^x and m·ψ_{m−1} are not close for |x| ≳ 0.5); Taylor
// series ψ_m(x) = Σ_j x^j/(j!(m+j+1)) for small |x|.
template <typename CT>
inline void ad_psi_chain(const CT& x, CT psi_out[8]) {
    CT zero = x - x;
    if (ad_cmag1(x) < AD_PSI_TAYLOR_THRESHOLD) {
        for (int m = 0; m <= 7; ++m) {
            CT sum = ad_const(zero, 1.0 / (m + 1.0));
            CT xp = ad_const(zero, 1.0);
            double fact = 1.0;
            for (int j = 1; j <= 12; ++j) {
                xp = xp * x;
                fact *= double(j);
                sum = sum + xp / ad_const(zero, fact * double(m + j + 1));
            }
            psi_out[m] = sum;
        }
    } else {
        CT ex = ad_exp(x);
        psi_out[0] = (ex - ad_const(zero, 1.0)) / x;
        for (int m = 1; m <= 7; ++m)
            psi_out[m] = (ex - ad_const(zero, double(m)) * psi_out[m - 1]) / x;
    }
}

// K_C(μ) = ∫₀ʰ e^{μz}cosh(ν₃z)dz,  K_S(μ) = ∫₀ʰ e^{μz}·z·sinhc(ν₃z)dz.
// Both are exact and stable for every μ, ν₃ (dimensionless x=μh, y=ν₃h), but
// each has a removable y→0 singularity that only shows up under
// differentiation, not at the value level:
//   K_C = (h/2)[φ₁(x+y)+φ₁(x−y)],  K_S = h²/(2y)·[φ₁(x+y)−φ₁(x−y)]
// nu3 = sqrt(nu3_sq) has dy/dp = h/(2·ν3)·d(nu3_sq)/dp, which is *large* as
// ν3→0 even though nu3_sq itself is perfectly smooth. K_S's own value formula
// divides by y and so is visibly singular; K_C's is not, but AD still
// differentiates φ₁(x+y) and φ₁(x−y) SEPARATELY, each carrying that same
// large dy/dp factor, and their sum's derivative only becomes O(1) via a
// subtraction of two O(dy/dp)-sized numbers — losing ~log10(dy/dp) digits.
// For small y this reads back as a genuine Hessian error localized entirely
// to derivatives w.r.t. the parameter controlling ν3 (confirmed empirically:
// with only the value-safe form below, every large weak-form-vs-trapezoid
// Hessian discrepancy near c≈Vs involved exactly that parameter).
//
// The fix is the same for both: for small y, evaluate from the convergent
// series K_C = h·Σy^{2n}/(2n)!·ψ_{2n}(x), K_S = h²·Σy^{2n}/(2n+1)!·ψ_{2n+1}(x)
// (n=0..3), built from a SINGLE ψ-chain call at x=μh only — nu3 enters solely
// through y² = (ν3 h)², computed by one multiplication (y·y), which absorbs
// the 1/(2ν3) factor cleanly (a benign multiplicative cancellation, not a
// subtractive one). This reproduces the existing linear-in-z (y→0) forms
// exactly and stays accurate to O(y⁸) in the switch band.
template <typename CT>
inline void ad_KCKS(const CT& mu, const CT& nu3, const CT& h, CT& K_C, CT& K_S) {
    CT x = mu * h;
    CT y = nu3 * h;
    CT zero = x - x;

    if (ad_cmag1(y) < AD_KS_SERIES_THRESHOLD) {
        CT psi[8];
        ad_psi_chain(x, psi);
        CT y2 = y * y;
        CT y4 = y2 * y2;
        CT y6 = y4 * y2;
        K_C = h * (psi[0]
                  + (y2 / ad_const(zero, 2.0)) * psi[2]
                  + (y4 / ad_const(zero, 24.0)) * psi[4]
                  + (y6 / ad_const(zero, 720.0)) * psi[6]);
        K_S = h * h * (psi[1]
                      + (y2 / ad_const(zero, 6.0)) * psi[3]
                      + (y4 / ad_const(zero, 120.0)) * psi[5]
                      + (y6 / ad_const(zero, 5040.0)) * psi[7]);
    } else {
        K_C = (h * ad_const(zero, 0.5)) * (ad_phi1(x + y) + ad_phi1(x - y));
        K_S = (h * h * ad_const(zero, 0.5) / y) * (ad_phi1(x + y) - ad_phi1(x - y));
    }
}

// CC=∫₀ʰcosh(ν1z)cosh(ν3z)dz, CS=∫₀ʰcosh(ν1z)·z·sinhc(ν3z)dz,
// SC=∫₀ʰz·sinhc(ν1z)·cosh(ν3z)dz, SS=∫₀ʰz·sinhc(ν1z)·z·sinhc(ν3z)dz.
// Needed when BOTH ν1 and ν3 are near their own degeneracies simultaneously
// (computeRayleighLayerIntegrals_Analytical's ν1≈0-and-ν3≈0 branch): naively
// building these from two ad_KCKS(±ν3,ν1,h) calls and dividing the
// difference by ν3 (as one would for the single-cosh/sinhc case) reintroduces
// exactly the "naked 1/ν division" that ad_KCKS's own K_S avoids internally
// via its ψ-chain series — confirmed empirically: with that division,
// dual/vector AD backends disagree (~1e-4 near c≈Vp) even though the VALUE
// (T=double, no AD) is fine.
//
// Since z·sinhc(νz) is itself a smooth, entire function of ν (no 1/ν
// anywhere — sinhc removes it by construction), a direct double power series
// in y1²=(ν1h)², y3²=(ν3h)² has no division at all and is exact wherever it
// converges. Only used where BOTH |ν1h|,|ν3h| < 0.5 (guaranteed by the
// caller's branch condition), so no large-argument fallback is needed —
// unlike ad_KCKS this is not a value/derivative-safe reformulation of an
// otherwise-exact closed form, it is the only form used.
// Verified against direct numerical quadrature to ≲1e-11 up to |y1h|,
// |y3h|=0.475 (docs/Weakform_AD_Hessian.md §4.6).
template <typename CT>
inline void ad_cross_cosh_sinhc(const CT& y1, const CT& y3, CT& CC, CT& CS, CT& SC, CT& SS) {
    CT zero = y1 - y1;
    CT y1_2 = y1 * y1, y3_2 = y3 * y3;
    CT cc = zero, cs = zero, sc = zero, ss = zero;
    CT y1p = ad_const(zero, 1.0);
    double fact2j = 1.0, fact2jp1 = 1.0;
    for (int j = 0; j <= 5; ++j) {
        CT y3p = ad_const(zero, 1.0);
        double fact2k = 1.0, fact2kp1 = 1.0;
        for (int k = 0; k <= 5; ++k) {
            CT term = y1p * y3p;
            cc = cc + term / ad_const(zero, fact2j * fact2k * double(2*j + 2*k + 1));
            cs = cs + term / ad_const(zero, fact2j * fact2kp1 * double(2*j + 2*k + 2));
            sc = sc + term / ad_const(zero, fact2jp1 * fact2k * double(2*j + 2*k + 2));
            ss = ss + term / ad_const(zero, fact2jp1 * fact2kp1 * double(2*j + 2*k + 3));
            y3p = y3p * y3_2;
            fact2k *= (2.0*k + 1.0) * (2.0*k + 2.0);
            fact2kp1 *= (2.0*k + 2.0) * (2.0*k + 3.0);
        }
        y1p = y1p * y1_2;
        fact2j *= (2.0*j + 1.0) * (2.0*j + 2.0);
        fact2jp1 *= (2.0*j + 2.0) * (2.0*j + 3.0);
    }
    CC = cc; CS = cs; SC = sc; SS = ss;
}
