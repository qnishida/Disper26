#pragma once

#include <array>

// Included after the scalar extraction and complex sqrt helpers. Calls stay
// unqualified so custom complex AD types can supply their overloads by ADL.
namespace disper26_math {

namespace detail {
constexpr std::array<double, 13> make_entire_c_coeffs() {
    std::array<double, 13> cc{};
    cc[0] = 1.0;
    double fc = 1.0;
    for (int n = 1; n <= 12; ++n) {
        fc *= static_cast<double>((2 * n - 1) * (2 * n));
        cc[n] = 1.0 / fc;
    }
    return cc;
}

constexpr std::array<double, 13> make_entire_s_coeffs() {
    std::array<double, 13> ss{};
    ss[0] = 1.0;
    double fs = 1.0;
    for (int n = 1; n <= 12; ++n) {
        fs *= static_cast<double>((2 * n) * (2 * n + 1));
        ss[n] = 1.0 / fs;
    }
    return ss;
}

inline constexpr std::array<double, 13> kEntireCCoeffs = make_entire_c_coeffs();
inline constexpr std::array<double, 13> kEntireSCoeffs = make_entire_s_coeffs();
} // namespace detail

template<class Complex>
struct EntireCS {
    Complex c;       // cosh(sqrt(q))
    Complex s;       // sinh(sqrt(q))/sqrt(q)
    Complex cm1;     // cosh(sqrt(q))-1, without subtraction near zero
};

template<class Complex>
struct DefaultEntireBackend {
    static inline EntireCS<Complex> compute(const Complex& q) {
        // Preserve dynamic AD derivative sizes and initialize BOTH components.
        const Complex zero = q - q;
        auto constant = [&](double x) { return Complex(zero.real() + x, zero.imag()); };
        const Complex one = constant(1.0);
        const double magnitude = std::abs(get_val(q.real())) + std::abs(get_val(q.imag()));
        if (magnitude <= 0.25) {
            // Conservative accuracy baseline, not a speed-tuned approximation.
            // Degree 12 on |q|<=1/4 bounds the omitted value and first two
            // q-derivatives below 1e-29. Differentiate q directly, including
            // q=0: S'(0)=1/6, S''(0)=1/60, C'(0)=1/2, C''(0)=1/12.
            const auto& cc = detail::kEntireCCoeffs;
            const auto& ss = detail::kEntireSCoeffs;
            if constexpr (std::is_same_v<Complex,std::complex<double>>) {
                if (q.imag() == 0.0) {
                    // The same polynomial on real q needs no complex
                    // arithmetic. Do not apply this shortcut to AD: a zero
                    // imaginary value can still carry nonzero derivatives.
                    const double x = q.real();
                    double c_tail = cc[12], s = ss[12];
                    for (int n = 11; n >= 1; --n) {
                        c_tail = c_tail*x + cc[n];
                        s = s*x + ss[n];
                    }
                    const double cm1 = x*c_tail;
                    return {{1.0+cm1,0.0},{s*x+1.0,0.0},{cm1,0.0}};
                }
            }
            Complex c_tail = constant(cc[12]), s = constant(ss[12]);
            for (int n = 11; n >= 1; --n) {
                c_tail = c_tail*q + constant(cc[n]);
                s = s*q + constant(ss[n]);
            }
            const Complex cm1 = q*c_tail;
            s = s*q + one;
            return {one + cm1, s, cm1};
        }
        const Complex z = safe_complex_sqrt(q);
        Complex c, sinh_z;
        compute_cosh_sinh(z, c, sinh_z);
        return {c, sinh_z/z, c-one};
    }
};

// Compile-time extension point for subsequent approximation experiments.
// Unchanged scalar/AD types keep the conservative baseline above.
template<class Complex>
struct EntireBackend : DefaultEntireBackend<Complex> {};

template<class Complex>
inline EntireCS<Complex> compute_entire_cs(const Complex& q) {
    return EntireBackend<Complex>::compute(q);
}

// Match the established complex quotient on real-axis operands. With
// -fcx-limited-range, complex division evaluates (a*b)/(b*b), not a/b.
// The rounding matters to integer counts at a root; keep it without imaginary
// arithmetic. The caller falls back if intermediate overflow is nonfinite.
inline double divide_real_like_complex(double a, double b) {
    return (a*b)/(b*b);
}

// Explicitly selected by the real double Rayleigh and Love phase evaluators.
// The complex/AD backend is intentionally not specialized or redirected.
// On |q| <= 1/4, degree 8 bounds the omitted term below 6e-22 (6 orders below
// binary64 machine epsilon), and Estrin pairing halves the serial FMA depth.
inline EntireCS<double> compute_entire_cs_real(double q) {
    if (std::abs(q) <= 0.25) {
        const auto& cc = detail::kEntireCCoeffs;
        const auto& ss = detail::kEntireSCoeffs;
        const double q2 = q * q;
        const double c_odd  = ((cc[7] * q2 + cc[5]) * q2 + cc[3]) * q2 + cc[1];
        const double c_even = ((cc[8] * q2 + cc[6]) * q2 + cc[4]) * q2 + cc[2];
        const double s_odd  = ((ss[7] * q2 + ss[5]) * q2 + ss[3]) * q2 + ss[1];
        const double s_even = ((ss[8] * q2 + ss[6]) * q2 + ss[4]) * q2 + ss[2];
        const double cm1 = q * (c_odd + q * c_even);
        const double s = 1.0 + q * (s_odd + q * s_even);
        return {1.0 + cm1, s, cm1};
    }
    if (q > 0.0) {
        const double z = std::sqrt(q), c = std::cosh(z);
        return {c, divide_real_like_complex(std::sinh(z),z), c-1.0};
    }
    const double z = std::sqrt(-q), c = std::cos(z);
    return {c, divide_real_like_complex(std::sin(z),z), c-1.0};
}

} // namespace disper26_math
