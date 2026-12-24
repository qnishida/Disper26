#pragma once

#include <stdexcept>

#include <iostream>
#include <array>
#include <vector>
#include <complex>
#include <cmath>
#include <type_traits>
#include <algorithm>
#include <limits>
#include <Eigen/Dense>
#include <unsupported/Eigen/AutoDiff>
#include <iomanip>

// autodiff library integration (for forward and reverse mode AD)
#include <autodiff/forward/dual.hpp>
#include <autodiff/forward/dual/eigen.hpp>
#include <autodiff/reverse/var.hpp>
#include <autodiff/reverse/var/eigen.hpp>

#include "../eval_counters.hpp"

// --- AD Compatibility Layer ---
// ComplexType<T>::type maps to std::complex<T> for standard types,
// but can be specialized (e.g., HessianAD packs real+imag internally).
template<typename T> struct ComplexType { using type = std::complex<T>; };

#include "../dispersion_hyperbolic.hpp"

template<typename Z>
auto ad_exp(const Z& z) {
    using std::exp;
    return exp(z);
}

// --- Type Definitions ---
enum class WaveType {
    Rayleigh,
    Love
};

// --- Normalization Modes for Dispersion Calculation ---
enum class NormalizationMode {
    None,            // Current behavior (Stop Gradient Max-Norm) - Default
    Vertical,        // Normalize by Y(0) (Vertical) - Differentiable
    VectorNorm,      // Normalize by Sqrt(Sum(Y^2)) - Differentiable
    Provided         // Use pre-computed double scale factors (for Hessian AD)
};

// Forward declarations for scalar extraction (defined below)
inline double get_scalar_val(double x);
template <typename DerType> inline double get_scalar_val(const Eigen::AutoDiffScalar<DerType>& x);
inline double get_scalar_val(const autodiff::dual& x);
inline double get_scalar_val(const autodiff::dual2nd& x);
inline double get_scalar_val(const autodiff::var& x);

template <typename T>
struct PhysicalParameters {
    T rho;
    T c11, c13, c33, c44, c66;
    // Constant fluid-layer background gravity in km/s^2. Zero preserves the
    // acoustic branch.
    //
    // Note the explicit {0.0} rather than {}. For an AD scalar T these are not
    // the same: Eigen's AutoDiffScalar declares a user-provided empty default
    // constructor (AutoDiffScalar.h:84), so value-initialization with {} calls
    // it and leaves the value uninitialized, whereas {0.0} reaches the scalar
    // constructor, which sets the value and zeroes the derivatives.
    //
    // This matters because gravity is read only inside the fluid branches --
    // computeLayerMatrixLiquid picks an entirely different 2x2 propagator when
    // it is nonzero, and there is an optional free-surface correction keyed
    // the same way. Conversions of PhysicalParameters into an AD type must
    // initialize these gravity fields: with {} the AD group velocity of an
    // ocean model was reading whatever was on the stack: the same inputs
    // returned 1.345, 2.080 or NaN depending on
    // what had been called before. Solid models never look at these fields,
    // which is why only fluid models were affected.
    T gravity{0.0};
    T gravity_internal_scale{1.0};
    T gravity_surface_scale{0.0};
    double vs() const { return std::sqrt(get_scalar_val(c44) / get_scalar_val(rho)); }
    double vp() const { return std::sqrt(get_scalar_val(c11) / get_scalar_val(rho)); }
};

// Helper: Create Isotropic Parameters from Vs, Vp, Rho
template <typename T>
PhysicalParameters<T> createIsotropicParameters(T vs, T vp, T rho) {
    PhysicalParameters<T> p;
    p.rho = rho;
    p.c44 = rho * vs * vs;
    p.c33 = rho * vp * vp;
    p.c11 = p.c33; // Isotropic: c11=c33
    p.c13 = p.c33 - 2.0 * p.c44;
    p.c66 = p.c44;
    p.gravity = T(0.0);
    p.gravity_internal_scale = T(1.0);
    p.gravity_surface_scale = T(0.0);
    return p;
}

// Helper: Make NaN for generic type T (double or AD)
template<typename T>
T make_nan() {
    if constexpr (std::is_same_v<T, double>) {
        return std::numeric_limits<double>::quiet_NaN();
    } else {
        // Assume AD type, construct from value
        return T(std::numeric_limits<double>::quiet_NaN());
    }
}



template <typename T>
struct WaveVariables {
    T omega;
    T k; // horizontal wavenumber = omega / phase_velocity
    T z; // signed vertical increment, +H from layer bottom to top
};

// Zero-based slots in the reduced vector [Y_12, Y_13, Y_14, Y_23, Y_24].
enum ReducedIndex { I12=0, I13=1, I14=2, I23=3, I24=4 };

// --- Helper Functions ---

// Helper to create a complex number with zero imaginary part but preserving derivative size
template<typename T>
typename ComplexType<T>::type toComplex(const T& val) {
    T zero = val * 0.0;
    return typename ComplexType<T>::type(val, zero);
}

// Helper to create a constant T with the same derivative size as reference, but value 0
template<typename T>
T make_zero_like(const T& ref) {
    return ref * 0.0;
}

// Helper to get magnitude (value) for scaling
// Recursive scalar extractor
inline double get_scalar_val(double x) { return x; }

template <typename DerType>
inline double get_scalar_val(const Eigen::AutoDiffScalar<DerType>& x) {
    return get_scalar_val(x.value());
}

// Overloads for autodiff library types
inline double get_scalar_val(const autodiff::dual& x) { return autodiff::val(x); }
inline double get_scalar_val(const autodiff::dual2nd& x) { return autodiff::val(x); }
inline double get_scalar_val(const autodiff::var& x) { return autodiff::val(x); }

inline double get_magnitude(double x) { return std::abs(x); }

template<typename DerType>
inline double get_magnitude(const Eigen::AutoDiffScalar<DerType>& x) {
    return std::abs(get_scalar_val(x));
}

// Autodiff library get_magnitude overloads
inline double get_magnitude(const autodiff::dual& x) { return std::abs(autodiff::val(x)); }
inline double get_magnitude(const autodiff::dual2nd& x) { return std::abs(autodiff::val(x)); }
inline double get_magnitude(const autodiff::var& x) { return std::abs(autodiff::val(x)); }

// Helper to get raw scalar value (preserving sign)
inline double get_val(double x) { return x; }

template<typename DerType>
inline double get_val(const Eigen::AutoDiffScalar<DerType>& x) {
    return get_scalar_val(x);
}

// Autodiff library get_val overloads
inline double get_val(const autodiff::dual& x) { return autodiff::val(x); }
inline double get_val(const autodiff::dual2nd& x) { return autodiff::val(x); }
inline double get_val(const autodiff::var& x) { return autodiff::val(x); }

// ===========================================================================
// Safe complex sqrt for autodiff compatibility
// Uses polar form to avoid std::complex internal ternary operators
// This enables backward mode (autodiff::var) to work with complex numbers
// ===========================================================================

// Default: use std::sqrt for types that support it (double, Eigen::AutoDiff, dual)
template<typename T>
std::complex<T> safe_complex_sqrt(const std::complex<T>& z) {
    return std::sqrt(z);
}

// Axis-aligned shortcut for plain double, same reasoning as ad_cosh/ad_sinh
// above: the layer kernels call this three times per Rayleigh layer (the
// Christoffel discriminant, then nu1 and nu3) and in every isotropic and
// mildly anisotropic case the argument is exactly real. libm's csqrt has to
// handle the general branch cut; a real argument needs one sqrt. Signed zeros
// are propagated so the result matches csqrt bit for bit.
template<>
inline std::complex<double> safe_complex_sqrt(const std::complex<double>& z) {
    const double y = z.imag();
    if (y == 0.0) {
        const double x = z.real();
        if (x > 0.0) return std::complex<double>(std::sqrt(x), y);
        // x <= 0: sqrt(x + -+0i) = 0 -+ sqrt(-x) i  (covers x == -0.0 too)
        const double r = std::sqrt(-x);
        return std::complex<double>(0.0, std::signbit(y) ? -r : r);
    }
    return std::sqrt(z);
}

// Specialization for autodiff::var - use polar form to avoid ternary operators
template<>
inline std::complex<autodiff::var> safe_complex_sqrt(const std::complex<autodiff::var>& z) {
    using avar = autodiff::var;
    avar x = z.real();
    avar y = z.imag();

    // Handle zero case - use get_scalar_val which works with var type
    double x_val = get_scalar_val(x);
    double y_val = get_scalar_val(y);
    if (std::abs(x_val) < 1e-30 && std::abs(y_val) < 1e-30) {
        return std::complex<avar>(avar(0.0), avar(0.0));
    }

    // |z| = sqrt(x^2 + y^2)
    avar r = sqrt(x*x + y*y);

    // theta = atan2(y, x)
    avar theta = atan2(y, x);

    // sqrt(r) * (cos(theta/2) + i*sin(theta/2))
    avar half_theta = theta * 0.5;
    avar sqrt_r = sqrt(r);

    return std::complex<avar>(sqrt_r * cos(half_theta), sqrt_r * sin(half_theta));
}

// Specialization for Eigen::AutoDiffScalar - similar to var
template<typename DerType>
inline std::complex<Eigen::AutoDiffScalar<DerType>> safe_complex_sqrt(const std::complex<Eigen::AutoDiffScalar<DerType>>& z) {
    using ADS = Eigen::AutoDiffScalar<DerType>;
    ADS x = z.real();
    ADS y = z.imag();

    // Handle zero case
    if (x.value() == 0.0 && y.value() == 0.0) {
        ADS zero_res;
        zero_res.value() = 0.0;
        zero_res.derivatives() = x.derivatives();
        zero_res.derivatives().setZero();
        return std::complex<ADS>(zero_res, zero_res);
    }

    // |z| = sqrt(x^2 + y^2)
    ADS r = sqrt(x*x + y*y);

    // theta = atan2(y, x)
    // Eigen supports atan2 for AutoDiffScalar
    ADS theta = atan2(y, x);

    // sqrt(r) * (cos(theta/2) + i*sin(theta/2))
    ADS half_theta = theta * 0.5;
    ADS sqrt_r = sqrt(r);

    return std::complex<ADS>(sqrt_r * cos(half_theta), sqrt_r * sin(half_theta));
}

#include "../dispersion_entire.hpp"

// Helper to check if layer is fluid (c44 == 0)
template <typename T>
bool isLiquidLayer(const PhysicalParameters<T>& p) {
    return get_magnitude(p.c44) < 1e-10;
}

template <typename T>
bool hasLiquidLayer(const std::vector<PhysicalParameters<T>>& layers) {
    for (const auto& layer : layers) {
        if (isLiquidLayer(layer)) return true;
    }
    return false;
}

template <typename T>
int countTopLiquidLayersOrThrow(const std::vector<PhysicalParameters<T>>& layers) {
    int liquid_count = 0;
    while (liquid_count < static_cast<int>(layers.size()) && isLiquidLayer(layers[liquid_count])) {
        ++liquid_count;
    }
    for (int i = liquid_count; i < static_cast<int>(layers.size()); ++i) {
        if (isLiquidLayer(layers[i])) {
            throw std::runtime_error("Rayleigh fluid eigenfunctions support only a contiguous liquid layer stack at the model top.");
        }
    }
    return liquid_count;
}

// Eigenfunction Result Structure
template <typename T>
struct RayleighEigenfunctionPoint {
    T depth;
    std::complex<T> ur;
    std::complex<T> uz;
    std::complex<T> szz;
    std::complex<T> szr;
    // True for samples whose state obeys the fluid (acoustic) relations.
    // At the seabed two samples share the same depth — the fluid side and the
    // solid side — so consumers must use this flag, not the depth.
    bool is_fluid = false;
};

// Energy Integral Result Structure
template <typename T>
struct EnergyIntegralResult {
    T I1; // integral rho * |u|^2 dz
    T I2; // integral (Potential Energy related)
    T I3; // integral (Flux related)
    T phaseVelocity;
    T groupVelocity_Energy; // U = I3 / (c * I1)
};
