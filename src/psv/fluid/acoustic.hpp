#pragma once

#include "cowling.hpp"

namespace disper26::psv::fluid {

// Match the default public root tolerance in km/s.
inline constexpr double acoustic_root_tolerance = 1.e-12;

// Empirical weight on solid horizontal motion in the residual scale only.
inline constexpr double acoustic_horizontal_weight = 0.6;

// Return the size of a contiguous, uniform, gravity-free surface ocean.
// Stiffness interpolation can introduce roundoff between identical nodes.
template<class T>
int acoustic_ocean(const std::vector<PhysicalParameters<T>>& layers) {
    if (layers.empty() || !isLiquidLayer(layers.front())) return 0;
    const double density = get_val(layers.front().rho);
    const double bulk = get_val(layers.front().c33);
    if (!(density > 0 && bulk > 0)) return 0;
    int count = 0;
    for (const auto& p : layers) {
        if (!isLiquidLayer(p)) break;
        if (get_val(p.gravity) != 0 || !same(get_val(p.rho),density,density) ||
            !same(get_val(p.c33),bulk,bulk)) return 0;
        ++count;
    }
    return count;
}

// The ppm residual can be steep even in shallow water. Refine the
// bracket before applying the shared residual gate, independently of a
// coarser GRID extrapolation tolerance or prediction window.
template<class T>
double scan_tolerance(const std::vector<PhysicalParameters<T>>& layers,
                      WaveType type, double requested) {
    if (requested > acoustic_root_tolerance && type == WaveType::Rayleigh &&
        acoustic_ocean(layers))
        return acoustic_root_tolerance;
    return requested;
}

// Optional information for a local search. A zero norm disables rescaling.
struct BedScale {
    double solid = 0.;
    bool negative_w = false, negative_traction = false;
};

// Propagate the free-surface traction ROW (0,1) down to the bed.
// Each upward fluid matrix multiplies the row on the right. Keep each
// layer's own inputs even in a uniform ocean for independent derivatives.
template<class T>
T acoustic_secular(const std::vector<PhysicalParameters<T>>& layers,
                   const std::vector<T>& heights, int count,
                   const T& omega, const T& k, const T& w, const T& traction,
                   double horizontal,
                   std::vector<double>* scales = nullptr, size_t* index = nullptr,
                   double* solid_scale = nullptr) {
    using std::sqrt;
    const T zero = make_zero_like(k);
    const T one = zero + 1.;
    const T omega2 = omega*omega;
    T a = one, b = zero;
    double depth = 0.;
    for (int j=0; j<count; ++j) {
        const T& h = heights[j];
        const T rw2 = layers[j].rho*omega2;
        const T q2 = k*k - rw2/layers[j].c33;
        const T x = q2*h*h;
        T c, s;
        if (get_val(x) > .25) {
            // Remove the growing exponential BEFORE forming the matrix.
            // Any positive common multiplier cancels in the final norm.
            const T z = sqrt(x);
            const T e = ad_exp(T(-2.*z));
            c = one + e;
            s = h*(one-e)/z;
        } else {
            // Includes propagation, the sonic limit and its derivatives.
            const auto cs = disper26_math::compute_entire_cs(toComplex(x));
            c = cs.c.real();
            s = h*cs.s.real();
        }
        const T next_b = b*c - a*rw2*s;
        const T next_a = a*c - b*q2*s/rw2;
        b = next_b;
        a = next_a;
        depth += get_val(h);
        if (count>1) {
            const double m = std::max(get_magnitude(a),get_magnitude(b));
            if (m>1.e10) {
                a = a*(1./m);
                b = b*(1./m);
            }
        }
    }
    // Only the numerator defines the root. Near a bed displacement node,
    // differentiating the tiny norm amplifies roundoff in second derivatives.
    // Record the divisor after the solid scales so even AD passes of different
    // widths use the same value in -F_p/F_c. A single pass needs no storage.
    double norm;
    if (scales && index) {
        if (*index >= scales->size()) return make_nan<T>();
        norm = (*scales)[(*index)++];
    } else {
        // Horizontal motion supplies a scale near a vertical node. The
        // fluid still couples only to normal displacement and traction.
        const double Z = get_val(layers.front().rho)*get_val(omega2)*depth;
        if (!(Z>0)) return make_nan<T>();
        const double vertical = Z*get_val(w), v = get_val(b)/Z;
        const double row2 = get_val(a)*get_val(a) + v*v;
        const double normal2 = get_val(traction)*get_val(traction) + vertical*vertical;
        // A vanished normal state cannot certify a match, even with nonzero H.
        if (!(row2>0 && normal2>0)) return make_nan<T>();
        const double h = (Z*horizontal)*acoustic_horizontal_weight;
        const double solid = sqrt(normal2 + h*h);
        if (solid_scale) *solid_scale = solid;
        norm = sqrt(row2)*solid;
    }
    if (!(norm>0) || !std::isfinite(norm)) return make_nan<T>();
    if (scales && !index) scales->push_back(norm);
    // Signed weighted mismatch in ppm. This is not a velocity error estimate.
    return 1.e6*(a*traction + b*w)/norm;
}

} // namespace disper26::psv::fluid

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
