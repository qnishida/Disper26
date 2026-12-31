#ifndef DISPER26_CPP
#define DISPER26_CPP

#include "psv/coupled/energy.hpp"
#include "psv/mode_count.hpp"
#include "sh/mode_count.hpp"

// Love Wave Eigenfunction Result Structure
template <typename T>
struct LoveEigenfunctionPoint {
    T depth;            // Stored depth d=-z, positive downward
    std::complex<T> uy;  // Anti-plane displacement
    std::complex<T> tyz; // c44*du_y/dz, z positive upward
};

// Compute Love Eigenfunctions (Upward Integration)
template <typename T>
std::vector<LoveEigenfunctionPoint<T>> computeLoveEigenfunctions(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity,
    int numSubLayers = 10
) {
    using CT = std::complex<T>;
    std::vector<LoveEigenfunctionPoint<T>> results;
    if (numSubLayers < 1) numSubLayers = 1;
    
    T k = omega / phaseVelocity;
    const T zero = make_zero_like(omega);
    // A scalar assignment to std::complex<T> default-constructs its imaginary
    // part. For an AD scalar both the value and the derivatives need a zero.
    const CT unit_displacement(zero + 1.0, zero);

    CT c44_c = toComplex(halfSpaceParams.c44);
    CT c66_c = toComplex(halfSpaceParams.c66);
    CT rho_c = toComplex(halfSpaceParams.rho);
    CT k_c   = toComplex(k);
    CT w_c   = toComplex(omega);
    CT nu = safe_complex_sqrt((c66_c * k_c * k_c - rho_c * w_c * w_c) / c44_c);
    if (get_val(nu.real()) < 0) nu = -nu;

    // Boundary states are stored in surface-to-bottom order:
    // boundary[0] = surface, boundary[N] = top of the halfspace.
    const int nLayers = static_cast<int>(layers.size());
    std::vector<Eigen::Matrix<CT, 2, 1>> boundary(nLayers + 1);
    boundary[nLayers](0) = unit_displacement;
    boundary[nLayers](1) = c44_c * nu;

    auto complex_magnitude = [](const CT& value) {
        return std::hypot(
            get_magnitude(value.real()), get_magnitude(value.imag()));
    };
    using State = Eigen::Matrix<CT, 2, 1>;
    auto scaled_upward = [](const State& bottom, const T& eta, const T& argument) -> State {
        const T th = tanh(argument);
        const T a = th / eta, b = eta * th;
        return {bottom(0) + toComplex(a) * bottom(1),
                toComplex(b) * bottom(0) + bottom(1)};
    };
    // Stable upward pass. In an evanescent layer divide the transfer by
    // cosh(nu*h), as in DISPER80 LOVMRX; only the state ratio is needed for
    // matching the physical downward solution.
    for (int i = nLayers - 1; i >= 0; --i) {
        const auto& p = layers[i];
        T h = thicknesses[i];
        T nu_sq = (p.c66 * k * k - p.rho * omega * omega) / p.c44;
        // Coefficients are forced into concrete T before toComplex: an
        // AutoDiffScalar expression yields std::complex<expression>, which will
        // not multiply with std::complex<T>.
        Eigen::Matrix<CT, 2, 1> next;
        if (get_val(nu_sq) > 0.0 && !loveSmallStep(nu_sq, h)) {
            const T nu_r = sqrt(nu_sq);
            const T eta = p.c44 * nu_r;
            next = scaled_upward(boundary[i + 1], eta, nu_r * h);
        } else {
            const auto a = computeLayerMatrixSH(p, WaveVariables<T>{omega, k, h});
            const auto& bottom = boundary[i + 1];
            next(0) = toComplex(a(0,0)) * bottom(0) + toComplex(a(0,1)) * bottom(1);
            next(1) = toComplex(a(1,0)) * bottom(0) + toComplex(a(1,1)) * bottom(1);
        }
        const double magnitude = std::max(
            complex_magnitude(next(0)), complex_magnitude(next(1)));
        if (!(magnitude > 0.0) || !std::isfinite(magnitude)) {
            throw std::runtime_error("Love upward boundary state became non-finite");
        }
        const T scale(magnitude);
        boundary[i](0) = next(0) / scale;
        boundary[i](1) = next(1) / scale;
    }

    // Downward pass A(-delta_depth) from the surface boundary condition.
    // Stored depths increase downward while the SH coordinate increases upward.
    // Below the surface cap reset traction at physical boundaries using
    // the upward ratio to suppress excitation of the growing solution.
    Eigen::Matrix<CT, 2, 1> state;
    state(0) = unit_displacement;
    state(1) = CT(zero, zero);
    T currentDepth = T(0.0);
    results.push_back({currentDepth, state(0), state(1)});

    bool in_surface_cap = true;
    for (int i = 0; i < nLayers; ++i) {
        const auto& p = layers[i];
        T thickness = thicknesses[i];
        T nu_sq = (p.c66 * k * k - p.rho * omega * omega) / p.c44;
        in_surface_cap = in_surface_cap && get_val(nu_sq) >= 0.0;
        int adaptive_sub_layers = numSubLayers;
        const double argument = std::sqrt(std::max(0.0, get_val(nu_sq))) * get_val(thickness);
        if (!(argument <= 40.0 * 4096))
            throw std::runtime_error("Love eigenfunction exceeded the adaptive sublayer limit at layer " +
                                     std::to_string(i));
        adaptive_sub_layers = std::max(adaptive_sub_layers, static_cast<int>(std::ceil(argument / 40.0)));
        const T dz = thickness / T(adaptive_sub_layers);

        // A relative roundoff error in downward marching grows as exp(2*nu*h).
        // Where it can dominate the decaying solution, sample from the known
        // bottom impedance and match its amplitude once at the top.
        const double u_top = get_val(state(0).real()), tau_top = get_val(state(1).real());
        const bool decreasing = (u_top > 0.0 && tau_top > 0.0) || (u_top < 0.0 && tau_top < 0.0);
        const bool from_bottom = decreasing && argument > 0.5;
        T nu_r, eta, denominator;
        CT amplitude;
        Eigen::Matrix<T,2,2> step;
        if (from_bottom) {
            nu_r = sqrt(nu_sq);
            eta = p.c44 * nu_r;
            const T x = nu_r * thickness;
            const State top = scaled_upward(boundary[i + 1], eta, x);
            const int component = complex_magnitude(top(0)) >= complex_magnitude(top(1)) ? 0 : 1;
            amplitude = state(component) / top(component);
            denominator = 1.0 + exp(-2.0 * x);
        } else {
            step = computeLayerMatrixSH(p, WaveVariables<T>{omega, k, -dz});
        }
        for (int j = 1; j <= adaptive_sub_layers; ++j) {
            if (from_bottom) {
                const T remaining = nu_r * dz * (adaptive_sub_layers - j);
                const T ratio = exp(-nu_r * dz * j) * (1.0 + exp(-2.0 * remaining)) / denominator;
                const State local = scaled_upward(boundary[i + 1], eta, remaining);
                const CT scale = amplitude * toComplex(ratio);
                state(0) = scale * local(0);
                state(1) = scale * local(1);
            } else {
                State next;
                next(0) = toComplex(step(0,0)) * state(0) + toComplex(step(0,1)) * state(1);
                next(1) = toComplex(step(1,0)) * state(0) + toComplex(step(1,1)) * state(1);
                state = next;
            }
            currentDepth += dz;
            // Within a split evanescent cap the downward solution is stable.
            // Replacing its traction by the upward ratio would amplify the
            // root's rounding error before we reach the propagating layer.
            if (j == adaptive_sub_layers && !in_surface_cap) {
                const CT u_match = boundary[i + 1](0);
                if (complex_magnitude(u_match) > 1e-20) {
                    state(1) = boundary[i + 1](1) / u_match * state(0);
                }
            }
            if (!std::isfinite(complex_magnitude(state(0))) ||
                !std::isfinite(complex_magnitude(state(1)))) {
                throw std::runtime_error(
                    "Love downward eigenfunction became non-finite at layer " +
                    std::to_string(i));
            }
            // The internal T now has the public tyz sign; no output reflection.
            results.push_back({currentDepth, state(0), state(1)});
        }
    }
    
    return results;
}

// Compute Love Energy Integrals
template <typename T>
EnergyIntegralResult<T> computeLoveEnergyIntegrals(
    const std::vector<LoveEigenfunctionPoint<T>>& eigenfunctions,
    T omega,
    T phaseVelocity,
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams
) {
    EnergyIntegralResult<T> res; res.I1 = T(0.0); res.I2 = T(0.0); res.I3 = T(0.0); res.phaseVelocity = phaseVelocity;
    if (eigenfunctions.size() < 2) return res;
    T k = omega / phaseVelocity; T k_sq = k * k;

    for (size_t i = 0; i < eigenfunctions.size() - 1; ++i) {
        const auto& p1 = eigenfunctions[i]; const auto& p2 = eigenfunctions[i+1];
        T dz = p2.depth - p1.depth; T z_mid = (p1.depth + p2.depth) * 0.5;
        PhysicalParameters<T> p = halfSpaceParams; T dep = 0.0;
        for(size_t l=0; l<layers.size(); ++l) { if(z_mid < dep+thicknesses[l]) { p=layers[l]; break; } dep+=thicknesses[l]; }
        auto integrands = [&](const LoveEigenfunctionPoint<T>& pt) {
            T uy = pt.uy.real(); T tyz = pt.tyz.real();
            T i1 = p.rho * uy * uy;
            T i2 = (tyz*tyz/p.c44) + k_sq * p.c66 * uy*uy;
            T i3 = p.c66 * uy * uy;
            return std::vector<T>{i1, i2, i3};
        };
        auto v1 = integrands(p1); auto v2 = integrands(p2);
        res.I1 += (v1[0] + v2[0]) * 0.5 * dz; res.I2 += (v1[1] + v2[1]) * 0.5 * dz; res.I3 += (v1[2] + v2[2]) * 0.5 * dz;
    }
    
    // Half-space (Analytic)
    T L = halfSpaceParams.c44; T N = halfSpaceParams.c66; T rho = halfSpaceParams.rho;
    const T nu = loveHalfspaceDecay(loveHalfspaceNuSquared(halfSpaceParams, omega, phaseVelocity));
    const T u0 = eigenfunctions.back().uy.real();
    const T u2 = u0 * u0 / (2.0 * nu);
    const T du2 = 0.5 * nu * u0 * u0;
    res.I1 += rho * u2;
    res.I2 += L * du2 + k_sq * N * u2;
    res.I3 += N * u2;

    // get_magnitude, not std::abs: the latter has no AutoDiffScalar overload.
    if (get_magnitude(res.I1) > 1e-20) res.groupVelocity_Energy = res.I3 / (phaseVelocity * res.I1);
    return res;
}

// Wrapper to dispatch based on WaveType
template <typename T>
Eigen::Matrix<T, 5, 1> calculateDispersionFunction(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity,
    WaveType type = WaveType::Rayleigh,
    NormalizationMode normMode = NormalizationMode::None,
    Eigen::Matrix<T, 5, 1>* seabedState = nullptr,
    std::vector<double>* sFactors = nullptr,
    size_t* sIdx = nullptr
) {
    if (type == WaveType::Rayleigh) {
        return calculateRayleighDispersion(layers, thicknesses, halfSpaceParams, omega, phaseVelocity, normMode, seabedState, sFactors, sIdx);
    } else {
        return calculateLoveDispersion(layers, thicknesses, halfSpaceParams, omega, phaseVelocity, normMode, sFactors, sIdx);
    }
}

inline double calculateDispersionPhaseValueDouble(
    const std::vector<PhysicalParameters<double>>& layers,
    const std::vector<double>& thicknesses,
    const PhysicalParameters<double>& halfSpaceParams,
    double omega,
    double phaseVelocity,
    WaveType type
) {
    if (type == WaveType::Love) {
        return calculateLovePhaseValueRealDouble(
            layers, thicknesses, halfSpaceParams, omega, phaseVelocity);
    }
    return disper26::psv::coupled::rayleigh_phase_value(
        layers, thicknesses, halfSpaceParams, omega, phaseVelocity);
}

// --- Mode Counting Logic (Phase Unwrapping) ---

// Helper to normalize angle to (-PI, PI]
template <typename T>
T normalizePhase(T angle) {
    while (angle <= -M_PI) angle += 2.0 * M_PI;
    while (angle > M_PI) angle -= 2.0 * M_PI;
    return angle;
}

// --- Numerical Derivative Helper ---
template <typename T>
Eigen::Matrix<T, 5, 1> computeNumericalDerivative(
    const PhysicalParameters<T>& phys,
    const WaveVariables<T>& wave,
    const Eigen::Matrix<T, 5, 1>& Y0,
    T epsilon = 1e-5
) {
    // d/dz (B(z) * Y0) approx (B(z+h)Y0 - B(z-h)Y0) / 2h
    // But computeLayerMatrix takes total thickness z.
    // If we want derivative at local z, we compute B(z+h) and B(z-h).
    
    WaveVariables<T> w_plus = wave;
    w_plus.z = wave.z + epsilon;
    
    WaveVariables<T> w_minus = wave;
    w_minus.z = wave.z - epsilon;
    
    Eigen::Matrix<T, 5, 5> B_plus = disper26::psv::SolidPropagation::reduced(phys, w_plus);
    Eigen::Matrix<T, 5, 5> B_minus = disper26::psv::SolidPropagation::reduced(phys, w_minus);
    
    Eigen::Matrix<T, 5, 1> Y_plus = B_plus * Y0;
    Eigen::Matrix<T, 5, 1> Y_minus = B_minus * Y0;
    
    return (Y_plus - Y_minus) / (2.0 * epsilon);
}

// --- Mineos-style Signed Zero Crossing Counter (Cubic Hermite) ---
// Returns change in mode count (+1, -1, or 0)
// y1, y2: Value of Secular Function at start/end
// dy1, dy2: Derivative of Secular Function
// c1, c2: Value of Conjugate Variable
// dc1, dc2: Derivative of Conjugate Variable
template <typename T>
int countSignedZeroCrossings(T y1, T y2, T dy1, T dy2, T c1, T c2, T dc1, T dc2, T step_len) {
    // Map to t in [0, 1]
    // P(t) is cubic.
    // Coefficients for P(t) = a0 + a1 t + a2 t^2 + a3 t^3
    // P(0) = y1, P(1) = y2
    // P'(0) = dy1 * h, P'(1) = dy2 * h
    
    T h = step_len;
    T Y1p = dy1 * h;
    T Y2p = dy2 * h; // Derivatives w.r.t t
    
    T a0 = y1;
    T a1 = Y1p;
    T a2 = -3.0*y1 + 3.0*y2 - 2.0*Y1p - Y2p;
    T a3 = 2.0*y1 - 2.0*y2 + Y1p + Y2p;
    
    // Find roots of a3 t^3 + a2 t^2 + a1 t + a0 = 0 in [0, 1]
    // Use analytic cubic formula or Newton. Since a3 can be small, careful.
    // Mineos uses quadratic approximation if cubic term small?
    // Let's use a robust Newton/Bisection for P(t).
    
    // Find roots. There can be up to 3 roots.
    // Simple scan + bisection is robust enough for small interval.
    // Scan 10 points.
    std::vector<T> roots;
    T t_prev = 0.0;
    T val_prev = a0;
    
    int n_scan = 20;
    for(int i=1; i<=n_scan; ++i) {
        T t_curr = static_cast<T>(i) / static_cast<T>(n_scan);
        T val_curr = a0 + t_curr*(a1 + t_curr*(a2 + t_curr*a3));
        
        if (val_prev * val_curr <= 0.0 && val_prev != val_curr) {
            // Root bracketed
            T ta = t_prev;
            T tb = t_curr;
            // Bisection
            for(int k=0; k<10; ++k) {
                T tm = 0.5 * (ta + tb);
                T vm = a0 + tm*(a1 + tm*(a2 + tm*a3));
                if (val_prev * vm <= 0.0) {
                    tb = tm;
                } else {
                    ta = tm;
                    val_prev = vm; // redundant conceptually but ok
                }
            }
            roots.push_back(0.5*(ta+tb));
        }
        t_prev = t_curr;
        val_prev = val_curr;
    }
    
    int count_change = 0;
    
    // Conjugate interpolation coefficients (C(t))
    T C1p = dc1 * h;
    T C2p = dc2 * h;
    T c_a0 = c1;
    T c_a1 = C1p;
    T c_a2 = -3.0*c1 + 3.0*c2 - 2.0*C1p - C2p;
    T c_a3 = 2.0*c1 - 2.0*c2 + C1p + C2p;
    
    for (T t : roots) {
        // Evaluate Slope of P(t) at root: P'(t) / h = dY/dz
        T P_slope_t = a1 + t*(2.0*a2 + t*3.0*a3); 
        // Actual slope dY/dz = P_slope_t / h.
        
        // Evaluate Conjugate C(t)
        T Conj_val = c_a0 + t*(c_a1 + t*(c_a2 + t*c_a3));
        
        // Check Sign: Conj * Slope
        // Mineos: if (Conj * Slope < 0) kount++; if (...) kount--;
        // Actually Mineos logic varies. 
        // Logic: d(Phase)/dz > 0? 
        // Phase ~ atan(Y/C). 
        // Near Y=0, Phase ~ Y/C. dPhase ~ (Y'C - YC')/C^2 ~ Y'C.
        // So direction is sign(Y' * C).
        // Since we count "modes", and modes usually mean Phase DECREASES with frequency/depth?
        // Mineos counts "kount".
        T prod = P_slope_t * Conj_val;
        if (prod > 0) {
           // Standard direction?
           // Need to match Disper26 direction.
           // Mode decreases as c decreases.
           // Let's assume +1 first.
           count_change += 1;
        } else if (prod < 0) {
           count_change -= 1;
        }
    }
    
    return count_change;
}

// 1. Rayleigh Wave Layer Mode Count
// Woodhouse phase theta = atan2(q, t), with q = Y_24 and t = -(Y_23 + Y_14).
// Tracks phase accumulation through the layer with adaptive subdivision
template <typename T>
std::pair<int, T> countModesLayerRayleigh(
    const Eigen::Matrix<T, 5, 1>& Y0_bot,
    const Eigen::Matrix<T, 5, 1>& Y0_top,
    T omega,
    T k,
    const PhysicalParameters<T>& layerParams,
    T thickness
) {
    // Phase Estimate (P_est)
    // r_beta = sqrt((omega/beta_v)^2 - k^2)
    // beta_v = sqrt(c44 / rho)
    T rho = get_val(layerParams.rho);
    T c44 = get_val(layerParams.c44);
    
    T beta_v_sq = (rho > 1e-10) ? c44 / rho : 0.0;
    
    T r_beta_sq = 0.0;
    if (beta_v_sq > 1e-10) {
        r_beta_sq = (omega * omega) / beta_v_sq - k * k;
    }

    // Adaptive Subdivision based on expected phase change
    // Refine near the critical angle, where the vertical wavenumber is small.
    int num_steps = 10;  // Minimum steps per layer for accuracy
    
    if (r_beta_sq > 0.0) {
        // Here the local variable nu is the real vertical wavenumber r_beta.
        T nu = std::sqrt(r_beta_sq);
        T P_est_total = nu * thickness;
        T P_est_total_mag = std::abs(P_est_total);
        
        // Standard fine subdivision
        int steps_by_phase = 1;
        if (P_est_total_mag > 0.02) { 
            steps_by_phase = static_cast<int>(P_est_total_mag / 0.02) + 1;
        }
        
        // Extra subdivision for small r_beta near the critical angle.
        int steps_by_nu = 1;
        if (nu < 1.0) {
            // More steps when wave is nearly horizontal
            steps_by_nu = static_cast<int>(10.0 / (nu + 0.1));
        }
        
        num_steps = std::max({num_steps, steps_by_phase, steps_by_nu});
    } else {
        // Evanescent: use decay length to subdivide
        // The phase pair q, t can rotate even in an evanescent layer.
        T decay_rate = std::sqrt(-r_beta_sq);  // Imaginary part of vertical wavenumber
        T decay_length = decay_rate * thickness;
        
        int steps_by_decay = 1;
        if (decay_length > 0.1) {
            steps_by_decay = static_cast<int>(decay_length / 0.1) + 1;
        }
        
        // Extra subdivision when κ is small (near radiative)
        int steps_by_kappa = 1;
        if (decay_rate < 1.0) {
            steps_by_kappa = static_cast<int>(10.0 / (decay_rate + 0.1));
        }
        
        num_steps = std::max({num_steps, steps_by_decay, steps_by_kappa});
    }

    T sub_d = thickness / static_cast<T>(num_steps);
    
    WaveVariables<T> sub_wave;
    sub_wave.omega = omega;
    sub_wave.k = k;
    sub_wave.z = sub_d;
    Eigen::Matrix<T, 5, 5> B_sub = disper26::psv::SolidPropagation::reduced(layerParams, sub_wave);

    Eigen::Matrix<T, 5, 1> Y_curr = Y0_bot;
    int total_N = 0; 
    T total_delta = 0.0;

    for (int step = 0; step < num_steps; ++step) {
        Eigen::Matrix<T, 5, 1> Y_next = B_sub * Y_curr;
        
        // Woodhouse (1988) equation 5.32 with corrected row ordering (1,3,2,4):
        // θ = -1/π * arccot((m4-m3)/m6)
        // Woodhouse uses physical ordering: (U, σxz, V, σzz) = components (1,3,2,4)
        // Woodhouse row pairs (1,4), (2,3), (3,4) correspond in our state
        // order to (1,4), (3,2), (2,4), giving m3 = Y_14, m4 = -Y_23, m6 = Y_24.
        // Hence q = m6 and t = m4 - m3 = -(Y_23 + Y_14).
        
        T y_b = get_val(Y_curr(I24));  // m6 = secular function
        T x_b = -(get_val(Y_curr(I23)) + get_val(Y_curr(I14)));  // t = m4 - m3
        T th_b = std::atan2(y_b, x_b);
        
        T y_t = get_val(Y_next(I24));  // m6
        T x_t = -(get_val(Y_next(I23)) + get_val(Y_next(I14)));  // m4-m3
        T th_t = std::atan2(y_t, x_t);
        
        // Simple phase difference with normalization to [-PI, PI]
        T d_raw = normalizePhase(th_t - th_b);
        
        total_delta += d_raw;
        
        // Update for next step
        Y_curr = Y_next;
        
        // Scaling
        double max_val = 0.0;
        for(int m=0; m<5; ++m) {
             double v = get_magnitude(Y_curr(m));
             if(v > max_val) max_val = v;
        }
        if (max_val > 1e10) {
             T scale = 1.0/max_val;
             Y_curr = Y_curr * scale;
        }
    }

    // Return: (integer mode count, continuous phase)
    // Integer count = floor(|total_delta| / PI)
    total_N = static_cast<int>(std::floor(std::abs(total_delta) / M_PI));
    return {total_N, total_delta};
}


// 2. Fluid Layer Mode Count (Rayleigh in Ocean)
// The legacy diagnostic tracks theta = atan2(Tzz, w) for the state [w, Tzz]^T.
// The default free-surface condition is Tzz = 0.
template <typename T>
std::pair<int, T> countModesLayerLiquid(
    const Eigen::Matrix<T, 2, 1>& Z_bot,
    const Eigen::Matrix<T, 2, 1>& Z_top,
    T omega,
    T k,
    const PhysicalParameters<T>& layerParams,
    T thickness
) {
    int total_N = 0;
    T total_delta = 0.0;
    
    // Number of sub-layers for phase tracking
    int n_sublayers = std::max(1, static_cast<int>(std::ceil(get_val(thickness) * get_val(k) / 0.5)));
    if (n_sublayers > 100) n_sublayers = 100;
    
    T dz = thickness / static_cast<T>(n_sublayers);
    
    WaveVariables<T> wave;
    wave.omega = omega;
    wave.k = k;
    
    Eigen::Matrix<T, 2, 1> Z_curr = Z_bot;
    T prev_phase = std::atan2(get_val(Z_curr(1)), get_val(Z_curr(0)));
    
    for (int sub = 0; sub < n_sublayers; ++sub) {
        wave.z = dz;
        Eigen::Matrix<T, 2, 2> B = computeLayerMatrixLiquid(layerParams, wave);
        Z_curr = B * Z_curr;
        
        T curr_phase = std::atan2(get_val(Z_curr(1)), get_val(Z_curr(0)));
        
        // Unwrap phase
        T delta = curr_phase - prev_phase;
        if (delta > M_PI) delta -= 2.0 * M_PI;
        if (delta < -M_PI) delta += 2.0 * M_PI;
        
        total_delta += delta;
        prev_phase = curr_phase;
        
        // Scaling
        double max_val = std::max(get_magnitude(Z_curr(0)), get_magnitude(Z_curr(1)));
        if (max_val > 1e10) {
            Z_curr = Z_curr / max_val;
        }
    }
    
    total_N = static_cast<int>(std::floor(std::abs(total_delta) / M_PI));
    return {total_N, total_delta};
}


// 2. Love Wave Layer Mode Count
template <typename T>
std::pair<int, T> countModesLayerLove(
    const Eigen::Matrix<T, 2, 1>& y_bot,
    const Eigen::Matrix<T, 2, 1>& y_top,
    T omega,
    T k,
    const PhysicalParameters<T>& layerParams,
    T thickness
) {
    // Phase Estimate (P_est)
    T rho = get_val(layerParams.rho);
    T c44 = get_val(layerParams.c44);
    T c66 = get_val(layerParams.c66);

    T num = rho * omega * omega - c66 * k * k;
    T r_sh_sq = 0.0; // Check c44 > 0
    if (c44 > 1e-10) {
        r_sh_sq = num / c44;
    }

    // Only count phase in propagating layers
    if (r_sh_sq <= 0.0) {
        return {0, 0.0};
    }

    T P_est_total = 0.0;
    if (r_sh_sq > 0.0) {
        P_est_total = std::sqrt(r_sh_sq) * thickness;
    }
    
    // Adaptive Subdivision
    int num_steps = 1;
    if (P_est_total > 0.2) { 
       num_steps = static_cast<int>(std::ceil(P_est_total / 0.2));
    }

    T sub_thickness = thickness / static_cast<T>(num_steps);
    
    // Compute Propagator ONCE
    WaveVariables<T> sub_wave;
    sub_wave.omega = omega;
    sub_wave.k = k;
    // Compatibility diagnostic: the legacy phase sampled the opposite travel
    // direction to the bottom-to-top pass. Keep that sampling and its angle
    // atan2(depth stress,W)=atan2(-T,W); production integer labels do not use it.
    sub_wave.z = -sub_thickness;
    Eigen::Matrix<T, 2, 2> B_sub = computeLayerMatrixSH(layerParams, sub_wave);
    
    Eigen::Matrix<T, 2, 1> Y_curr = y_bot;
    int total_N = 0;
    T total_delta_true = 0.0;
    
    for (int step = 0; step < num_steps; ++step) {
        Eigen::Matrix<T, 2, 1> Y_next = B_sub * Y_curr;
        
        T th_b = std::atan2(-get_val(Y_curr(1)), get_val(Y_curr(0)));
        T th_t = std::atan2(-get_val(Y_next(1)), get_val(Y_next(0)));
        T d_raw = normalizePhase(th_t - th_b);
        
        // Since step is small (P_est < 0.2), phase change is guaranteed < PI.
        int n_sub = 0;
        T d_true = d_raw;
        
        total_N += n_sub;
        total_delta_true += d_true;
        
        Y_curr = Y_next;
        
        // Scaling
        double max_val = std::max(get_magnitude(Y_curr(0)), get_magnitude(Y_curr(1)));
        if (max_val > 1e10) {
            Y_curr = Y_curr * (1.0/max_val);
        }
    }

    return {total_N, total_delta_true};
}

template <typename T>
struct ModeCountDebugInfo {
    T theta_init = 0.0;
    T y_init = 0.0;
    T x_init = 0.0;
    T init_phase = 0.0;
    T halfspace_virtual_phase = 0.0;
    T layer_phase_sum = 0.0;
    T total_phase = 0.0;
    T total_phase_over_pi = 0.0;
    T kappa_sq = 0.0;
    int layer_mode_sum = 0;
    int floor_count = 0;
    int abs_floor_count = 0;
    bool supra_rayleigh_pi_correction_applied = false;
    bool used_virtual_halfspace = false;
    bool used_liquid_mode = false;
};



// 3. Total Mode Calculation
// 3. Core Phase Accumulation Helper
template <typename T>
T calculateTotalPhaseAccumulationWithDebug(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity,
    WaveType type = WaveType::Rayleigh,
    ModeCountDebugInfo<T>* debug = nullptr
) {
    T k = omega / phaseVelocity;
    
    WaveVariables<T> wave;
    wave.omega = omega;
    wave.k = k;
    wave.z = make_zero_like(omega);

    int total_N = 0;
    T total_phase = 0.0;
    
    // Current Phase Sum (optional, for debugging or advanced checking)
    // T total_phase_accum = 0.0;

    if (type == WaveType::Rayleigh) {
        // --- Rayleigh Wave ---
        Eigen::Matrix<T, 5, 1> Y = disper26::psv::SolidPropagation::initial(halfSpaceParams, wave);
        
        // Helper to compute analytical initial phase in half-space
        // Used to calibrate the starting phase for mode counting
        
        // --- Rayleigh Wave ---

        
        // Phase accumulation from half-space boundary
        // Two components:
        // 1. Initial Woodhouse phase at Y₀ (analytical)
        //    computeInitialVector returns Y₀ at the boundary.
        //    We compute its Woodhouse phase directly.
        // 2. Virtual half-space layer (3/κ): Captures additional phase for modes
        //    near the radiative cutoff (c → Vs)
        {
            // 1. Analytical Initial Phase from Y₀
            // Woodhouse phase atan2(Y_24, -(Y_23 + Y_14)).
            T y_init = get_val(Y(I24));
            T x_init = -(get_val(Y(I23)) + get_val(Y(I14)));
            T theta_init = std::atan2(y_init, x_init);
            if (debug) {
                debug->y_init = y_init;
                debug->x_init = x_init;
                debug->theta_init = theta_init;
            }
            
            // Normalize to units of π and wrap to [-0.5, 0.5] relative to n*π
            // Actually, we want the absolute phase value. 
            // The analytical study showed Y₀ phase is ~ +0.5π for guided modes.
            // Mode counting expects n at the root.
            // If we start with total_phase = theta_init/π, we get n + 0.5.
            // To align with integer n, we should verify what integral value we want.
            // By convention, fundamental mode n=0 should have phase ~ 0 to 1 (or 0.5).
            // A common definition is phase integral = n.
            // If total accumulation is n + 0.5, we substract 0.5.
            //
            // But theta_init IS the physical phase. 
            // If we use it, we get count = n.5. 
            // The user requested to use the analytical expression.
            // Let's use the raw phase and see if we simply need to adjust our *expectation* of the count 
            // (e.g., target is n+0.5) or if we subtract 0.5 to make target n.
            //
            // Woodhouse (1988) defines n as the number of π intervals.
            // If total phase is 0.5π (fund) -> count 0.
            // If total phase is 1.5π (1st) -> count 1.
            // The floor(total/π) logic handles this naturally?
            // floor(0.5) = 0. floor(1.5) = 1.
            //
            // BUT: previous verification showed:
            // Mode 0 count = 0.39. floor(0.39) = 0. OK.
            // Mode 1 count = 1.39. floor(1.39) = 1. OK.
            // Mode 8 count = 8.07. floor(8.07) = 8. OK.
            //
            // This was with -0.33 offset.
            // Analytical Y₀ phase is ~ +0.51π.
            // If we use theta_init directly (~ +0.51):
            // Mode 0: layer (~0) + init (0.51) = 0.51. floor(0.51) = 0.
            // Mode 8: layer (~8) + init (~0.83) = 8.83. floor(8.83) = 8.
            //
            // Wait, Mode 8 init phase was +0.83π.
            // With -0.33 offset: 0.83 - 0.33 = 0.50. Perfect 8.0 -> 8.5? No.
            //
            // Let's rely on the previous finding:
            // "Measurements showed Mode 0-7 have phase n+0.5 without any offset."
            // "Y₀ phase is +0.5."
            // So Total = n + 0.5 + 0.5 = n + 1.0!
            // That's why we needed SUBTRACTION.
            //
            // To get count = n + fraction (where floor gives n):
            // We want Total ≈ n + 0.5.
            // Layer ≈ n + 0.5? No, Layer contribution for fundamental is small (~0).
            //
            // Actually, let's look at the "Layer Phase" logic again.
            // The loop accumulates phase change from bottom to top.
            // If we start with Y₀ phase, we just add the layer changes.
            //
            // Proposed Implementation:
            // total_phase = (theta_init / M_PI) - 0.5;
            // The -0.5 is the conversion from "physical phase" to "mode index counter".
            // Physical phase starts at ~π/2 (evanescent decay).
            // Fundamental mode wave function has no nodes, but phase rotates π/2 to surface?
            //
            // If we use: total_phase = (theta_init / M_PI) - 1.0;
            // Because Y₀ phase (+0.5) + Layer (+0.5) = 1.0 for fundamental?
            //
            // Let's use the analytical value and subtract 1.0?
            // Or simpler: The user wants us to USE the analytical expression.
            // The result should be consistent.
            //
            // Let's try: total_phase = (theta_init / M_PI) - 1.0;
            // Since -0.33 worked (approx -0.5 + small adjustment),
            // and analytical is ~0.5.
            // 0.5 - 1.0 = -0.5. Matches our empirics.
            
            // Correct logic:
            // theta_init is physical phase in [-PI, PI] (~0.5 PI for Y0).
            // Layer propagation adds delta.
            // Verification showed that using -0.5*PI centers the mode counts at n + 0.5,
            // which is optimal for stability when using floor().
            // Mode 0 count ≈ 0.5, Mode 8 count ≈ 8.5.
            total_phase = theta_init - 0.5 * M_PI; 
            if (debug) {
                debug->init_phase = total_phase;
            }
            
            bool supra_rayleigh = (y_init < 0.0);

            // Correction for c > c_R (supra-Rayleigh branches).
            // Empirically, these branches sit one full mode above the sub-Rayleigh
            // phase count after the standard Y0 offset is applied, so we need a
            // 2*PI correction here. The virtual half-space contribution is not
            // stable on this side of the Rayleigh pole and is skipped below.
            // This matches the two-layer elastic debug case where mode_index is
            // otherwise undercounted by exactly one.
            if (supra_rayleigh) {
                 total_phase += 2.0 * M_PI;
                 if (debug) {
                     debug->supra_rayleigh_pi_correction_applied = true;
                 }
            } 

            // Compute κ (decay constant) in the half-space
            T rho_hs = get_val(halfSpaceParams.rho);
            T c44_hs = get_val(halfSpaceParams.c44);
            T beta_v_sq = (rho_hs > 1e-10) ? c44_hs / rho_hs : 1e10;
            T kappa_sq = k * k - (omega * omega) / beta_v_sq;  // κ² = k² - (ω/β)²
            if (debug) {
                debug->kappa_sq = kappa_sq;
            }
            
            if (kappa_sq > 0.0 && !supra_rayleigh) {
                // Evanescent in half-space (normal case for guided modes)
                T kappa = std::sqrt(kappa_sq);
                
                // Virtual thickness: 5 decay lengths (wave amplitude → e^-5 < 1%)
                // Increased from 3.0 to 5.0 to better capture phase for modes near 
                // radiative cutoff (Mode 9) where deep penetration occurs.
                T virtual_thickness = 5.0 / kappa;
                
                // Limit virtual thickness to reasonable value
                if (virtual_thickness > 500.0) virtual_thickness = 500.0;
                
                // Compute the layer matrix for the virtual half-space layer
                WaveVariables<T> hs_wave;
                hs_wave.omega = omega;
                hs_wave.k = k;
                hs_wave.z = virtual_thickness;
                Eigen::Matrix<T, 5, 5> B_hs = disper26::psv::SolidPropagation::reduced(halfSpaceParams, hs_wave);
                
                // Compute Y_deep = B_hs^(-1) * Y (inverse propagation)
                // Then count phases from Y_deep to Y
                Eigen::Matrix<T, 5, 5> B_hs_inv = B_hs.inverse();
                Eigen::Matrix<T, 5, 1> Y_deep = B_hs_inv * Y;
                
                // Count phase from Y_deep (at z=-virtual_thickness) to Y (at z=0)
                std::pair<int, T> hs_res = countModesLayerRayleigh(
                    Y_deep, Y, omega, k, halfSpaceParams, virtual_thickness);
                
                total_phase += hs_res.second;  // Add phase from virtual half-space
                if (debug) {
                    debug->used_virtual_halfspace = true;
                    debug->halfspace_virtual_phase = hs_res.second;
                }
            }
            // For radiative case (kappa_sq <= 0), just use the theta_init based value
        }

        // Track whether we're in fluid mode (similar to calculateRayleighDispersion)
        bool inLiquidMode = false;
        Eigen::Matrix<T, 2, 1> Z;  // fluid state [w, Tzz]^T
        T layer_phase_sum = 0.0;
        
        for (int i = layers.size() - 1; i >= 0; --i) {
            bool currentLayerIsLiquid = isLiquidLayer(layers[i]);
            wave.z = thicknesses[i];
            
            if (!inLiquidMode && !currentLayerIsLiquid) {
                // Solid to Solid: standard 5x5 propagation
                Eigen::Matrix<T, 5, 5> B = disper26::psv::SolidPropagation::reduced(layers[i], wave);
                Eigen::Matrix<T, 5, 1> Y_top = B * Y;
                
                std::pair<int, T> res = countModesLayerRayleigh(Y, Y_top, omega, k, layers[i], thicknesses[i]);
                total_N += res.first;
                total_phase += res.second;
                layer_phase_sum += res.second;
                
                Y = Y_top;
                
                // Scaling
                double max_val = 0.0;
                for(int m=0; m<5; ++m) {
                    double v = get_magnitude(Y(m)); 
                    if(v > max_val) max_val = v;
                }
                if (max_val > 1e10) {
                    Y = Y * (1.0 / max_val); 
                }
                
            } else if (!inLiquidMode && currentLayerIsLiquid) {
                // Solid to Fluid transition
                // Extract [w, Tzz] from the solid minors at the seabed.
                Z(0) = Y(I14);
                Z(1) = Y(I24);
                
                Eigen::Matrix<T, 2, 1> Z_bot = Z;
                Eigen::Matrix<T, 2, 2> B_liq = computeLayerMatrixLiquid(layers[i], wave);
                Z = B_liq * Z;
                
                std::pair<int, T> res = countModesLayerLiquid(Z_bot, Z, omega, k, layers[i], thicknesses[i]);
                total_N += res.first;
                total_phase += res.second;
                layer_phase_sum += res.second;
                
                inLiquidMode = true;
                if (debug) {
                    debug->used_liquid_mode = true;
                }
                
                // Scaling
                double max_val = std::max(get_magnitude(Z(0)), get_magnitude(Z(1)));
                if (max_val > 1e10) {
                    Z = Z / max_val;
                }
                
            } else if (inLiquidMode && currentLayerIsLiquid) {
                // Fluid to Fluid
                Eigen::Matrix<T, 2, 1> Z_bot = Z;
                Eigen::Matrix<T, 2, 2> B_liq = computeLayerMatrixLiquid(layers[i], wave);
                Z = B_liq * Z;
                
                std::pair<int, T> res = countModesLayerLiquid(Z_bot, Z, omega, k, layers[i], thicknesses[i]);
                total_N += res.first;
                total_phase += res.second;
                layer_phase_sum += res.second;
                if (debug) {
                    debug->used_liquid_mode = true;
                }
                
                // Scaling
                double max_val = std::max(get_magnitude(Z(0)), get_magnitude(Z(1)));
                if (max_val > 1e10) {
                    Z = Z / max_val;
                }
                
            } else {
                // Fluid to Solid (not typically used)
                // Return invalid
                return -1;
            }
        }
        if (debug) {
            debug->layer_phase_sum = layer_phase_sum;
            debug->layer_mode_sum = total_N;
        }
        
    } else {
        // --- Love Wave ---
        Eigen::Matrix<T, 2, 1> Y = computeInitialVectorSH(halfSpaceParams, wave, &phaseVelocity);

        if (std::isnan(get_magnitude(Y(0)))) return -1;

        for (int i = layers.size() - 1; i >= 0; --i) {
            wave.z = thicknesses[i]; // Physical upward SH transfer A(+h)
            Eigen::Matrix<T, 2, 2> A = computeLayerMatrixSH(layers[i], wave);
            Eigen::Matrix<T, 2, 1> Y_top = A * Y;

            // Important: Count requires positive thickness for P_est
            std::pair<int, T> res = countModesLayerLove(Y, Y_top, omega, k, layers[i], thicknesses[i]); 
            total_N += res.first;
            total_phase += res.second;

            Y = Y_top;

            // Scaling
            double max_val = 0.0;
            for(int m=0; m<2; ++m) {
                double v = get_magnitude(Y(m)); 
                if(v > max_val) max_val = v;
            }
            if (max_val > 1e10) {
                double scale = 1.0 / max_val;
                Y = Y * scale; 
            }
        }
        if (debug) {
            debug->layer_phase_sum = total_phase;
            debug->layer_mode_sum = total_N;
        }
    }

    /* Debug print removed
    if (true) {
        std::cout << "DEBUG: c=" << phaseVelocity << " Total N=" << total_N << " TotalPhase=" << total_phase 
                  << " (Cycles=" << total_phase/(2.0*M_PI) << ")" << std::endl;
    }
    */
    
    // Return the raw total phase (radians)
    // Negative because phase usually decreases or wraps negatively standard convention?
    // We just return the sum.
    if (debug) {
        debug->total_phase = total_phase;
        debug->total_phase_over_pi = total_phase / M_PI;
        debug->floor_count = static_cast<int>(std::floor(total_phase / M_PI));
        debug->abs_floor_count = static_cast<int>(std::floor(std::abs(total_phase / M_PI)));
    }
    return total_phase;
}

template <typename T>
T calculateTotalPhaseAccumulation(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity,
    WaveType type = WaveType::Rayleigh
) {
    return calculateTotalPhaseAccumulationWithDebug(
        layers, thicknesses, halfSpaceParams, omega, phaseVelocity, type,
        static_cast<ModeCountDebugInfo<T>*>(nullptr));
}

// Continuous Mode Count. The legacy integer wrapper that used to sit here is
// gone: the AD-z counter is the integer label, and for Love the legacy integer
// was wrong by more than an offset (see docs/mode_counting.md). The continuous
// value stays -- it is the only smooth mode-count diagnostic there is, and
// test_low_c.py / test_safe_range.py use it to probe the edges of the valid c
// range.
template <typename T>
T calculateContinuousModeCount(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity,
    WaveType type
) {
    ModeCountDebugInfo<T> debug;
    T total_phase = calculateTotalPhaseAccumulationWithDebug(
        layers, thicknesses, halfSpaceParams, omega, phaseVelocity, type, &debug);

    if (type == WaveType::Rayleigh && debug.used_liquid_mode) {
        T abs_count = std::abs(total_phase / M_PI);
        T fractional = abs_count - std::floor(abs_count);
        T supra_offset = debug.supra_rayleigh_pi_correction_applied ? T(1.0) : T(0.0);
        return static_cast<T>(debug.layer_mode_sum) + supra_offset + fractional;
    }

    return std::abs(total_phase / M_PI);
}




template <typename T>
struct BrentResult {
    T root;
    T function_value;
};

// Evaluated in one pass through a uniform, gravity-free ocean. Removing
// only the solid norm leaves the fluid row's exponential scaling cancelled.
struct BedBrentSample {
    double residual;
    disper26::psv::fluid::BedScale scale;

    double ordinate(double inverse_reference) const {
        if (!(scale.solid > 0. && inverse_reference > 0.) || !std::isfinite(inverse_reference))
            return std::numeric_limits<double>::quiet_NaN();
        const double y = residual * (scale.solid * inverse_reference);
        if ((y == 0.) != (residual == 0.) || std::signbit(y) != std::signbit(residual))
            return std::numeric_limits<double>::quiet_NaN();
        return y;
    }
};

template <class T>
inline T brent_residual_value(T value) { return value; }
inline double brent_residual_value(BedBrentSample value) { return value.residual; }

// Brent solve for a bracket whose endpoint values are already known.  Root
// scans evaluate both endpoints before they discover a sign change, so
// accepting those values avoids two repeated propagator evaluations.  The
// returned residual likewise avoids evaluating the converged root again.
// A positive probe limit enables one extra bracket check on stagnation.
template <typename T, typename Func, typename Value = T>
BrentResult<T> brents_method_with_values(
    Func func,
    T min,
    T max,
    Value f_min,
    Value f_max,
    T tol = 1e-6,
    int max_iter = 100,
    T probe_residual_limit = T(0)
) {
    T a = min;
    T b = max;
    T ra = brent_residual_value(f_min);
    T rb = brent_residual_value(f_max);
    if (!std::isfinite(a) || !std::isfinite(b) ||
        !std::isfinite(ra) || !std::isfinite(rb) || ra * rb > 0) {
        return {T(-1.0), rb};
    }

    // Only the interpolation ordinates (fa, fb, fc) use a fixed solid
    // scale. Keep the signed residual attached to each active endpoint.
    constexpr bool bed = std::is_same_v<Value, BedBrentSample>;
    const auto restart = [&]() {
        if constexpr (bed) {
            auto secular = [&](T x) { return func(x).residual; };
            return brents_method_with_values(secular, min, max, f_min.residual,
                f_max.residual, tol, max_iter, probe_residual_limit);
        }
    };
    const auto best = [&]() -> BrentResult<T> {
        if constexpr (bed) {
            if (std::abs(ra) < std::abs(rb)) return {a, ra};
        }
        return {b, rb};
    };
    T fa = ra, fb = rb;
    T inverse_reference = 0;
    if constexpr (bed) {
        // Both normal components can reverse across a nearly vanishing
        // bed state. Preserve the original iteration and its predictor
        // history in this ill-conditioned region.
        if (f_min.scale.negative_w != f_max.scale.negative_w &&
            f_min.scale.negative_traction != f_max.scale.negative_traction)
            return restart();
        const double reference = std::max(f_min.scale.solid, f_max.scale.solid);
        if (!(reference > 0.)) return restart();
        inverse_reference = 1. / reference;
        fa = f_min.ordinate(inverse_reference);
        fb = f_max.ordinate(inverse_reference);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return restart();
    }
    
    if (std::abs(fa) < std::abs(fb)) {
        std::swap(a, b);
        std::swap(fa, fb);
        std::swap(ra, rb);
    }
    
    T c = a;
    T fc = fa;
    bool mflag = true;
    T s = 0;
    T d = 0;
    
    for (int i = 0; i < max_iter; ++i) {
        const auto current = best();
        if (std::abs(b - a) < tol || std::abs(current.function_value) < 1e-12)
            return current;
        
        if (fa != fc && fb != fc) {
            // Inverse quadratic interpolation
            s = (a * fb * fc) / ((fa - fb) * (fa - fc)) +
                (b * fa * fc) / ((fb - fa) * (fb - fc)) +
                (c * fa * fb) / ((fc - fa) * (fc - fb));
        } else {
            // Secant method
            s = b - fb * (b - a) / (fb - fa);
        }
        
        const bool stalled = mflag ? std::abs(b - c) < tol : std::abs(c - d) < tol;
        if (probe_residual_limit > 0 && (s == b || stalled) &&
            std::abs(current.function_value) < probe_residual_limit) {
            // Interpolation can round to b while the opposite endpoint is
            // still far away. Require an actual sign bracket within tol.
            // A failed probe leaves Brent's interval and history untouched.
            probe_residual_limit = T(0);
            const T x = current.root;
            const T r = current.function_value;
            const T other = x == b ? a : b;
            const T q = x + std::copysign(T(0.5) * tol, other - x);
            if (((b < q && q < a) || (a < q && q < b)) && std::abs(q - x) < tol) {
                const T rq = brent_residual_value(func(q));
                if (std::isfinite(rq) && (rq == 0 || std::signbit(rq) != std::signbit(r)))
                    return std::abs(rq) < std::abs(r) ? BrentResult<T>{q, rq} : current;
            }
        }
        
        T lower_bound = std::min((3 * a + b) / 4, b);
        T upper_bound = std::max((3 * a + b) / 4, b);
        bool s_outside = !(s >= lower_bound && s <= upper_bound);
        
        if (s_outside ||
            (mflag && std::abs(s - b) >= std::abs(b - c) / 2) ||
            (!mflag && std::abs(s - b) >= std::abs(c - d) / 2) ||
            stalled) {
            
            s = (a + b) / 2;
            mflag = true;
        } else {
            mflag = false;
        }
        
        const auto trial = func(s);
        const T rs = brent_residual_value(trial);
        if (!std::isfinite(rs)) return {T(-1.0), rs};
        T fs = rs;
        if constexpr (bed) {
            fs = trial.ordinate(inverse_reference);
            if (!std::isfinite(fs)) return restart();
        }
        d = c;
        c = b;
        fc = fb; // c is previous b
        
        if (ra * rs < 0) {
            b = s;
            fb = fs;
            rb = rs;
        } else {
            a = s;
            fa = fs;
            ra = rs;
        }
        
        if (std::abs(fa) < std::abs(fb)) {
            std::swap(a, b);
            std::swap(fa, fb);
            std::swap(ra, rb);
        }
    }
    
    return best();
}

template <typename T, typename Func>
T brents_method(
    Func func,
    T min,
    T max,
    T tol = 1e-6,
    int max_iter = 100,
    T* final_function_value = nullptr
) {
    const T f_min = func(min);
    const T f_max = func(max);
    const auto result = brents_method_with_values(
        func, min, max, f_min, f_max, tol, max_iter);
    if (final_function_value != nullptr) {
        *final_function_value = result.function_value;
    }
    return result.root;
}

// --- Sequential Mode Tracing Logic ---

// Structure for Dispersion Point
struct DispersionPoint {
    double frequency;
    double period;
    double phase_velocity;
    double group_velocity;
    int mode_index; 
};

// 1. Root Searching (Bracketing Scan)
// Scans [min_c, max_c] with step_c. 
// If sign changes, calls brents_method.
// Only keeps distinct roots.
template <typename Func, typename T>
std::vector<T> searchRoots(Func func, T min_c, T max_c, T step_c, T tol = 1e-6,
                           std::vector<T>* root_values = nullptr) {
    // Optional residuals stay aligned with roots, including exact endpoints.
    // Reuse Brent/scan values without another propagation through the model.
    if (root_values) root_values->clear();
    std::vector<T> roots;
    if (!std::isfinite(min_c) || !std::isfinite(max_c) || !(step_c > 0) ||
        !std::isfinite(step_c) || min_c > max_c) return roots;
    T c1 = min_c;
    T f1 = func(c1);
    
    // TODO: Integrate Woodhouse's mode counting to ensure no missed modes.
    // Current: Simple grid scan. Risk of missing double roots or close roots if step is too large.
    
    while (c1 < max_c) {
        const T c2 = std::min(c1 + step_c, max_c);
        if (c2 <= c1) break;
        T f2 = func(c2);
        
        if (f1 == 0 && c1 > 0) {
            roots.push_back(c1);
            if (root_values) root_values->push_back(f1);
        } else if (std::isfinite(f1) && std::isfinite(f2)) {
             if (f1 * f2 < 0.0) { // Sign change found
                // Refine
                const auto refined = brents_method_with_values(
                    func, c1, c2, f1, f2, tol);
                T root = refined.root;
                if (root > 0.0) {
                    // Residual Check to avoid poles
                    T val = refined.function_value;
                    if (std::abs(val) < 0.1) { // Tightened from 1.0 to 0.1 to filter spurious 0.2
                        roots.push_back(root);
                        if (root_values) root_values->push_back(val);
                    }
                }
            }
        }
        
        c1 = c2; 
        f1 = f2;
    }
    
    // Check upper bound exact match or last segment
    if (std::abs(f1) < 1e-12) {
       // Already caught?
       if (roots.empty() || std::abs(roots.back() - c1) > 1e-4) {
           roots.push_back(c1);
           if (root_values) root_values->push_back(f1);
       }
    }
    
    return roots;
}

// Forward declaration for Group Velocity internal usage
template <typename T>
T calculateGroupVelocityInternal(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpace,
    T omega,
    T c_phase,
    WaveType type
);

// 2. Sequential Tracing
// Traces a specific mode (by index in initial search) across a frequency range.
// Uses Group Velocity to predict next C.
template <typename T>
std::vector<DispersionPoint> traceDispersionCurve(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpace,
    T freq_start,
    T freq_end,
    int num_steps,
    int mode_rank, // 0 for Fundamental, 1 for 1st Overtone...
    WaveType type = WaveType::Rayleigh,
    T c_min_search = 0.5, // km/s
    T c_max_search = 6.0  // km/s
) {
    
    std::vector<DispersionPoint> curve;
    double df = (freq_end - freq_start) / (num_steps - 1);
    
    // Helper lambda for dispersion function at specific omega
    auto get_disp_func = [&](T omega_val) {
         return [=](T c_val) {
             // We need ADS wrapper if calculateDispersionFunction expects generic T but inputs are mostly double?
             // Actually, the templates allow T=double.
             // But we need to define T for calculateDispersionFunction.
             // The function signature is template<T>.
             // If we pass double, it uses double. 
             auto res = calculateDispersionFunction(layers, thicknesses, halfSpace, omega_val, c_val, type);
             return res(I24); // Characteristic function
         };
    };
    
    // Step 1: Initial Search at freq_start
    T current_freq = freq_start;
    auto func_init = get_disp_func(current_freq * 2.0 * M_PI);
    const T root_tol = T(disper26::psv::fluid::scan_tolerance(layers,type,1.e-6));
    std::vector<T> initial_roots = searchRoots(func_init, c_min_search, c_max_search, T(0.05), root_tol);
    
    // Sort roots (High C to Low C usually? Or just Low to High?)
    // Fundamental mode is usually the SLOWEST (Low C) for surface waves normal dispersion?
    // Wait, Fundamental Rayleigh mode has highest velocity at low frequency?
    // Usually "Fundamental" is labeled Mode 0.
    // In standard surface wave texts:
    // Fundamental mode has the lowest wavenumber (k) for a given frequency -> Highest Phase Velocity?
    // Or is it highest Phase Velocity at Low Freq, decreasing?
    // Convention: 
    // Fundamental (n=0): No nodal planes (except infinity).
    // Usually it is the highest velocity curve at long periods.
    // BUT at a fixed frequency, we get multiple roots c_0 > c_1 > c_2 ...
    // So Fundamental is the LARGEST c root?
    // Let's implement High-to-Low sort.
    
    std::sort(initial_roots.rbegin(), initial_roots.rend()); // Descending Order
    
    if (mode_rank >= initial_roots.size()) {
        std::cerr << "Mode " << mode_rank << " not found at start freq " << freq_start << ". Found " << initial_roots.size() << " modes." << std::endl;
        return curve;
    }
    
    T current_c = initial_roots[mode_rank];
    
    // Step 2: Loop
    for (int i = 0; i < num_steps; ++i) {
        T omega = 2.0 * M_PI * current_freq;
        
        // Refine current_c exactly (just to be sure, though searchRoots did it)
        // If i > 0, current_c is a prediction.
        auto func = get_disp_func(omega);
        
        // Search bracket? 
        // If prediction is good, use small bracket.
        T bracket_width = 0.2; // +/- 0.2 km/s
        T c_refined = brents_method(func, current_c - bracket_width, current_c + bracket_width, root_tol);
        
        if (c_refined < 0) {
            // Brent failed? Try wider or panic
            // Maybe jumped too far?
             std::cerr << "Lost mode at f=" << current_freq << std::endl;
             break;
        }
        current_c = c_refined;
        
        // Calculate Group Velocity for next prediction
        T U = calculateGroupVelocityInternal(layers, thicknesses, halfSpace, omega, current_c, type);
        
        DispersionPoint p;
        p.frequency = current_freq;
        p.period = 1.0 / current_freq;
        p.phase_velocity = current_c;
        p.group_velocity = U;
        p.mode_index = mode_rank;
        curve.push_back(p);
        
        // Predict next
        if (i < num_steps - 1) {
            T next_freq = current_freq + df;
            T d_omega = 2.0 * M_PI * (next_freq - current_freq);
            
            // c_next = c + (dc/dw) * dw
            // dc/dw = (c/w) * (1 - c/U)
            T dc_dw = (current_c / omega) * (1.0 - current_c / U);
            T next_c_est = current_c + dc_dw * d_omega;
            
            current_c = next_c_est;
            current_freq = next_freq;
        }
    }
    
    return curve;
}

// --- Main (Verification) ---

// --- Sequential Mode Tracing ---

// Helper for ADS creation
template <typename T>
T calculateGroupVelocityInternal(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpace,
    T omega,
    T c_phase,
    WaveType type
) {
    // To calculate Group Velocity U, we need dc/domega.
    // Implicit theorem: dc/domega = - (dF/domega) / (dF/dc)
    // U = c / (1 - (omega/c)*(dc/domega))
    
    using ADS = Eigen::AutoDiffScalar<Eigen::VectorXd>;
    
    // Prepare variables with derivatives
    // 1. Calculate dF/domega (holding c constant)
    ADS omega_ad;
    omega_ad.value() = omega; // Assumes T is double-like
    omega_ad.derivatives() = Eigen::VectorXd::Unit(2, 0); // Index 0
    
    ADS c_const;
    c_const.value() = c_phase;
    c_const.derivatives() = Eigen::VectorXd::Zero(2);
    
    // AD-ify parameters
    // Helper lambda to make const AD from T
    auto mkad = [](T val, int sz) {
        ADS a; a.value() = val; a.derivatives() = Eigen::VectorXd::Zero(sz); return a;
    };
    
    PhysicalParameters<ADS> hs_ad; 
    hs_ad.rho = mkad(halfSpace.rho, 2);
    hs_ad.c11 = mkad(halfSpace.c11, 2);
    hs_ad.c13 = mkad(halfSpace.c13, 2);
    hs_ad.c33 = mkad(halfSpace.c33, 2);
    hs_ad.c44 = mkad(halfSpace.c44, 2);
    hs_ad.c66 = mkad(halfSpace.c66, 2);
    hs_ad.gravity = mkad(halfSpace.gravity, 2);
    hs_ad.gravity_internal_scale = mkad(halfSpace.gravity_internal_scale, 2);
    hs_ad.gravity_surface_scale = mkad(halfSpace.gravity_surface_scale, 2);
    
    std::vector<PhysicalParameters<ADS>> layers_ad;
    std::vector<ADS> thick_ad;
    for(const auto& l : layers) {
        PhysicalParameters<ADS> la;
        la.rho = mkad(l.rho, 2);
        la.c11 = mkad(l.c11, 2);
        la.c13 = mkad(l.c13, 2);
        la.c33 = mkad(l.c33, 2);
        la.c44 = mkad(l.c44, 2);
        la.c66 = mkad(l.c66, 2);
        la.gravity = mkad(l.gravity, 2);
        la.gravity_internal_scale = mkad(l.gravity_internal_scale, 2);
        la.gravity_surface_scale = mkad(l.gravity_surface_scale, 2);
        layers_ad.push_back(la);
    }
    for(const auto& t : thicknesses) {
        thick_ad.push_back(mkad(t, 2));
    }

    Eigen::Matrix<ADS, 5, 1> res_omega_vec = calculateDispersionFunction(layers_ad, thick_ad, hs_ad, omega_ad, c_const, type);
    double dF_dw = res_omega_vec(I24).derivatives()[0]; // The secular residual is stored at index I24.

    // 2. Calculate dF/dc (holding omega constant)
    ADS c_ad;
    c_ad.value() = c_phase;
    c_ad.derivatives() = Eigen::VectorXd::Unit(2, 1); // Index 1
    
    ADS omega_const;
    omega_const.value() = omega;
    omega_const.derivatives() = Eigen::VectorXd::Zero(2);
    
    Eigen::Matrix<ADS, 5, 1> res_c_vec = calculateDispersionFunction(layers_ad, thick_ad, hs_ad, omega_const, c_ad, type);
    double dF_dc = res_c_vec(I24).derivatives()[1];
    
    if (std::abs(dF_dc) < 1e-15) return -1.0; 
    
    double dc_dw = -dF_dw / dF_dc;
    
    double c = c_phase;
    double w = omega;
    double U = c / (1.0 - (w/c) * dc_dw);
    
    return U;
}

// Wrapper for external API (backward compatibility or test usage)
template <typename T>
T calculateGroupVelocity(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpace,
    T omega,
    T c_phase
) {
    return calculateGroupVelocityInternal(layers, thicknesses, halfSpace, omega, c_phase, WaveType::Rayleigh);
}



#ifdef BUILD_MAIN
int main() {
    std::cout << "Disper26 Library. Run tests in tests/ directory." << std::endl;
    return 0;
}
#endif

#include "sensitivity_utils.hpp"
#endif // DISPER26_CPP
