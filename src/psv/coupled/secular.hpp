#pragma once

#include "../propagation.hpp"
#include "solution.hpp"

namespace disper26::psv::coupled {

using fluid::Ocean;
using fluid::gravity;

inline bool cowling_ocean(const Layers& layers, const Material& hs) {
    if (layers.empty() || !isLiquidLayer(layers.front())) return false;
    const auto& f = layers.front();
    if (!(gravity(f)>0) || f.gravity_surface_scale != 0 ||
        !(f.c33>0 && f.rho>0) || !isotropic(hs)) return false;
    bool solid = false;
    for (const auto& p : layers) {
        if (isLiquidLayer(p)) {
            if (solid || !same(p.c33,f.c33,f.c33) || !same(p.rho,f.rho,f.rho) ||
                !same(gravity(p),gravity(f),gravity(f)) || p.gravity_surface_scale != 0)
                return false;
        } else {
            if (!isotropic(p)) return false;
            solid = true;
        }
    }
    return true;
}

inline bool gravity_range(const Layers& layers,const Material& hs,double w,double c) {
    if (!cowling_ocean(layers,hs) || !(c>0 && c<hs.vs() && w>0)) return false;
    // Both sides of g/omega can have an evanescent ocean. Apply the same
    // stable trace to bed-localized and surface-localized waves.
    const auto& f=layers.front();
    const double critical=gravity(f)/w;
    const double t=((critical-c)/c)*((critical+c)/c);
    return (w/c)*(w/c)+(f.rho*w*w/f.c33)*t>0;
}

inline double ellipticity(const Stack& m,double w,double c) {
    const Vec y=SolidPropagation::subspace(m,w,c).bed();
    return y[0]==0 ? std::numeric_limits<double>::quiet_NaN() : y[2]/y[0];
}

// Bound the exponent before the full-AD propagator can apply its gauge.
// Solid compound terms grow as exp(2*k*h). Reserve another factor of
// four in log range for products in normalization and nested derivatives.
struct AdMesh {
    Layers layers;
    std::vector<double> thicknesses;
    AdMesh(const Stack& m,double w,double c) {
        const Ocean o(m,w);
        const double limit=std::log(std::numeric_limits<double>::max())/8;
        const double k=w/c, nu=std::sqrt(k*k+o.q*o.coordinate(c));
        for (size_t i=0;i<m.layers.size();++i) {
            const double rate=isLiquidLayer(m.layers[i]) ? nu : k;
            const double count=std::ceil(m.h[i]*rate/limit);
            if (!(count>=1 && count<=1000000))
                throw std::runtime_error("Invalid or excessive Cowling AD propagation distance");
            layers.insert(layers.end(),size_t(count),m.layers[i]);
            thicknesses.insert(thicknesses.end(),size_t(count),m.h[i]/count);
        }
    }
};

inline double cowling_secular(const Stack& m,double w,double c) {
    if (!(c>0 && c<m.hs.vs() && w>0)) return std::numeric_limits<double>::quiet_NaN();
    return Ocean(m,w).secular(c,SolidPropagation::subspace(m,w,c).bed());
}

// The bed residual is homogeneous of degree zero in the solid minors.
// Remove derivatives of their arbitrary common amplitude before the next
// matrix product. Nearly parallel halfspace modes can otherwise leave large
// spurious second derivatives even when the deep displacement is negligible.
// The factor is one at the evaluation point, preserving the recorded scales.
template<class T>
void fix_minor_amplitude(Eigen::Matrix<T,5,1>& y) {
    int pivot = 0;
    for (int j=1; j<5; ++j)
        if (get_magnitude(y(j)) > get_magnitude(y(pivot))) pivot = j;
    const double value = get_val(y(pivot));
    if (value != 0 && std::isfinite(value)) {
        const T constant = make_zero_like(y(pivot)) + value;
        const T scale = constant / y(pivot);
        y = y * scale;
        y(pivot) = constant;
    }
}

} // namespace disper26::psv::coupled

// --- Main Dispersion Function ---

// I24 is the secular value. Request RawSurface for the physical surface
// vector instead of the acoustic matching equation (diagnostic use only).
template <typename T, bool RealFiniteLayers = false, bool RawSurface = false>
Eigen::Matrix<T, 5, 1> calculateRayleighDispersion(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses, // Last element (half-space) thickness is ignored/infinite
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity,
    NormalizationMode normMode = NormalizationMode::None,
    Eigen::Matrix<T, 5, 1>* seabedState = nullptr,
    std::vector<double>* sFactors = nullptr,
    size_t* sIdx = nullptr,
    int reference_ocean = 0,
    disper26::psv::fluid::BedScale* bed_scale = nullptr
) {
    if (bed_scale) *bed_scale = {};
    ++disper26_stats::dispersion_evals_total;
    if constexpr (std::is_same_v<T, double>) ++disper26_stats::dispersion_evals_double;

    using disper26::psv::SolidPropagation;
    T k = omega / phaseVelocity;

    WaveVariables<T> wave;
    wave.omega = omega;
    wave.k = k;
    wave.z = make_zero_like(omega); // Temporary

    // Check if we're starting from fluid half-space (not supported yet)
    if (isLiquidLayer(halfSpaceParams)) {
        Eigen::Matrix<T, 5, 1> Y_nan;
        Y_nan.setConstant(make_nan<T>());
        return Y_nan;
    }

    // A finite difference may perturb one of several identical water
    // layers. In that case the unperturbed stack selects the equation.
    const int ocean = RawSurface ? 0 : (reference_ocean ? reference_ocean :
        disper26::psv::fluid::acoustic_ocean(layers));
    // The matching equation uses its own residual norm. Use only
    // positive solid scales to preserve orientation and avoid pivot poles.
    if (ocean && !sFactors) normMode = NormalizationMode::None;
    // When refining a derivative root, record the same max-norm scales
    // used in the search, so recording does not change the base residual.
    const bool record_search_scale = ocean && sFactors && normMode == NormalizationMode::None;

    // 1. Initial Vector from Solid Half-Space
    Eigen::Matrix<T, 5, 1> Y = SolidPropagation::initial(halfSpaceParams, wave);
    if constexpr (!std::is_same_v<T,double>)
        if (ocean) disper26::psv::coupled::fix_minor_amplitude(Y);

    // 2. Propagate up through layers (Bottom to Top)
    // Track if we're currently in fluid mode
    bool inLiquidMode = false;
    Eigen::Matrix<T, 2, 1> Z;  // fluid state [w, Tzz]^T

    for (int i = layers.size() - 1; i >= 0; --i) {
        wave.z = thicknesses[i];
        bool currentLayerIsLiquid = isLiquidLayer(layers[i]);

        if (!inLiquidMode && !currentLayerIsLiquid) {
            // Solid to Solid: Normal 5x5 propagation
            const auto B = SolidPropagation::reduced<RealFiniteLayers>(
                layers[i], wave, ocean != 0);
            Y = B * Y;

            // --- Scaling / Normalization ---
            if (sFactors && !record_search_scale) {
                // Hessian-compatible path: unified double-valued scaling
                double scale = 1.0;
                if (normMode == NormalizationMode::Provided && sIdx) {
                    if (*sIdx < sFactors->size()) scale = (*sFactors)[(*sIdx)++];
                } else {
                    double m = 0;
                    for(int j=0; j<5; ++j) m += get_magnitude(Y(j));
                    if (m > 1e-20) scale = 1.0 / m;
                    if (!sIdx) sFactors->push_back(scale);
                }
                Y = Y * T(scale);
            } else if (normMode == NormalizationMode::None) {
                // Original Max-Norm (Stop Gradient)
                double max_val = 0.0;
                for(int m=0; m<5; ++m) {
                    double v = get_magnitude(Y(m));
                    if(v > max_val) max_val = v;
                }
                // Reserve the full exponent range for the next solid.
                double scale = 1.0;
                if (max_val > (ocean ? 1.e-20 : 1.e10)) {
                    scale = 1.0 / max_val;
                    Y = Y * T(scale);
                } else {
                    // A skipped max scaling can change the amplitude convention
                    // between trials. Keep only the scale-invariant residual.
                    bed_scale = nullptr;
                }
                if (record_search_scale) sFactors->push_back(scale);
            } else if (normMode == NormalizationMode::Vertical) {
                 // Propagate gradients through normalization (Y(0) = U)
                 T val = Y(0);
                 if (get_magnitude(val) > 1e-20) {
                     T scale = T(1.0) / val;
                     Y = Y * scale;
                 }
            } else if (normMode == NormalizationMode::VectorNorm) {
                 // Normalize by Euclidean Norm (Sqrt(Sum(Y^2)))
                 T sum_sq = T(0.0);
                 for(int m=0; m<5; ++m) sum_sq += Y(m)*Y(m);

                 // Use AD-compatible sqrt
                 using std::sqrt;
                 T norm = sqrt(sum_sq);

                 if (get_magnitude(norm) > 1e-20) {
                      T scale = T(1.0) / norm;
                      Y = Y * scale;
                 }
            }

            if constexpr (!std::is_same_v<T,double>)
                if (ocean) disper26::psv::coupled::fix_minor_amplitude(Y);
        } else if (!inLiquidMode && currentLayerIsLiquid) {
            // Solid to Fluid Transition
            if (seabedState) *seabedState = Y;

            if (i+1 == ocean) {
                if (bed_scale) {
                    bed_scale->negative_w = get_val(Y(I14)) < 0.;
                    bed_scale->negative_traction = get_val(Y(I24)) < 0.;
                }
                const T f = disper26::psv::fluid::acoustic_secular(
                    layers, thicknesses, ocean, omega, k, Y(I14), Y(I24),
                    -get_val(Y(I12)), sFactors,
                    normMode == NormalizationMode::Provided ? sIdx : nullptr,
                    bed_scale ? &bed_scale->solid : nullptr);
                Y.setConstant(make_zero_like(omega));
                Y(I24) = f;
                return Y;
            }

            // Extract 2D state from 5D minors:
            // Z[0] = w (displacement) <- from Y(I14)
            // Z[1] = Tzz (Lagrangian normal traction) <- from Y(I24)
            // Normal displacement and Lagrangian traction are continuous.
            Z(0) = Y(I14);
            Z(1) = Y(I24);

            // Propagate through fluid layer
            Eigen::Matrix<T, 2, 2> B_liq = computeLayerMatrixLiquid(layers[i], wave);
            Z = B_liq * Z;

            // Scaling
            if (sFactors) {
                double scale = 1.0;
                if (normMode == NormalizationMode::Provided && sIdx) {
                    if (*sIdx < sFactors->size()) scale = (*sFactors)[(*sIdx)++];
                } else {
                    double m = get_magnitude(Z(0)) + get_magnitude(Z(1));
                    if (m > 1e-20) scale = 1.0 / m;
                    if (!sIdx) sFactors->push_back(scale);
                }
                Z = Z * T(scale);
            } else if (normMode == NormalizationMode::VectorNorm) {
                T norm = sqrt(Z(0)*Z(0) + Z(1)*Z(1));
                if (get_magnitude(norm) > 1e-20) {
                    Z = Z / norm;
                }
            } else if (normMode == NormalizationMode::Vertical) {
                T val = Z(0);
                if (get_magnitude(val) > 1e-20) {
                    Z = Z / val;
                }
            } else {
                double max_val = std::max(get_magnitude(Z(0)), get_magnitude(Z(1)));
                const double THRESHOLD = 1e10;
                if (max_val > THRESHOLD) {
                    double scale = 1.0 / max_val;
                    Z = Z * T(scale);
                }
            }

            inLiquidMode = true;

        } else if (inLiquidMode && currentLayerIsLiquid) {
            // Fluid to Fluid: 2x2 propagation
            Eigen::Matrix<T, 2, 2> B_liq = computeLayerMatrixLiquid(layers[i], wave);
            Z = B_liq * Z;

            // Scaling
            if (sFactors) {
                double scale = 1.0;
                if (normMode == NormalizationMode::Provided && sIdx) {
                    if (*sIdx < sFactors->size()) scale = (*sFactors)[(*sIdx)++];
                } else {
                    double m = get_magnitude(Z(0)) + get_magnitude(Z(1));
                    if (m > 1e-20) scale = 1.0 / m;
                    if (!sIdx) sFactors->push_back(scale);
                }
                Z = Z * T(scale);
            } else if (normMode == NormalizationMode::VectorNorm) {
                T norm = sqrt(Z(0)*Z(0) + Z(1)*Z(1));
                if (get_magnitude(norm) > 1e-20) {
                    Z = Z / norm;
                }
            } else if (normMode == NormalizationMode::Vertical) {
                T val = Z(0);
                if (get_magnitude(val) > 1e-20) {
                    Z = Z / val;
                }
            } else {
                double max_val = std::max(get_magnitude(Z(0)), get_magnitude(Z(1)));
                const double THRESHOLD = 1e10;
                if (max_val > THRESHOLD) {
                    double scale = 1.0 / max_val;
                    Z = Z * T(scale);
                }
            }

        } else {
            // Fluid to Solid Transition (not typically needed for ocean on top)
            Eigen::Matrix<T, 5, 1> Y_nan;
            Y_nan.setConstant(make_nan<T>());
            return Y_nan;
        }
    }

    // 3. Return result
    if (inLiquidMode) {
        // Map 2D fluid state to 5D result
        // For a fluid free surface, the default secular condition is Tzz = 0.
        // The optional surface scale applies an Eulerian-pressure diagnostic
        // correction only when explicitly requested.
        // Initialize with zero but preserve AD size if applicable
        Eigen::Matrix<T, 5, 1> Y_result;
        for(int j=0; j<5; ++j) Y_result(j) = Z(0) * T(0.0);
        T surface_pressure = Z(1);
        if (!layers.empty() && isLiquidLayer(layers.front())) {
            T surface_gravity = layers.front().gravity * layers.front().gravity_surface_scale;
            if (get_magnitude(surface_gravity) > 0.0) {
                surface_pressure = Z(1) - layers.front().rho * surface_gravity * Z(0);
            }
        }

        if (normMode == NormalizationMode::VectorNorm || normMode == NormalizationMode::Vertical || sFactors) {
             // In these modes, the vector is already normalized at the last layer
             Y_result(I14) = Z(0);
             Y_result(I24) = surface_pressure;
        } else {
            // Traditional normalization by displacement magnitude for scale-invariance
            double disp_mag = get_magnitude(Z(0));
            if (disp_mag > 1e-30) {
                Y_result(I14) = Z(0) / disp_mag;
                Y_result(I24) = surface_pressure / disp_mag;
            } else {
                Y_result(I14) = Z(0);
                Y_result(I24) = surface_pressure;
            }
        }
        return Y_result;
    } else {
        // Return solid 5D vector
        // Scale by |Y_14| when its magnitude is large enough for normalization.
        double i14_mag = get_magnitude(Y(I14));
        if (i14_mag > 1e-30) {
            Y = Y / T(i14_mag);
        }
        return Y;
    }
}

#if defined(DISPER26_EXPERIMENTAL_REAL_RAYLEIGH) && DISPER26_EXPERIMENTAL_REAL_RAYLEIGH
// Keep the large experimental Rayleigh body out of the shared dispatcher's
// inlining budget. Otherwise enabling it also slows the unchanged Love path.
EIGEN_DONT_INLINE inline double calculateRayleighPhaseValueRealDouble(
    const std::vector<PhysicalParameters<double>>& layers,
    const std::vector<double>& thicknesses,
    const PhysicalParameters<double>& halfSpaceParams,
    double omega, double phaseVelocity
) {
    return calculateRayleighDispersion<double,true>(
        layers, thicknesses, halfSpaceParams, omega, phaseVelocity)(I24);
}
#endif

namespace disper26::psv::coupled {

inline double rayleigh_phase_value(
    const std::vector<PhysicalParameters<double>>& layers,
    const std::vector<double>& thicknesses,
    const PhysicalParameters<double>& halfSpaceParams,
    double omega,
    double phaseVelocity
) {
    if (cowling_ocean(layers,halfSpaceParams)) {
        return cowling_secular(
            {layers,thicknesses,halfSpaceParams},omega,phaseVelocity);
    }
#if defined(DISPER26_EXPERIMENTAL_REAL_RAYLEIGH) && DISPER26_EXPERIMENTAL_REAL_RAYLEIGH
    return calculateRayleighPhaseValueRealDouble(
        layers, thicknesses, halfSpaceParams, omega, phaseVelocity);
#else
    return calculateRayleighDispersion(
        layers, thicknesses, halfSpaceParams, omega, phaseVelocity)(I24);
#endif
}

} // namespace disper26::psv::coupled
