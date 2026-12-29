#pragma once

#include "solid/elastic.hpp"
#include "solid/subspace.hpp"
#include "fluid/acoustic.hpp"

namespace disper26::psv {

// Keep the halfspace, finite-layer and decaying-subspace operations together.
// Selecting the fluid propagator is independent of the solid formulation.
struct ElasticSolid {
    template<class T>
    static auto initial(const PhysicalParameters<T>& p, const WaveVariables<T>& v,
                        double* roundoff_scale = nullptr) {
        return computeInitialVector(p, v, roundoff_scale);
    }

    template<bool RealFiniteLayers = false, class T>
    static auto reduced(const PhysicalParameters<T>& p, const WaveVariables<T>& v,
                        bool acoustic_match = false) {
        if constexpr (RealFiniteLayers && std::is_same_v<T, double>)
            return computeRayleighReducedPropagatorRealOrComplex(p, v, acoustic_match);
        else
            return computeRayleighReducedPropagatorEntire(p, v, acoustic_match);
    }

    static auto generator(const Material& p, double omega, double k) {
        return computeRayleighReducedGeneratorSolid(p, omega, k);
    }

    template<class T>
    static auto state(const PhysicalParameters<T>& p, const WaveVariables<T>& v,
                      bool acoustic_match = false) {
        return computeRayleighStatePropagatorEntire(p, v, acoustic_match);
    }

    static Plane subspace(const Stack& m, double w, double c, bool save = false) {
        return propagate(m, w, c, save);
    }
};

using SolidPropagation = ElasticSolid;

} // namespace disper26::psv

// --- Explicit 4x4 Layer Matrix for VTI Rayleigh (P-SV) ---
// Based on formulas provided in docs/compound_matrix.md
// Verified to limit correctly to small z and be consistent with Disper26 variables.

template <typename T>
Eigen::Matrix<std::complex<T>, 4, 4> computeLayerMatrixP_SV_Explicit(
    const PhysicalParameters<T>& p,
    const WaveVariables<T>& v_var
) {
    return disper26::psv::SolidPropagation::state(p, v_var);
}
