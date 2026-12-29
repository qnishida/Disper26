#pragma once

#include "eigenfunctions.hpp"

// Eigenfunction state at a depth point (CT-compatible)
template <typename T>
struct RayleighStatePoint {
    T depth;
    typename ComplexType<T>::type ur, uz, szz, szr;
};

// CT-compatible 4×4 PSV layer matrix (uses ComplexType instead of std::complex)
template <typename T>
Eigen::Matrix<typename ComplexType<T>::type, 4, 4> computeLayerMatrixP_SV_CT(
    const PhysicalParameters<T>& p,
    const WaveVariables<T>& v_var
) {
    return disper26::psv::SolidPropagation::state(p, v_var);
}

// Propagate Rayleigh eigenfunctions (CT-compatible version)
// Returns eigenfunction at all sublayer boundaries.
template <typename T>
std::vector<RayleighStatePoint<T>> propagateRayleighEigenstates(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega, T phaseVelocity,
    int numSubLayers = 10,
    bool useAdaptiveSplit = true
) {
    using CT = typename ComplexType<T>::type;
    using Vector5 = Eigen::Matrix<T, 5, 1>;
    std::vector<RayleighStatePoint<T>> results;
    RayleighVirtualLayerModel<T> mesh;
    const std::vector<PhysicalParameters<T>>* trace_layers = &layers;
    const std::vector<T>* trace_thicknesses = &thicknesses;
    if (useAdaptiveSplit) {
        mesh = buildRayleighStateMesh(layers, thicknesses, omega, phaseVelocity, numSubLayers);
        trace_layers = &mesh.layers;
        trace_thicknesses = &mesh.thicknesses;
    }
    if (isLiquidLayer(halfSpaceParams)) {
        throw std::runtime_error("Rayleigh eigenstates do not support a liquid half-space.");
    }

    T k = omega / phaseVelocity;
    WaveVariables<T> wave;
    // Keep prescribed boundary values in the same derivative space as the wave.
    const T zero = make_zero_like(k);
    const CT ct_zero = toComplex(zero);
    wave.omega = omega; wave.k = k; wave.z = zero;

    const int top_liquid_count = countTopLiquidLayersOrThrow(*trace_layers);
    if (top_liquid_count > 0) {
        const int solid_count = static_cast<int>(trace_layers->size()) - top_liquid_count;
        // Equal steps within one original solid layer have identical
        // propagators and AD seeds. Never reuse across input boundaries.
        auto same_layer = [&](int i, int j) {
            return useAdaptiveSplit && mesh.original_layer_index[i] == mesh.original_layer_index[j];
        };
        std::vector<Vector5> interfaceMinors(solid_count + 1);
        Vector5 Y_curr = disper26::psv::SolidPropagation::initial(halfSpaceParams, wave);
        const bool acoustic = disper26::psv::fluid::acoustic_ocean(layers) != 0;
        const bool fix_amplitude = !std::is_same_v<T,double> && acoustic;
        if (fix_amplitude) disper26::psv::coupled::fix_minor_amplitude(Y_curr);
        double max_val = 0.0;
        for (int m = 0; m < 5; ++m) max_val = std::max(max_val, get_magnitude(Y_curr(m)));
        if (max_val > 0.0) Y_curr /= T(max_val);
        interfaceMinors[solid_count] = Y_curr;

        Eigen::Matrix<T,5,5> Qshifted;
        for (int i = solid_count - 1; i >= 0; --i) {
            const int j = top_liquid_count + i;
            if (i == solid_count-1 || !same_layer(j, j+1)) {
                wave.z = (*trace_thicknesses)[j];
                Qshifted = disper26::psv::SolidPropagation::reduced((*trace_layers)[j], wave, acoustic);
            }
            Y_curr = Qshifted * Y_curr;
            max_val = 0.0;
            for (int m = 0; m < 5; ++m) max_val = std::max(max_val, get_magnitude(Y_curr(m)));
            if (max_val > 1e-20) Y_curr /= T(max_val);
            else Y_curr.setZero();
            if (fix_amplitude) disper26::psv::coupled::fix_minor_amplitude(Y_curr);
            interfaceMinors[i] = Y_curr;
        }

        Eigen::Matrix<CT, 2, 1> fluid_state;
        fluid_state(0) = toComplex(T(zero + 1.0));
        T surface_gravity = (*trace_layers)[0].gravity * (*trace_layers)[0].gravity_surface_scale;
        T surface_coeff = (*trace_layers)[0].rho * surface_gravity;
        fluid_state(1) = toComplex(surface_coeff) * fluid_state(0);

        T currentDepth = zero;
        auto push_fluid_point = [&](const PhysicalParameters<T>& layer) {
            CT uz = fluid_state(0);
            CT szz = fluid_state(1);
            CT ur = computeFluidHorizontalDisplacement<T>(layer, uz, szz, omega, phaseVelocity);
            results.push_back({currentDepth, ur, uz, szz, ct_zero});
        };

        push_fluid_point((*trace_layers)[0]);
        for (int i = 0; i < top_liquid_count; ++i) {
            wave.z = -(*trace_thicknesses)[i];
            auto B_liq = computeLayerMatrixLiquid((*trace_layers)[i], wave);
            Eigen::Matrix<CT, 2, 1> next_state;
            next_state(0) = toComplex(B_liq(0,0)) * fluid_state(0) + toComplex(B_liq(0,1)) * fluid_state(1);
            next_state(1) = toComplex(B_liq(1,0)) * fluid_state(0) + toComplex(B_liq(1,1)) * fluid_state(1);
            fluid_state = next_state;
            currentDepth = currentDepth + (*trace_thicknesses)[i];
            push_fluid_point((*trace_layers)[i]);
            if (i + 1 < top_liquid_count) {
                push_fluid_point((*trace_layers)[i + 1]);
            }
        }

        Vector5 Y_seabed = interfaceMinors[0];
        CT uz = fluid_state(0);
        CT szz = fluid_state(1);

        CT ur = ct_zero;
        if (get_magnitude(Y_seabed(I12)) > 1e-15) {
            ur = (szz * toComplex(Y_seabed(I13)) - uz * toComplex(Y_seabed(I23))) / toComplex(Y_seabed(I12));
        } else if (get_magnitude(Y_seabed(I14)) > 1e-15) {
            // szr = 0 at the seabed, so ur*M14 + uz*M12 = szr*M13 = 0.
            ur = -uz * toComplex(Y_seabed(I12)) / toComplex(Y_seabed(I14));
        }
        Eigen::Matrix<CT, 4, 1> state;
        state << uz, szz, ur, ct_zero;
        results.push_back({currentDepth, state(2), state(0), state(1), state(3)});

        Eigen::Matrix<CT,4,4> PSV;
        for (int i = 0; i < solid_count; ++i) {
            const int j = top_liquid_count + i;
            if (i == 0 || !same_layer(j, j-1)) {
                wave.z = -(*trace_thicknesses)[j];
                PSV = disper26::psv::SolidPropagation::state((*trace_layers)[j], wave, acoustic);
            }
            Eigen::Matrix<CT, 4, 1> new_state;
            for (int r = 0; r < 4; ++r) {
                new_state(r) = ct_zero;
                for (int c = 0; c < 4; ++c)
                    new_state(r) = new_state(r) + PSV(r,c) * state(c);
            }
            state = new_state;
            currentDepth = currentDepth + (*trace_thicknesses)[j];

            Vector5 Y_local = interfaceMinors[i + 1];
            T M13 = Y_local(I13);
            if (get_magnitude(M13) > 1e-15) {
                T M12 = Y_local(I12);
                T M23 = Y_local(I23);
                T M14 = Y_local(I14);
                CT ur_local = state(2), uz_local = state(0);
                state(1) = (uz_local * toComplex(M23) + ur_local * toComplex(M12)) / toComplex(M13);
                state(3) = (ur_local * toComplex(M14) + uz_local * toComplex(M12)) / toComplex(M13);
            }
            results.push_back({currentDepth, state(2), state(0), state(1), state(3)});
        }

        return results;
    }

    // --- Step 1: Upward Pass (Compound matrix — already CT-compatible) ---
    int N = static_cast<int>(trace_layers->size());
    std::vector<Vector5> interfaceMinors(N + 1);

    Vector5 Y_curr = disper26::psv::SolidPropagation::initial(halfSpaceParams, wave);
    double max_val = 0.0;
    for(int m=0; m<5; ++m) max_val = std::max(max_val, get_magnitude(Y_curr(m)));
    if(max_val > 0) Y_curr /= T(max_val);
    interfaceMinors[N] = Y_curr;

    for (int i = N - 1; i >= 0; --i) {
        wave.z = (*trace_thicknesses)[i];
        auto Qshifted = disper26::psv::SolidPropagation::reduced((*trace_layers)[i], wave);
        Y_curr = Qshifted * Y_curr;
        max_val = 0.0;
        for(int m=0; m<5; ++m) max_val = std::max(max_val, get_magnitude(Y_curr(m)));
        if(max_val > 1e-20) Y_curr /= T(max_val);
        else Y_curr.setZero();
        interfaceMinors[i] = Y_curr;
    }

    // --- Step 2: Surface Initial Condition ---
    Vector5 Y_surf = interfaceMinors[0];
    // Match the stable traction-free pivot in computeRayleighEigenfunctions.
    // The pivot only selects a common normalization, with no physical jump.
    const bool vertical_pivot = get_magnitude(Y_surf(I14)) >= get_magnitude(Y_surf(I23));
    T ur_surf_r = vertical_pivot ? T(-Y_surf(I12)) : Y_surf(I23);
    T uz_surf_r = vertical_pivot ? Y_surf(I14) : T(-Y_surf(I12));

    CT ur_s = toComplex(ur_surf_r);
    CT uz_s = toComplex(uz_surf_r);

    Eigen::Matrix<CT, 4, 1> state;
    state << uz_s, ct_zero, ur_s, ct_zero;  // [uz, szz=0, ur, szr=0]

    double mag_ur = get_magnitude(ur_surf_r);
    double mag_uz = get_magnitude(uz_surf_r);
    if (mag_ur < 1e-20 && mag_uz < 1e-20) {
        const CT ct_one = toComplex(T(zero + 1.0));
        state << ct_one, ct_zero, ct_one, ct_zero;
    } else {
        if (mag_uz > mag_ur) state /= uz_s;
        else state /= ur_s;
    }

    // --- Step 3: Downward Pass ---
    T currentDepth = zero;
    results.push_back({currentDepth, state(2), state(0), state(1), state(3)});

    for (int i = 0; i < N; ++i) {
        wave.z = -(*trace_thicknesses)[i];
        auto PSV = computeLayerMatrixP_SV_CT<T>((*trace_layers)[i], wave);
        Eigen::Matrix<CT, 4, 1> new_state;
        for(int r=0; r<4; ++r) {
            new_state(r) = ct_zero;
            for(int c=0; c<4; ++c)
                new_state(r) = new_state(r) + PSV(r,c) * state(c);
        }
        state = new_state;
        currentDepth = currentDepth + (*trace_thicknesses)[i];

        Vector5 Y_local = interfaceMinors[i+1];
        T M13 = Y_local(I13);
        if (get_magnitude(M13) > 1e-15) {
            T M12 = Y_local(I12);
            T M23 = Y_local(I23);
            T M14 = Y_local(I14);
            CT ur = state(2), uz = state(0);
            CT szz_recon = (uz * toComplex(M23) + ur * toComplex(M12)) / toComplex(M13);
            CT szr_recon = (ur * toComplex(M14) + uz * toComplex(M12)) / toComplex(M13);
            state(1) = szz_recon;
            state(3) = szr_recon;
        }
        results.push_back({currentDepth, state(2), state(0), state(1), state(3)});
    }

    return results;
}
