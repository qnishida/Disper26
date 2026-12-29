#pragma once

#include "secular.hpp"

namespace disper26::psv::coupled {

// Surface w=1, Tzz=0. Choose the better conditioned endpoint equation
// and interpolate between the two ends with scaled sinh ratios.
struct WaterTrace {
    double h, nu, scale;
    Vec bed;
    WaterTrace(const Stack& m,double w,double c,const Plane& plane) {
        const Ocean o(m,w);
        h=o.h;
        const double t=o.coordinate(c);
        nu=std::sqrt((w/c)*(w/c)+o.q*t);
        const double a=o.g/(c*c), b=(o.q-(w/c)*(w/c))/o.rw2;
        const double sh=-std::expm1(-2*nu*h)/(2*nu);
        const double ch=(1+std::exp(-2*nu*h))/2;
        const Vec v=plane.bed();
        const double u=(ch+a*sh)*v[0], p=b*sh*v[1];
        // Upward extrapolation cancels on a bed-localized wave. The
        // inverse propagator gives T_b=-rho*w^2*t*sinh(nu*h)/nu
        // directly, but loses relative accuracy as t approaches zero.
        const double up=std::abs(u+p)/(std::abs(u)+std::abs(p));
        const double down=std::abs(t)/(1+std::abs(t))*
                          std::abs(v[1])/plane.determinant_scale();
        if (down>up)
            scale=(-o.rw2*t*sh/v[1])*std::exp(nu*h);
        else
            scale=std::exp(-nu*h)/(u+p);
        if (!std::isfinite(scale))
            throw std::runtime_error("Unresolved surface normalization in the Cowling ocean");
        bed=scale*v;
    }
    double shape(double d) const {
        return std::exp(-nu*(h-d))*std::expm1(-2*nu*d)/std::expm1(-2*nu*h);
    }
};

inline std::vector<RayleighEigenfunctionPoint<double>> eigenfunctions(
        const Stack& m,double w,double c) {
    const auto plane=SolidPropagation::subspace(m,w,c,true);
    const WaterTrace trace(m,w,c,plane);
    std::vector<RayleighEigenfunctionPoint<double>> points;
    double d=0;
    for (int i=0;i<m.first;++i) {
        const auto& f=m.layers[i];
        auto fluid=[&]() {
            const double uz=trace.shape(m.water-d)+trace.bed[0]*trace.shape(d);
            const double t=trace.bed[1]*trace.shape(d);
            const double ur=(gravity(f)*uz-t/f.rho)/(w*c);
            points.push_back({d,ur,uz,t,0.,true});
        };
        fluid();
        d+=m.h[i];
        fluid();
    }
    points.push_back({d,trace.bed[2],trace.bed[0],trace.bed[1],0.});
    Pair coeff=trace.scale*plane.free_shear();
    for (auto it=plane.slabs.rbegin();it!=plane.slabs.rend();++it) {
        coeff=it->r.triangularView<Eigen::Upper>().solve(coeff);
        if (it+1!=plane.slabs.rend() && (it+1)->index==it->index) continue;
        const Vec y=it->bottom*coeff;
        d+=m.h[it->index];
        points.push_back({d,y[2],y[0],it->scale*y[1],it->scale*y[3]});
    }
    return points;
}

} // namespace disper26::psv::coupled

template <typename T>
struct RayleighVirtualLayerModel {
    std::vector<PhysicalParameters<T>> layers;
    std::vector<T> thicknesses;
    std::vector<int> original_layer_index;
    std::vector<int> splits_per_original_layer;
};

inline constexpr int rayleigh_max_virtual_splits = 64;
// Match the propagation-distance guard used by the solid subspace and AdMesh.
// Private analytical integration can require more steps than sampled output.
inline constexpr int rayleigh_energy_max_splits = 1'000'000;

template <typename T>
int computeAdaptiveRayleighSplitCount(
    const PhysicalParameters<T>& layer,
    const T& thickness,
    const T& omega,
    int min_subdivisions = 1,
    int max_virtual_splits = rayleigh_max_virtual_splits,
    double max_solid_step = std::numeric_limits<double>::infinity()
) {
    int min_steps = std::max(1, min_subdivisions);
    double h = get_scalar_val(thickness);
    double omega_val = std::abs(get_scalar_val(omega));
    if (!(h > 0.0) || !(omega_val > 0.0)) return min_steps;

    double rho = std::abs(get_scalar_val(layer.rho));
    double c44 = std::abs(get_scalar_val(layer.c44));
    if (!(rho > 0.0) || !(c44 > 1e-12)) return min_steps;

    double vs = layer.vs();
    if (!std::isfinite(vs) || !(vs > 0.0)) return min_steps;

    double period = 2.0 * M_PI / omega_val;
    double dz_target = std::min(0.5 * vs * period, max_solid_step);
    if (!std::isfinite(dz_target) || !(dz_target > 0.0)) return min_steps;

    const double required = std::ceil(h / dz_target);
    if (required > max_virtual_splits) {
        if (std::isfinite(max_solid_step))
            throw std::length_error("Excessive Rayleigh energy subdivision count");
        return std::max(1, max_virtual_splits);
    }
    int adaptive_steps = static_cast<int>(required);
    adaptive_steps = std::max(min_steps, adaptive_steps);
    return std::clamp(adaptive_steps, 1, std::max(1, max_virtual_splits));
}

template <typename T>
RayleighVirtualLayerModel<T> buildAdaptiveRayleighVirtualLayers(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const T& omega,
    int min_subdivisions = 1,
    int max_virtual_splits = rayleigh_max_virtual_splits,
    double max_solid_step = std::numeric_limits<double>::infinity(),
    std::vector<int>* sample_stride = nullptr
) {
    RayleighVirtualLayerModel<T> out;
    out.splits_per_original_layer.resize(layers.size(), 1);
    out.layers.reserve(layers.size() * std::max(1, min_subdivisions));
    out.thicknesses.reserve(layers.size() * std::max(1, min_subdivisions));
    out.original_layer_index.reserve(layers.size() * std::max(1, min_subdivisions));

    for (size_t i = 0; i < layers.size(); ++i) {
        int nsplit = computeAdaptiveRayleighSplitCount(
            layers[i], thicknesses[i], omega, min_subdivisions, max_virtual_splits, max_solid_step);
        if (sample_stride) {
            // Refine the reconstruction internally, preserving the requested
            // output depths, including duplicate fluid/solid interface points.
            const int samples = computeAdaptiveRayleighSplitCount(
                layers[i], thicknesses[i], omega, min_subdivisions);
            const int stride = 1 + (nsplit - 1) / samples;
            sample_stride->push_back(stride);
            nsplit = samples * stride;
        }
        out.splits_per_original_layer[i] = nsplit;
        T h_sub = thicknesses[i] / T(nsplit);
        for (int j = 0; j < nsplit; ++j) {
            out.layers.push_back(layers[i]);
            out.thicknesses.push_back(h_sub);
            out.original_layer_index.push_back(static_cast<int>(i));
        }
    }
    return out;
}

// In a slow interface mode, Vs*T/2 in the underlying fast crust can be
// many horizontal wavelengths. Bound k*dz by pi between projections onto
// the decaying solid subspace, as for the analytical energy and K_g.
template <typename T>
RayleighVirtualLayerModel<T> buildRayleighStateMesh(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses, const T& omega, const T& c,
    int samples, std::vector<int>* sample_stride = nullptr
) {
    if (disper26::psv::fluid::acoustic_ocean(layers))
        return buildAdaptiveRayleighVirtualLayers(layers, thicknesses, omega, samples,
            rayleigh_energy_max_splits, M_PI * get_scalar_val(c) / get_scalar_val(omega),
            sample_stride);
    return buildAdaptiveRayleighVirtualLayers(layers, thicknesses, omega, samples);
}

// Compute Eigenfunctions (Robust 4x4 Upward Match + Downward Integration)
// Compute Rayleigh Eigenfunctions (Stabilized Two-Pass Method)
template <typename T>
std::vector<RayleighEigenfunctionPoint<T>> computeRayleighEigenfunctions(
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity,
    int numSubLayers = 10,
    int max_virtual_splits = rayleigh_max_virtual_splits,
    double max_solid_step = std::numeric_limits<double>::infinity()
) {
    using CT = std::complex<T>;
    using Vector5 = Eigen::Matrix<CT, 5, 1>;
    std::vector<RayleighEigenfunctionPoint<T>> results;
    if (isLiquidLayer(halfSpaceParams)) {
        throw std::runtime_error("Rayleigh eigenfunctions do not support a liquid half-space.");
    }

    std::vector<int> sample_stride;
    auto virtual_layers = max_virtual_splits == rayleigh_max_virtual_splits &&
                          !std::isfinite(max_solid_step)
        ? buildRayleighStateMesh(layers, thicknesses, omega, phaseVelocity,
                                 numSubLayers, &sample_stride)
        : buildAdaptiveRayleighVirtualLayers(
            layers, thicknesses, omega, numSubLayers, max_virtual_splits, max_solid_step);
    const auto& trace_layers = virtual_layers.layers;
    const auto& trace_thicknesses = virtual_layers.thicknesses;
    const int top_liquid_count = countTopLiquidLayersOrThrow(trace_layers);
    if constexpr (std::is_same_v<T,double>) {
        if (disper26::psv::coupled::gravity_range(layers,halfSpaceParams,omega,phaseVelocity))
            return disper26::psv::coupled::eigenfunctions(
                {trace_layers,trace_thicknesses,halfSpaceParams},omega,phaseVelocity);
    }

    T k = omega / phaseVelocity;
    WaveVariables<T> wave;
    wave.omega = omega;
    wave.k = k;
    wave.z = make_zero_like(omega);

    if (top_liquid_count > 0) {
        const bool acoustic = disper26::psv::fluid::acoustic_ocean(layers) != 0;
        const int solid_count = static_cast<int>(trace_layers.size()) - top_liquid_count;
        std::vector<PhysicalParameters<T>> solid_layers;
        std::vector<T> solid_thicknesses;
        solid_layers.reserve(std::max(0, solid_count));
        solid_thicknesses.reserve(std::max(0, solid_count));
        for (int i = top_liquid_count; i < static_cast<int>(trace_layers.size()); ++i) {
            solid_layers.push_back(trace_layers[i]);
            solid_thicknesses.push_back(trace_thicknesses[i]);
        }

        std::vector<Vector5> interfaceMinors(solid_layers.size() + 1);
        Vector5 Y_curr = disper26::psv::SolidPropagation::initial(halfSpaceParams, wave);
        double max_val = 0.0;
        for (int m = 0; m < 5; ++m) max_val = std::max(max_val, std::abs(Y_curr(m)));
        if (max_val > 0.0) Y_curr /= T(max_val);
        interfaceMinors[solid_layers.size()] = Y_curr;

        for (int i = static_cast<int>(solid_layers.size()) - 1; i >= 0; --i) {
            wave.z = solid_thicknesses[i];
            Eigen::Matrix<CT, 5, 5> Qshifted = disper26::psv::SolidPropagation::reduced(
                solid_layers[i], wave, acoustic);
            Y_curr = Qshifted * Y_curr;
            max_val = 0.0;
            for (int m = 0; m < 5; ++m) max_val = std::max(max_val, std::abs(Y_curr(m)));
            if (max_val > 1e-20) Y_curr /= T(max_val);
            else Y_curr.setZero();
            interfaceMinors[i] = Y_curr;
        }

        Eigen::Matrix<CT, 2, 1> fluid_state;
        fluid_state(0) = CT(T(1.0));
        T surface_gravity = trace_layers.front().gravity * trace_layers.front().gravity_surface_scale;
        T surface_coeff = trace_layers.front().rho * surface_gravity;
        fluid_state(1) = CT(surface_coeff) * fluid_state(0);

        T currentDepth = T(0.0);
        auto push_fluid_point = [&](const PhysicalParameters<T>& layer) {
            CT uz = fluid_state(0);
            CT szz = fluid_state(1);
            CT ur = computeFluidHorizontalDisplacement<T>(layer, uz, szz, omega, phaseVelocity);
            results.push_back({currentDepth, ur, uz, szz, CT(T(0.0)), true});
        };

        push_fluid_point(trace_layers.front());
        for (int i = 0; i < top_liquid_count; ++i) {
            wave.z = -trace_thicknesses[i];
            auto B_liq = computeLayerMatrixLiquid(trace_layers[i], wave);
            Eigen::Matrix<CT, 2, 1> next_state;
            next_state(0) = toComplex(B_liq(0,0)) * fluid_state(0) + toComplex(B_liq(0,1)) * fluid_state(1);
            next_state(1) = toComplex(B_liq(1,0)) * fluid_state(0) + toComplex(B_liq(1,1)) * fluid_state(1);
            fluid_state = next_state;
            currentDepth += trace_thicknesses[i];
            push_fluid_point(trace_layers[i]);
            if (i + 1 < top_liquid_count) {
                push_fluid_point(trace_layers[i + 1]);
            }
        }

        Vector5 Y_seabed = interfaceMinors[0];
        CT uz = fluid_state(0);
        CT szz = fluid_state(1);

        CT ur = CT(T(0.0));
        if (std::abs(Y_seabed(I12)) > 1e-15) {
            ur = (szz * Y_seabed(I13) - uz * Y_seabed(I23)) / Y_seabed(I12);
        } else if (std::abs(Y_seabed(I14)) > 1e-15) {
            // szr = 0 at the seabed, so ur*M14 + uz*M12 = szr*M13 = 0.
            ur = -uz * Y_seabed(I12) / Y_seabed(I14);
        }
        Eigen::Matrix<CT, 4, 1> state;
        state << uz, szz, ur, CT(T(0.0));
        results.push_back({currentDepth, state(2), state(0), state(1), state(3)});

        int since_sample = 0;
        for (int i = 0; i < solid_count; ++i) {
            wave.z = -solid_thicknesses[i];
            state = disper26::psv::SolidPropagation::state(solid_layers[i], wave, acoustic) * state;
            currentDepth += solid_thicknesses[i];

            Vector5 Y_local = interfaceMinors[i + 1];
            CT M13 = Y_local(I13);
            if (std::abs(M13) > 1e-15) {
                CT M12 = Y_local(I12);
                CT M23 = Y_local(I23);
                CT M14 = Y_local(I14);
                CT ur_local = state(2);
                CT uz_local = state(0);
                state(1) = (uz_local * M23 + ur_local * M12) / M13;
                state(3) = (ur_local * M14 + uz_local * M12) / M13;
            }
            if (!sample_stride.empty()) {
                const int layer = virtual_layers.original_layer_index[top_liquid_count + i];
                if (++since_sample < sample_stride[layer]) continue;
                since_sample = 0;
            }
            results.push_back({currentDepth, state(2), state(0), state(1), state(3)});
        }

        return results;
    }

    // --- Step 1: Upward Pass (Store Minors at Interfaces) ---
    // We store Y at the TOP of each layer.
    // Indexing: layers[0] is top layer. halfSpace is below layers[N-1].
    // We iterate from Bottom up.
    // interfaceMinors[i] stores Y at TOP of layer i.
    // interfaceMinors[N] stores Y at Top of Halfspace (Bottom of layer N-1).
    std::vector<Vector5> interfaceMinors(trace_layers.size() + 1);

    // Bottom (Halfspace) Minor Vector
    Vector5 Y_curr = disper26::psv::SolidPropagation::initial(halfSpaceParams, wave);

    // Normalize
    double max_val = 0.0;
    for(int m=0; m<5; ++m) max_val = std::max(max_val, std::abs(Y_curr(m)));
    if(max_val > 0) Y_curr /= T(max_val);

    interfaceMinors[trace_layers.size()] = Y_curr;

    // Propagate Up
    for (int i = static_cast<int>(trace_layers.size()) - 1; i >= 0; --i) {
        wave.z = trace_thicknesses[i];
        Eigen::Matrix<CT, 5, 5> Qshifted = disper26::psv::SolidPropagation::reduced(trace_layers[i], wave);
        Y_curr = Qshifted * Y_curr;

        // Normalize
        max_val = 0.0;
        for(int m=0; m<5; ++m) max_val = std::max(max_val, std::abs(Y_curr(m)));
        if(max_val > 1e-20) Y_curr /= T(max_val);
        else Y_curr.setZero();

        interfaceMinors[i] = Y_curr;
    }

    // --- Step 2: Surface Initial Condition ---
    Vector5 Y_surf = interfaceMinors[0];

    // Two equivalent traction-free states: [Y_14,0,-Y_12,0] and
    // [-Y_12,0,Y_23,0]. Choose the larger pivot so neither a horizontal nor
    // a vertical displacement zero collapses the initial state to 0/0.
    const bool vertical_pivot = std::abs(Y_surf(I14)) >= std::abs(Y_surf(I23));
    CT ur_surf = vertical_pivot ? -Y_surf(I12) : Y_surf(I23);
    CT uz_surf = vertical_pivot ? Y_surf(I14) : -Y_surf(I12);

    // Initial State (uz, szz, ur, szr)
    Eigen::Matrix<CT, 4, 1> state;
    state << uz_surf, CT(0.0), ur_surf, CT(0.0);

    // Check normalization
    if (std::abs(ur_surf) < 1e-20 && std::abs(uz_surf) < 1e-20) {
         state << CT(1.0), CT(0.0), CT(1.0), CT(0.0); // Dummy fallback
    } else {
        if (std::abs(uz_surf) > std::abs(ur_surf)) state /= uz_surf;
        else state /= ur_surf;
    }

    // --- Step 3: Downward Pass ---
    T currentDepth = T(0.0);
    results.push_back({currentDepth, state(2), state(0), state(1), state(3)}); // {depth, ur, uz, szz, szr}

    for (size_t i = 0; i < trace_layers.size(); ++i) {
        wave.z = -trace_thicknesses[i]; // Downward
        state = computeLayerMatrixP_SV_Explicit(trace_layers[i], wave) * state;
        currentDepth += trace_thicknesses[i];

        // Reconstruct the tractions from the stored minors when Y_13 is a usable
        // pivot to suppress growth of roundoff errors in the downward pass.
        Vector5 Y_local = interfaceMinors[i+1];
        CT M13 = Y_local(I13);
        if (std::abs(M13) > 1e-15) {
            CT M12 = Y_local(I12);
            CT M23 = Y_local(I23);
            CT M14 = Y_local(I14);

            CT ur = state(2); // y3
            CT uz = state(0); // y1

            CT szz_recon = (uz * M23 + ur * M12) / M13;
            CT szr_recon = (ur * M14 + uz * M12) / M13;

            state(1) = szz_recon;
            state(3) = szr_recon;
        }
        results.push_back({currentDepth, state(2), state(0), state(1), state(3)});
    }

    return results;
}
