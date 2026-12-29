#pragma once

#include "../energy_entire.hpp"
#include "../psv/coupled/eigenstates.hpp"
#include "../psv/solid/cowling_halfspace.hpp"
#include "../psv/solid/halfspace_moment.hpp"
#include "../psv/solid/vti_cowling_spectrum.hpp"
#include <utility>
#include <vector>

namespace disper26::gravity {

// Derivatives of phase speed with respect to uniform downward gravity
// in each region, in seconds. The ordinary mode and frequency are fixed.
struct PhaseSensitivity {
    double fluid = 0, solid_layers = 0, halfspace = 0;
    std::vector<double> layers{}; // Finite input layers, from the free surface down.

    double total() const { return fluid+solid_layers+halfspace; }
};

// Use the closed isotropic rates when applicable. Only the halfspace
// properties enter here, even when the finite solid layers are VTI.
inline psv::Mat halfspace_moment(const psv::Material& p,double omega,double k,
                                 psv::Pair displacement) {
    using namespace psv;
    if (p.gravity!=0)
        throw std::invalid_argument("Expected an unloaded halfspace");
    if (!displacement.allFinite())
        throw std::runtime_error("Nonfinite Rayleigh displacement at the halfspace");
    const bool iso=isotropic(p);
    if (!iso) vti_cowling::check_wave(p,omega,k);

    // The Lyapunov residual uses norms of quadratic moments. Remove the
    // arbitrary amplitude before those norms square the entries again.
    int power=0;
    if (displacement.cwiseAbs().maxCoeff()>0)
        cowling::rescale(displacement,power);
    Mat m=iso
        ? cowling::tail_moment(p,isotropic_cowling::halfspace(p,omega,k,0,true),k,displacement)
        : cowling::tail_moment(p,vti_cowling::halfspace(p,omega,k,0,true),k,displacement);
    if (power!=0)
        for (int i=0;i<m.size();++i) m(i)=std::scalbn(m(i),2*power);
    if (!m.allFinite()) throw std::runtime_error("Unrepresentable halfspace moment");
    return m;
}

inline PhaseSensitivity normalize_sensitivity(PhaseSensitivity numerator,
                                               double inertia,double k,double group) {
    // Each mixed moment divided by total inertia has magnitude <= 1/2.
    // Multiplying inertia by frequency first can overflow for trapped modes.
    const double scale=1/(k*group);
    if (!(inertia>0 && std::isfinite(inertia) && scale!=0 && std::isfinite(scale)))
        throw std::runtime_error("Invalid Rayleigh inertia or sensitivity scale");
    auto normalize=[&](double& x) {
        x=(x/inertia)*scale;
        if (!std::isfinite(x))
            throw std::runtime_error("Nonfinite analytical gravity coefficient");
    };
    normalize(numerator.fluid);
    normalize(numerator.solid_layers);
    normalize(numerator.halfspace);
    for (double& x : numerator.layers) normalize(x);
    return numerator;
}

// Internal flat Rayleigh path. The caller supplies an ordinary mode and
// its independently computed group velocity for the energy check.
inline PhaseSensitivity phase_sensitivity(const psv::Stack& stack,double omega,
                                          double c,double group) {
    using namespace psv;
    if (!(omega>0 && c>0 && std::isfinite(omega) && std::isfinite(c) &&
          stack.hs.gravity==0 && !isLiquidLayer(stack.hs)))
        throw std::invalid_argument("Invalid ordinary Rayleigh reference");
    if (!std::isfinite(group) || group==0)
        throw std::runtime_error("Expected a finite nonzero Rayleigh reference group velocity");
    const double k=omega/c;
    if (!(k>0 && std::isfinite(k) && std::isfinite(M_PI*c/omega)))
        throw std::runtime_error("Unrepresentable Rayleigh wavenumber or wavelength");
    for (size_t i=0;i<stack.layers.size();++i)
        if (!(stack.layers[i].gravity==0 && stack.h[i]>0 && std::isfinite(stack.h[i])))
            throw std::invalid_argument("Expected finite layers without gravity");

    // Match the analytical energy mesh, including the bound k*dz <= pi
    // for solid state reconstruction. Each interval is integrated exactly.
    const auto mesh=buildAdaptiveRayleighVirtualLayers(stack.layers,stack.h,omega,1,
        rayleigh_energy_max_splits,M_PI*c/omega);
    const auto states=propagateRayleighEigenstates<double>(mesh.layers,mesh.thicknesses,
        stack.hs,omega,c,1,false);
    const bool acoustic_match=fluid::acoustic_ocean(stack.layers)>0;
    double inertia=0,flux=0;
    PhaseSensitivity numerator{};
    numerator.layers.resize(stack.layers.size());
    auto accumulate=[&](const Material& p,const Mat& m) {
        inertia+=p.rho*(m(0,0)+m(2,2));
        flux+=(p.c11-p.c13*p.c13/p.c33)*m(2,2)+(m(0,3)-p.c13/p.c33*m(1,2))/k;
        return p.rho*m(0,2);
    };
    size_t cursor=0;
    for (size_t i=0;i<mesh.layers.size();++i) {
        const auto& p=mesh.layers[i];
        const double h=mesh.thicknesses[i];
        const auto& y=states.at(cursor++);
        // Accumulate by input layer alongside the original regional sums.
        // Summing rounded layer coefficients later would change their order.
        auto& layer=numerator.layers[mesh.original_layer_index[i]];
        if (isLiquidLayer(p)) {
            // At zero gravity ur = -k*Tzz/(rho*omega^2).
            std::complex<double> uu,ut,tt;
            disper26_energy::fluid_moments(p,h,omega,k,y.uz,y.szz,uu,ut,tt);
            const double a=k/(p.rho*omega*omega);
            inertia+=p.rho*(uu.real()+a*a*tt.real());
            flux+=a*tt.real()/k;
            const double term=p.rho*a*ut.real();
            numerator.fluid-=term;
            layer-=term;
            ++cursor; // Both one-sided states are stored at the interface.
        } else {
            Eigen::Matrix4cd m;
            disper26_energy::rayleigh_moments(p,h,omega,k,{y.uz,y.szz,y.ur,y.szr},m,acoustic_match);
            const double term=accumulate(p,m.real());
            numerator.solid_layers+=term;
            layer+=term;
        }
    }
    // The decaying displacement pair has integral M satisfying
    // D M + M D^T = u u^T. Lift M to the same state as finite layers.
    const auto& y=states.at(cursor);
    numerator.halfspace=accumulate(stack.hs,halfspace_moment(stack.hs,omega,k,
        Pair(y.uz.real(),y.ur.real())));
    const auto result=normalize_sensitivity(std::move(numerator),inertia,k,group);
    // Use the same relative group-speed target as the local Rayleigh tests.
    if (!(std::isfinite(result.total()) &&
          std::abs((flux/inertia)/c-group)<=1.e-9*std::abs(group)))
        throw std::runtime_error("Unresolved analytical gravity integral");
    return result;
}

} // namespace disper26::gravity
