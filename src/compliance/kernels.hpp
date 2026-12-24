#pragma once

#include "../psv/coupled/external_gravity.hpp"
#include "solid.hpp"

// Material derivatives at fixed frequency. None of the following uses AD
// through the eigenvalue search or finite differences of material parameters.
namespace disper26::compliance {
using psv::fluid::gravity;
using psv::coupled::Branch;
using psv::coupled::Root;

struct AcousticResponse { double ratio, slope; };

inline AcousticResponse acoustic(const Material& f,double h,double w,double c) {
    const double x2=(w*h)*(w*h)*(f.rho/f.c33-1/(c*c));
    double xcot, factor;
    if (std::abs(x2)<1.e-3) {
        // Through X^8 for the derivative. The omitted term is below
        // binary64 roundoff on this interval, on either side of cutoff.
        xcot=1-x2*(1./3+x2*(1./45+x2*(2./945+x2*(1./4725+x2*2./93555))));
        factor=2./3+x2*(4./45+x2*(12./945+x2*(8./4725+x2*20./93555)));
    } else if (x2<0) {
        const double x=std::sqrt(-x2), coth=1/std::tanh(x);
        xcot=x*coth;
        factor=coth/x-4*std::exp(-2*x)/std::pow(-std::expm1(-2*x),2);
    } else {
        const double x=std::sqrt(x2), s=std::sin(x), cot=std::cos(x)/s;
        if (std::abs(s)<=64*eps*x)
            throw std::domain_error("Seabed pressure node in the water column");
        xcot=x*cot;
        factor=1/(s*s)-cot/x;
    }
    return {-xcot/(f.rho*h*w*w),h*factor/(f.rho*c*c*c)};
}

struct KernelSet {
    Eigen::MatrixXd c, ratio, eta, x;
};
struct Result {
    psv::coupled::Solution solution;
    double k, ratio, eta, condition, solid_slope;
    std::vector<double> depth;
    std::vector<int> index;
    KernelSet points, layers;
};

// Derivatives are with respect to c on the supplied Rayleigh branch and
// log(t) on the external branch. Keep the coordinate from the original solve.
struct WaterResponse {
    Root root;
    double cx, rfx, ratio;
};

inline WaterResponse water_response(const Stack& m,double w,Branch branch,
                                    std::optional<double> velocity) {
    if (branch==Branch::ExternalGravity) {
        if (velocity || !psv::coupled::cowling_ocean(m.layers,m.hs))
            throw std::invalid_argument("external_gravity requires positive fluid Cowling gravity and no phase_velocity");
        const auto gravity_root=psv::coupled::external_root(m,w);
        return {gravity_root.root,gravity_root.cx,gravity_root.rfx,0.};
    }
    const auto& f=m.layers.front();
    if (gravity(f)!=0 || !velocity || !(*velocity>0 && *velocity<m.hs.vs()))
        throw std::invalid_argument("rayleigh requires zero fluid gravity and a trapped phase_velocity");
    const auto water=acoustic(f,m.water,w,*velocity);
    return {{Branch::Rayleigh,w,*velocity,std::nullopt,0.,0},1.,water.slope,water.ratio};
}

inline Result compute(const Stack& m,double w,Branch branch,
                      std::optional<double> velocity,const std::vector<double>& depths) {
    // Low-level callers can edit each stiffness independently. Reject
    // nonfinite fields before using a stiffness as a comparison scale.
    auto check_material=[](const Material& p) {
        for (double v : {p.rho,p.c11,p.c33,p.c13,p.c44,p.c66,
                         p.gravity,p.gravity_internal_scale,p.gravity_surface_scale})
            if (!std::isfinite(v))
                throw std::invalid_argument("Material fields must be finite");
    };
    check_material(m.hs);
    for (const auto& p : m.layers) check_material(p);
    if (!(w>0 && std::isfinite(w)) || m.first!=1 ||
        !isotropic(m.hs) || m.hs.gravity!=0)
        throw std::invalid_argument("Expected positive omega, one surface ocean and an isotropic solid halfspace");
    const auto& f=m.layers[0];
    if (!(f.rho>0 && f.c11>0 && f.c33>0 && f.c44==0 && f.c66==0) ||
        f.gravity*f.gravity_surface_scale!=0 || !std::isfinite(gravity(f)))
        throw std::invalid_argument("Expected an acoustic layer with positive density and bulk modulus, zero shear moduli and zero surface correction");
    for (size_t i=0;i<m.layers.size();++i) {
        if (!(m.h[i]>0 && std::isfinite(m.h[i])) ||
            (i && (!isotropic(m.layers[i]) || m.layers[i].gravity!=0)))
            throw std::invalid_argument("Expected positive layer thicknesses and isotropic solids without gravity");
    }
    double last=-1;
    for (double z:depths) {
        if (!(z>=0 && z>last && std::isfinite(z)))
            throw std::invalid_argument("Depths must be strictly increasing finite distances below the seabed");
        last=z;
    }
    auto water=water_response(m,w,branch,velocity);
    auto& root=water.root;
    const double cx=water.cx, rfx=water.rfx, rf=water.ratio;
    const double c=root.c, k=w/c;
    Result out{};
    auto s=forced(m,w,c,SolidPropagation::subspace(m,w,c,true),depths);
    const double denom=s.slope*cx+rfx;
    const double scale=std::abs(s.slope*cx)+std::abs(rfx);
    if (!std::isfinite(denom) || std::abs(denom)<=128*eps*scale)
        throw std::domain_error("Ill-conditioned or repeated compliance root");
    out.condition=scale/std::abs(denom);
    out.solid_slope=s.slope;
    out.ratio=s.bed[0];
    out.eta=-k*out.ratio;
    out.k=k;
    if (root.branch==Branch::Rayleigh) {
        // Near a dry pole the slope diverges faster than the mismatch,
        // making the Newton correction spuriously small. Also check the
        // water boundary equation, scaled by the two displacements and
        // the unit-pressure acoustic scale (finite at a displacement zero).
        root.residual=std::abs((out.ratio-rf)/(c*denom));
        const double water_scale=1/(f.rho*m.water*w*w);
        const double amplitude=std::max({water_scale,std::abs(out.ratio),std::abs(rf)});
        if (!(root.residual<=1.e-8 && std::abs(out.ratio-rf)<=1.e-8*amplitude))
            throw std::invalid_argument("phase_velocity does not satisfy the coupled Rayleigh equation");
    }
    const auto mode=psv::coupled::coupled_mode_index(m,w,c);
    if (!mode) throw std::runtime_error("Cannot certify a single coupled mode");
    out.solution={root,*mode};
    out.depth=std::move(s.depths);
    out.index=std::move(s.indices);
    auto kernels=[&](const std::vector<Gradient>& h) {
        KernelSet result;
        result.x.resize(h.size(),3);
        for (size_t i=0;i<h.size();++i) result.x.row(i)=h[i].transpose()/denom;
        result.c=cx*result.x;
        result.ratio=rfx*result.x;
        result.eta=-k*(result.ratio-(out.ratio/c)*result.c);
        if (!result.c.allFinite() || !result.ratio.allFinite() || !result.eta.allFinite())
            throw std::runtime_error("Nonfinite compliance sensitivity");
        return result;
    };
    out.points=kernels(s.points);
    out.layers=kernels(s.layers);
    return out;
}
} // namespace disper26::compliance
