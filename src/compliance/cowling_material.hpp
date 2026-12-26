#pragma once

#include "cowling_moments.hpp"
#include "../psv/coupled/solid_cowling.hpp"
#include <array>

namespace disper26::compliance::solid_cowling::detail {
namespace sc=psv::coupled::solid_cowling;

// Retain the scale before cancellation, separately for each material,
// observable and sample. A large shallow signal must not mask a weak tail.
struct Sum {
    Scaled value, scale;
    bool resolved=true;

    void add(Scaled term) {
        value=value+term;
        scale=scale+magnitude(term);
    }
    Sum times(Scaled factor) const {
        return {value*factor,scale*magnitude(factor),resolved || !factor.fraction};
    }
    Sum operator+(const Sum& b) const {
        return {value+b.value,scale+b.scale,resolved && b.resolved};
    }
};

using Gradient=std::array<Sum,3>;

// Variations of the stationary solid quadratic form at fixed w and k.
// The second variable in M is t-2 L k r. Density holds both speeds
// fixed and varies stiffness, inertia and the background force together.
inline Gradient material(const Material& p,const Mat& m,int power,
                         double w,double k,double gs,std::optional<Scaled> square) {
    const double c=p.c33, l=p.c44;
    const auto d=square.value_or(Scaled(m(1,1),power))/(c*c);
    const double shear=m(3,3)/(l*l), cross=4*k*m(1,2)/c, radial=4*k*k*m(2,2);
    Gradient out{};
    out[1].add(2*p.rho*p.vp()*d);
    out[2].add(c*d/p.rho);
    for (double term : {shear,cross,radial}) {
        out[0].add({2*p.rho*p.vs()*term,power});
        out[2].add({l*term/p.rho,power});
    }
    out[2].add({-w*w*(m(0,0)+m(2,2)),power});
    out[2].add({2*gs*k*m(0,2),power});
    return out;
}

struct Accumulator {
    using Traversal=Visitor<Accumulator>;
    double w,k,gs;
    std::vector<Gradient> layers;
    std::vector<std::optional<Gradient>> points;
    Scaled flux_scale;
    int last=-2;

    void point(const Location&,const Material& p,Vec y,int power,std::optional<Scaled> square) {
        y[1]=std::fma(-2*p.c44*k,y[2],y[1]);
        points.push_back(material(p,y*y.transpose(),2*power,w,k,gs,square));
    }
    void unavailable(const Location&) { points.emplace_back(std::nullopt); }
    void moment(int i,const Material& p,const Mat& m,int power,const cowling::Integrals& e,std::optional<Scaled> square) {
        if (last!=i) {
            layers.emplace_back();
            last=i;
        }
        const auto g=material(p,m,power,w,k,gs,square);
        for (int j=0;j<3;++j) layers.back()[j]=layers.back()[j]+g[j];
        flux_scale=flux_scale+Scaled(std::abs(e.i3),e.exponent);
    }
};

// Only the decaying-subspace test in trace_at_k signals loss of trapping.
struct Untrapped : std::domain_error {
    using std::domain_error::domain_error;
};

template<class Acc>
struct BasicSample {
    Acc sums;
    double pressure=0, residual=0;
    Scaled load{}, displacement{}, solid_flux{}, water_flux{}, solid_inertia{};
    Scaled flux() const { return solid_flux+water_flux; }
    Scaled ratio() const { return displacement/load; }
};

using Sample=BasicSample<Accumulator>;

template<class Acc=Accumulator,class Solid>
inline BasicSample<Acc> sample(const Stack& m,const std::vector<Location>& points,
                     Solid solid,double w,double k,int mesh,
                     const sc::Ocean* ocean=nullptr,const sc::Wave* wave=nullptr) {
    const auto t=[&] {
        try { return solid.trace_at_k(m,w,k,true,mesh); }
        catch (const std::domain_error& e) { throw Untrapped(e.what()); }
    }();
    const Vec bed=t.plane.bed();
    BasicSample<Acc> a{{w,k,solid.gravity(),{},{},{}}};
    a.pressure=cowling::pressure(t.plane);
    cowling::Amplitude factor{1.};
    if (wave) {
        a.residual=wave->secular(*ocean,bed);
        factor=sc::water_normalization(*ocean,*wave,bed,a.pressure);
        // Keep the water flux directly. Subtraction from the total loses
        // the fluid response when a solid mode dominates the energy.
        const auto f=sc::WaterField(*ocean,*wave,bed,factor).energy(*ocean,*wave,m.layers.front());
        a.water_flux={f.i3,f.exponent};
    }
    a.load=Scaled(-bed[1])*Scaled(factor.value,factor.exponent);
    a.displacement=Scaled(bed[0])*Scaled(factor.value,factor.exponent);
    typename Acc::Traversal visitor{m,points,w,t,a.sums};
    const auto field=cowling::reconstruct(m,t,factor,false,&visitor);
    a.solid_flux={field.total.i3,field.total.exponent};
    a.solid_inertia={field.total.i1,field.total.exponent};
    // As in the mode solver, retain the inertia scale even when
    // horizontal flux terms cancel within every slab.
    const Scaled c=Scaled(w)/k;
    a.sums.flux_scale=std::max(a.sums.flux_scale,
                              c*c*a.solid_inertia);
    return a;
}

} // namespace disper26::compliance::solid_cowling::detail
