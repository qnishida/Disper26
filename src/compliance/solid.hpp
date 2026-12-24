#pragma once

#include "../psv/propagation.hpp"

namespace disper26::compliance {
using namespace disper26::psv;
using Gradient = Eigen::Vector3d;

// Frozen-displacement isotropic energy derivatives in (Vs,Vp,rho).
// w'=(Tzz+F k r)/C, r'+kw=Tzr/L. Use the squared dilatation directly
// for the Vp term to avoid cancellation in nearly incompressible solids.
inline Gradient density(const Material& p,const Mat& m,double w,double k) {
    const double f=p.c13, l=p.c44, c=p.c33;
    const double rr=k*k*m(2,2), tr=k*m(1,2);
    const double dil=(m(1,1)-4*l*tr+4*l*l*rr)/(c*c);
    const double shear=m(3,3)/(l*l)+4*(tr+f*rr)/c;
    return {2*p.rho*p.vs()*shear,2*p.rho*p.vp()*dil,
             (c*dil+l*shear)/p.rho-w*w*(m(0,0)+m(2,2))};
}

struct Solid {
    Vec bed;
    double slope;
    std::vector<double> depths;
    std::vector<int> indices;
    std::vector<Gradient> points, layers;
};

inline Solid forced(const Stack& model,double w,double c,const Plane& plane,
                    const std::vector<double>& depths) {
    const double k=w/c;
    Solid out;
    auto point=[&](int index,double d,const Material& p,const Vec& y) {
        out.depths.push_back(d);
        out.indices.push_back(index);
        out.points.push_back(density(p,y*y.transpose(),w,k));
    };
    auto layer=[&](const Material& p,const Mat& sum) {
        out.layers.push_back(density(p,sum,w,k));
    };
    const auto load=integrate_load(model,w,c,plane,depths,point,layer);
    out.bed=load.bed;
    out.slope=load.slope;
    return out;
}
} // namespace disper26::compliance
