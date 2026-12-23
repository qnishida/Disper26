#pragma once

#include "fluid.hpp"

namespace disper26::cowling {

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
    const auto plane=propagate(m,w,c,true);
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

// The ordinary group-velocity AD trace can overflow before rescaling
// when kh is large. Use the stationary energy quotient on this branch.
inline EnergyIntegralResult<double> gravity_energy(const Stack& m,double w,double c) {
    const auto plane=propagate(m,w,c,true);
    const WaterTrace trace(m,w,c,plane);
    const auto solid=integrate_load(m,w,c,plane);
    const double x=trace.nu*m.water;
    // Integrals of the squared and mixed endpoint shape functions / h.
    double square, mixed;
    if (x<.003) {
        const double y=x*x;
        square=1./3+y*(-2./45+y*2./315);
        mixed=1./6+y*(-7./180+y*31./5040);
    } else {
        const double coth=1/std::tanh(x), csch=-2*std::exp(-x)/std::expm1(-2*x);
        square=(coth/x-csch*csch)/2;
        mixed=csch*(coth-1/x)/2;
    }
    const auto& f=m.layers[0];
    auto norm=[&](double a,double b) {
        return f.rho*m.water*(square*(a*a+b*b)+2*mixed*a*b);
    };
    const double p=-trace.bed[1], g=gravity(f);
    const double rs=g/(w*c), rb=(g*trace.bed[0]+p/f.rho)/(w*c);
    const double radial=norm(rs,rb);
    const double wr=f.rho*m.water*(square*(rs+trace.bed[0]*rb)+mixed*(rb+trace.bed[0]*rs));
    const double i1=solid.inertia*p*p+norm(1,trace.bed[0])+radial;
    const double i2=solid.potential*p*p+m.water*square*p*p/f.c33+2*g*(w/c)*wr;
    const double i3=solid.slope*p*p*c*c*c/(2*w*w)+c*c*radial;
    return {i1,i2,i3,c,i3/(c*i1)};
}
} // namespace disper26::cowling
