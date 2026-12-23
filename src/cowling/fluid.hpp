#pragma once
#include "../solid_psv.hpp"

namespace disper26::cowling {
using namespace disper26::psv;

inline double gravity(const Material& p) { return p.gravity*p.gravity_internal_scale; }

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


// brents_method_with_values can stop at this residual before its interval
// reaches machine precision. At a deep-water root the scaled traction is
// asymptotic to -t/2, or (c-c_critical)/c_critical.
constexpr double brent_residual=1.e-12;

// Uniform surface ocean, Tzz=0 at the top. Write t=(g/(omega*c))^2-1,
// a=g k^2/omega^2, nu^2=k^2+omega^2 t/alpha^2. For nu^2>0,
// B22 / (sinh(nu h)/nu) = E - t A, B21 / (sinh(nu h)/nu) = rho omega^2 t,
// E=2 nu/expm1(2 nu h), A=(k^2-omega^2/alpha^2)/(a+nu).
// This rationalizes a-nu and avoids subtracting two growing exponentials.
struct Ocean {
    double h, g, w, rw2, q, critical;
    Ocean(const Stack& m,double omega)
        : h(m.water),g(gravity(m.layers[0])),w(omega),
          rw2(m.layers[0].rho*w*w),q(rw2/m.layers[0].c33),critical(g/w) {}

    double coordinate(double c) const {
        return ((critical-c)/c)*((critical+c)/c);
    }
    double log_e(double nu) const {
        const double d=2*h*nu;
        return std::log(2*nu)-d-std::log(-std::expm1(-d));
    }

    // Initial search scale only. A compliant bed can put the first
    // coupled mode below half the slowest shear speed.
    double lower(const Stack& m) const {
        double v=std::min({critical,std::sqrt(g*h),m.hs.vs(),m.layers[0].vp()});
        for (size_t i=m.first;i<m.layers.size();++i) v=std::min(v,m.layers[i].vs());
        return 0.5*v;
    }

    // Common positive scaling by cosh(nu*h) in the evanescent regime.
    double secular(double c,const Vec& y) const {
        const double k=w/c, a=g/(c*c), t=coordinate(c), n2=k*k+q*t;
        double b21,b22;
        if (n2>0) {
            const double nu=std::sqrt(n2), z=nu*h;
            const double s=std::tanh(z)/nu;
            b21=rw2*t*s;
            b22=std::exp(log_e(nu))*s-t*((k*k-q)/(a+nu))*s;
        } else {
            const double nu=std::sqrt(-n2);
            const double s=nu==0 ? h : std::sin(nu*h)/nu;
            b21=rw2*t*s;
            b22=std::cos(nu*h)-a*s;
        }
        return (b21*y[0]+b22*y[1])/std::hypot(rw2*h*y[0],y[1]);
    }
};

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
    const Vec y=propagate(m,w,c).bed();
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
    return Ocean(m,w).secular(c,propagate(m,w,c).bed());
}

} // namespace disper26::cowling
