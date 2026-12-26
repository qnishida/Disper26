#pragma once

#include "cowling.hpp"

namespace disper26::psv::coupled {

// Only the logarithmic external-wave coordinate divides by the critical
// speed. An unloaded ocean remains valid in the ordinary speed coordinate.
inline void check_log_coordinate(const fluid::Ocean& o) {
    if (!(o.g>0 && o.critical>0 && std::isfinite(o.critical)))
        throw std::invalid_argument("log_t requires positive fluid gravity");
}

// Fluid coordinates shared by pressure loading and local external-wave search.
struct GravityPoint {
    double c, cx, a, ax, loge, loge_x;
    GravityPoint(const fluid::Ocean& o,double x) {
        check_log_coordinate(o);
        const double t=std::exp(x);
        c=o.critical/std::sqrt(1+t);
        cx=-0.5*c*(t/(1+t));
        const double k=o.w/c, k2=k*k, base=o.w/o.critical;
        const double nu=std::sqrt(k2+o.q*t), nu_x=(base*base+o.q)*t/(2*nu);
        const double den=base*(1+t)+nu;
        a=(k2-o.q)/den;
        ax=(base*base*t-a*(base*t+nu_x))/den;
        loge=o.log_e(nu);
        loge_x=nu_x*(1/nu-2*o.h/(-std::expm1(-2*nu*o.h)));
    }
    double fluid_slope(const fluid::Ocean& o,double x) const {
        return (std::exp(loge-x)*(loge_x-1)-ax)/o.rw2;
    }
};

// kh*tanh(kh)=omega^2 h/g gives a starting x without forming coth(kh)-1.
inline double incompressible_seed(const fluid::Ocean& o) {
    check_log_coordinate(o);
    const double d=o.h*o.w/o.critical;
    double z=std::max(d,std::sqrt(d));
    for (int j=0;j<16;++j) {
        const double t=std::tanh(z);
        const double step=(z*t-d)/(t+z*(1-t*t));
        z-=step;
        if (std::abs(step)<=4*eps*z) break;
    }
    return 2*(std::log(2.)-z-std::log(-std::expm1(-2*z)));
}

} // namespace disper26::psv::coupled
