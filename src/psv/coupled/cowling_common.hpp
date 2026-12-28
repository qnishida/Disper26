#pragma once

#include "../fluid/gravity_coordinate.hpp"
#include "../solid/vti_cowling_spectrum.hpp"
#include <optional>

namespace disper26::psv::coupled::solid_cowling {

using fluid::Ocean;

enum class Reason { Untrapped, PressureNode, Count, Ambiguous, Fold, Budget, Numerical, Precision };

struct Failure : std::runtime_error {
    Reason reason;
    int evaluations;
    double loading;
    Failure(Reason r,const char* message,int n,double load)
        : std::runtime_error(message),reason(r),evaluations(n),loading(load) {}
};

// Check the medium independently of how the solid solution is propagated.
// Gravity in the ocean does not select or set the solid acceleration.
enum class SolidSymmetry { Isotropic, VTI };

// An explicit acceleration in km/s^2, independent of ocean gravity.
// Zero selects unloaded solids without selecting a propagation policy.
class SolidGravity {
    double g;
public:
    explicit SolidGravity(double gravity) : g(gravity) { vti_cowling::check_gravity(g); }
    double value() const noexcept { return g; }
};

// Structural checks apply to a dry stack as well. A capability query
// has no frequency, trial speed or numerical conditioning to evaluate.
inline void validate_media(const Stack& m,SolidSymmetry symmetry) {
    auto finite=[](const Material& p) {
        for (double x : {p.rho,p.c11,p.c13,p.c33,p.c44,p.c66,p.gravity,
                         p.gravity_internal_scale,p.gravity_surface_scale})
            if (!std::isfinite(x)) return false;
        return true;
    };
    auto valid_solid=[&](const Material& p) {
        if (symmetry==SolidSymmetry::VTI) {
            vti_cowling::validate(p);
            return true;
        } else {
            return finite(p) && isotropic(p) && !isLiquidLayer(p) && p.gravity==0;
        }
    };
    if (!std::isfinite(m.water))
        throw std::invalid_argument("Expected a finite total water depth");
    if (!valid_solid(m.hs))
        throw std::invalid_argument("Expected a compatible solid halfspace");
    for (int i=0;i<int(m.layers.size());++i) {
        const auto& p=m.layers[i];
        if (!(m.h[i]>0 && std::isfinite(m.h[i])))
            throw std::invalid_argument("Expected positive finite thicknesses");
        if (i>=m.first) {
            if (!valid_solid(p)) throw std::invalid_argument("Expected isotropic solids and explicit solid gravity");
            continue;
        }
        const auto& f=m.layers.front();
        if (!(finite(p) && p.rho>0 && p.c33>0 && p.c44==0 && p.c66==0 &&
              same(p.c11,p.c33,p.c33) && same(p.c13,p.c33,p.c33) &&
              p.gravity_surface_scale==0 && p.gravity>=0 && p.gravity_internal_scale>=0 &&
              std::isfinite(fluid::gravity(p)) && same(fluid::gravity(p),fluid::gravity(f),fluid::gravity(f)) &&
              same(p.rho,f.rho,f.rho) && same(p.c33,f.c33,f.c33))) {
            throw std::invalid_argument("Expected uniform acoustic water without a surface correction");
        }
    }
}

inline Ocean checked_ocean(const Stack& m,double w,SolidSymmetry symmetry) {
    if (!(w>0 && std::isfinite(w) && m.first>0))
        throw std::invalid_argument("Expected a positive finite frequency and a surface ocean");
    validate_media(m,symmetry);
    return Ocean(m,w);
}

// Keep x even when c rounds to g/omega or exp(x) vanishes. Above the
// critical speed the ordinary (signed) fluid coordinate is sufficient.
struct Wave {
    double c, k, t, a, n2;
    std::optional<double> log_t;
    Pair row; // surface traction as a linear form on the bed state
    double row22_scale; // keep the two terms before cancellation at a rigid root

    Wave(const Ocean& o,double value,bool logarithmic=false) {
        if (logarithmic) check_log_coordinate(o);
        c=logarithmic ? o.critical/std::sqrt(1+std::exp(value)) : value;
        if (!(c>0 && std::isfinite(c) && std::isfinite(value)))
            throw std::invalid_argument("Invalid wave coordinate");
        k=o.w/c;
        t=logarithmic ? std::exp(value) : o.coordinate(c);
        if (logarithmic) log_t=value;
        else if (t>0) log_t=std::log(t);
        a=o.g/(c*c);
        n2=k*k+o.q*t;
        if (log_t) {
            // Factor t*sinh(nu*h)/nu out of BOTH entries. At large
            // positive log(E)-x divide by E/t before exponentiating.
            const double nu=std::sqrt(n2), d=o.log_e(nu)-*log_t;
            const double b=(k*k-o.q)/(a+nu);
            const double scale=std::exp(-std::max(0.,d));
            row << o.rw2*scale,std::exp(std::min(0.,d))-b*scale;
            row22_scale=std::exp(std::min(0.,d))+std::abs(b)*scale;
        } else if (n2>0) {
            const double nu=std::sqrt(n2);
            const double e=t==0 ? 1. : std::exp(o.log_e(nu));
            const double b=t*(k*k-o.q)/(a+nu);
            row << o.rw2*t,e-b;
            row22_scale=e+std::abs(b);
        } else {
            const double q=std::sqrt(-n2);
            const double s=q==0 ? o.h : std::sin(q*o.h)/q;
            const double ch=std::cos(q*o.h);
            row << o.rw2*t*s,ch-a*s;
            row22_scale=std::abs(ch)+std::abs(a*s);
        }
        if (!row.allFinite() || !std::isfinite(n2))
            throw std::runtime_error("Invalid Cowling water matrix");
    }

    // The norm product stays finite at a pressure node where both terms
    // of the determinant vanish separately. sigma has units of stress/length.
    double secular(const Ocean& o,const Vec& bed) const {
        const double sigma=o.rw2*o.h;
        const double scale=std::hypot(row[0],sigma*row22_scale)*std::hypot(bed[0],bed[1]/sigma);
        const double f=(row[0]*bed[0]+row[1]*bed[1])/scale;
        if (!(scale>0 && std::isfinite(scale) && std::isfinite(f)))
            throw std::domain_error("Degenerate coupled boundary state");
        return f;
    }
};

// GravityPoint::loge is log(E) even when E and t both underflow.
// Multiply E/t, A, rho*w^2 and the derivatives by the same positive
// scale. The derivative here is that of the unscaled fluid response.
struct LoadTerms {
    double e, a, rw2, derivative;
    LoadTerms(const Ocean& o,const GravityPoint& p,double x) {
        const double d=p.loge-x;
        const double scale=std::exp(-std::max(0.,d));
        e=std::exp(std::min(0.,d));
        a=p.a*scale;
        rw2=o.rw2*scale;
        derivative=e*(p.loge_x-1)-p.ax*scale;
    }

    double residual(double load,double ratio) const {
        const double b=load*rw2*ratio;
        const double scale=std::max({e,std::abs(a),std::abs(b)});
        if (!(scale>0 && std::isfinite(scale)))
            throw std::runtime_error("Invalid external-wave residual scale");
        if (scale>std::numeric_limits<double>::max()/4)
            return (e/scale-a/scale-b/scale)/(e/scale+std::abs(a)/scale+std::abs(b)/scale);
        return (e-a-b)/(e+std::abs(a)+std::abs(b));
    }
};

} // namespace disper26::psv::coupled::solid_cowling
