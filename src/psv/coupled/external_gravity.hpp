#pragma once

#include "../mode_count.hpp"
#include "solution.hpp"

namespace disper26::psv::coupled {

struct GravityRoot {
    Root root;
    double cx, rfx; // Derivatives with respect to log(t).
};

struct GravityPoint {
    double c, cx, a, ax, loge, loge_x;
    GravityPoint(const Ocean& o,double x) {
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
    double fluid_slope(const Ocean& o,double x) const {
        return (std::exp(loge-x)*(loge_x-1)-ax)/o.rw2;
    }
};

// kh*tanh(kh)=omega^2 h/g gives a starting x without forming coth(kh)-1.
inline double incompressible_seed(const Ocean& o) {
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

inline GravityRoot external_root(const Stack& m,double w) {
    const Ocean o(m,w);
    int evaluations=0;
    double x=incompressible_seed(o);
    // Two dry poles restore the same traction sign. Keep every trial in
    // the dry count interval containing the rigid root as well as checking
    // the local traction sign (which resolves the counter's endpoint band).
    const Layers dry(m.layers.begin()+m.first,m.layers.end());
    const std::vector<double> thickness(m.h.begin()+m.first,m.h.end());
    auto dry_count=[&](double c) {
        return rayleigh_mode_count(dry,thickness,m.hs,w,c);
    };
    int order=-1;
    int orientation=0;
    auto residual=[&](double value,double lambda) {
        if (++evaluations>4096)
            throw std::runtime_error("External-wave continuation exhausted its evaluation budget");
        GravityPoint p(o,value);
        double d=p.a;
        if (lambda>0) {
            if (!(p.c>0 && p.c<m.hs.vs()) || dry_count(p.c)!=order)
                return std::numeric_limits<double>::quiet_NaN();
            const auto plane=SolidPropagation::subspace(m,w,p.c);
            const Vec bed=plane.bed();
            if (orientation*bed[1]<=128*eps*plane.determinant_scale())
                return std::numeric_limits<double>::quiet_NaN();
            d-=lambda*o.rw2*bed[0]/bed[1];
        }
        // Compare E/t with D. Normalize by the separate terms so
        // cancellation in D near a soft-bed mode cannot impose a
        // sub-roundoff tolerance. Never form E or t separately here.
        if (p.loge-value>std::log(std::numeric_limits<double>::max())) return 1.;
        const double e=std::exp(p.loge-value);
        return (e-d)/(e+std::abs(p.a)+std::abs(d-p.a));
    };
    auto refine=[&](double lambda) {
        const double f0=residual(x,lambda);
        if (std::isnan(f0)) return false;
        if (f0==0) return true;
        const double sign=f0>0 ? 1 : -1;
        // A small increment in loading can take log(t) from deep-water
        // values to order one. Expand across that range, limiting each
        // further velocity reduction to a factor of two. If a probe hits
        // a dry pole interval, approach the boundary from the valid side.
        double left=x, width=1.e-5;
        std::optional<double> barrier;
        for (;;) {
            double right=x+sign*width;
            if (barrier) {
                right=left+(*barrier-left)*.5;
                if (right==*barrier) return false;
            } else if (sign>0) {
                right=std::min(right,std::max(0.,left)+std::log(3.));
            }
            if (right==left || !std::isfinite(right)) return false;
            const double f=residual(right,lambda);
            if (std::isnan(f)) {
                barrier=right;
                continue;
            }
            if (sign*f<=0) {
                if (left>right) std::swap(left,right);
                for (int j=0;j<80;++j) {
                    const double mid=left+(right-left)*0.5;
                    const double fm=residual(mid,lambda);
                    if (std::isnan(fm)) return false;
                    if (std::abs(fm)<=32*eps*std::max(1.,std::abs(mid))) {
                        x=mid;
                        return true;
                    }
                    if (mid==left || mid==right) {
                        // On steep branches adjacent representable x
                        // values can straddle the root. Keep the original
                        // Brent residual requirement in this case.
                        if (std::abs(fm)>brent_residual) return false;
                        x=mid;
                        return true;
                    }
                    if (fm>0) left=mid; else right=mid;
                }
                return false;
            }
            width*=2;
            left=right;
        }
    };
    if (!refine(0)) throw std::runtime_error("Failed to isolate the rigid-bed gravity wave");
    const double rigid=GravityPoint(o,x).c;
    const auto plane=SolidPropagation::subspace(m,w,rigid);
    plane.require_pressure();
    order=dry_count(rigid);
    orientation=plane.bed()[1]>0 ? 1 : -1;
    // At a rigid-bed/solid degeneracy the starting branch is ambiguous.
    for (double side : {-1.,1.}) {
        if (orientation*SolidPropagation::subspace(m,w,rigid*(1+side*128*eps)).bed()[1]<=0)
            throw std::domain_error("Coincident rigid-bed and solid roots");
    }
    // A pair of roots can appear in a single dry-pole interval, leaving
    // the same count and traction orientation on different branches.
    // Along the path lambda = Rf/Rs must increase from the previous load
    // to the trial load. Check its values and tangents inside the step.
    // Use log(1+t) = 2 log(c_critical/c) so a long deep-water plateau in
    // x does not hide the part of the path on which the solid changes.
    auto connected=[&](double start,double lambda,double trial) {
        if (GravityPoint(o,start).c==GravityPoint(o,x).c) return true;
        const double from=std::log1p(std::exp(start)), to=std::log1p(std::exp(x));
        const double direction=x>start ? 1 : -1;
        double previous=lambda;
        for (double fraction : {.25,.5,.75}) {
            const double mid=std::log(std::expm1(from+fraction*(to-from)));
            const GravityPoint p(o,mid);
            if (++evaluations>4096)
                throw std::runtime_error("External-wave continuation exhausted its evaluation budget");
            const auto subspace=SolidPropagation::subspace(m,w,p.c,true);
            const auto solid=integrate_load(m,w,p.c,subspace);
            const double rs=solid.bed[0], e=std::exp(p.loge-mid);
            const double rf=(e-p.a)/o.rw2;
            // Test the residual before dividing by a small bed response.
            const double tol=brent_residual*((e+std::abs(p.a))/o.rw2+std::abs(rs));
            if (!(direction*rs<0) || direction*(rf-previous*rs)>tol ||
                direction*(rf-trial*rs)<-tol) return false;
            previous=std::clamp(rf/rs,previous,trial);
            // Rs * d(lambda)/dx = Rf,x - lambda * Rs,c * c,x.
            if (!(p.fluid_slope(o,mid)+previous*solid.slope*p.cx<0)) return false;
        }
        return true;
    };
    double step=.25;
    for (double lambda=0;lambda<1;) {
        const double start=x;
        const double trial=std::min(1.,lambda+step);
        if (refine(trial) && connected(start,lambda,trial)) {
            lambda=trial;
            step=std::min(.25,2*step);
        } else {
            x=start;
            step*=.5;
            if (step<std::ldexp(1.,-12))
                throw std::runtime_error("Cannot separate the external gravity branch from a fold or solid pole");
        }
    }
    GravityPoint p(o,x);
    const double rfx=p.fluid_slope(o,x);
    const double error=residual(x,1);
    return {{Branch::ExternalGravity,w,p.c,x,std::abs(error),evaluations},p.cx,rfx};
}

} // namespace disper26::psv::coupled
