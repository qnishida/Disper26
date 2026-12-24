#pragma once

#include "secular.hpp"
#include "../../core/mode_count_types.hpp"

namespace disper26::psv::coupled {

// At the bed, signed_count already includes all finite solid crossings.
// At Y24=0 the Pluecker relation gives Y14*Y23=Y12^2: the solid
// conjugate -(Y14+Y23) has the opposite orientation to the fluid w.
// Count -S_s + S_f. In the small-c limit the solid is evanescent,
// Rs=O(c), and the water has one exiting zero (S_f=-1), hence +1.
inline BranModeCountResult count_ocean(BranModeCountResult result,const Stack& m,
        double w,double c,double bed_height) {
    const Ocean o(m,w);
    const auto plane=SolidPropagation::subspace(m,w,c);
    const Vec bed=plane.bed();
    const int solid=result.initial_signed_count+result.signed_count;
    // At a bed crossing the half-open interval convention belongs to
    // the solid counter. Use its limiting sign for a vanishing traction.
    const double u=bed[0];
    const double stress=std::copysign(std::max(std::abs(bed[1]),
        eps*plane.determinant_scale()),solid%2 ? -1. : 1.);
    const double k=w/c, t=o.coordinate(c), a=o.g/(c*c), b=o.rw2*t;
    const double n2=k*k+o.q*t;
    const double derivative=b*u-a*stress;
    int fluid=0;
    const int direction=t>0 ? -1 : 1;
    auto add=[&](double z,double slope) {
        // On a root report the label below the jump. Keep an exiting
        // crossing at the surface and exclude an entering one.
        // Same absolute free-surface depth tolerance (km) as the
        // ordinary counter, capped for very thin oceans.
        const double tol=std::min(1.e-6,1.e-3*o.h);
        if (z>o.h+tol || (direction>0 && z>=o.h-tol)) return;
        int layer=m.first-1;
        double height=m.h[layer];
        while (layer>0 && z>height) height+=m.h[--layer];
        const double conjugate=slope/b;
        result.crossings.push_back({layer,bed_height+z,direction,0,slope,
                                    conjugate,conjugate*slope});
        fluid+=direction;
    };
    int endpoint=0;
    if (n2>0) {
        // There is at most one zero. Solve E(z)=t*D without growing
        // exponentials. For a deep ocean the external root may be
        // indistinguishable from g/omega in a double-precision query.
        const double nu=std::sqrt(n2);
        const double d=(k*k-o.q)/(a+nu)-o.rw2*u/stress;
        const double v=t*d;
        // A rounded root can land above either jump: t can vanish near
        // the surface wave, or D can cancel at a bed-localized mode.
        // In the evanescent ocean the scaled secular starts negative at
        // small c and changes sign at each simple root. Match its parity
        // on the lower side, retaining the uncalibrated crossing log.
        // Check both residual normalizations. The continuation solves
        // E=t*D relative to its uncancelled terms, whereas Brent uses
        // the surface traction. Require a local sign change as well.
        const double e=std::exp(o.log_e(nu));
        const double scale=e+std::abs(t)*(std::abs((k*k-o.q)/(a+nu))+
                                        std::abs(o.rw2*u/stress));
        const bool near_root=std::abs(o.secular(c,bed))<=brent_residual ||
                             std::abs(e-v)<=brent_residual*scale;
        if (v>0) {
            const double z=std::log1p(2*nu/v)/(2*nu);
            // In shallow water both off-root probes can lie within the
            // surface depth tolerance. Only extend the water column for
            // a rounded root, never for a resolved zero above the surface.
            if (z<=o.h || near_root)
                add(z,-stress*std::sqrt(v)*std::sqrt(2*nu+v));
        }
        if (fluid>=0 && near_root) {
            const double dc=std::max(32*eps*std::max(1.,c),std::sqrt(eps)*c);
            if (c>dc && c+dc<m.hs.vs()) {
                const double lo=cowling_secular(m,w,c-dc), hi=cowling_secular(m,w,c+dc);
                if (lo*hi<0 && (lo>0)!=bool((1-solid+fluid)%2))
                    endpoint=-1;
            }
        }
    } else if (n2==0) {
        if (stress*derivative<0) add(-stress/derivative,derivative);
    } else {
        const double q=std::sqrt(-n2);
        double phase=std::atan2(q*stress,-derivative);
        if (phase<=0) phase+=M_PI;
        double slope=-std::copysign(std::hypot(q*stress,derivative),stress);
        for (double z=phase/q;z<=o.h;z+=M_PI/q) {
            add(z,slope);
            slope=-slope;
        }
    }
    result.signed_count+=fluid;
    result.calibrated_signed_count=1-solid+fluid+endpoint;
    result.n_integer=result.calibrated_signed_count;
    return result;
}

} // namespace disper26::psv::coupled
