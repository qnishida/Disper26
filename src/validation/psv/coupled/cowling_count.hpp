#pragma once

#include "cowling_wave.hpp"
#include "../../../psv/mode_count.hpp"

namespace disper26::psv::coupled::solid_cowling {

// Off-root counts only. A physical branch can visit the same label twice.
struct Count {
    int seed=0, solid=0, fluid=0, order=0;
    std::vector<BranCrossingInfo> crossings;
};

template<class Solid>
inline Count solid_count(const Stack& m,const Solid& solid,double w,double k,
                         int refinement) {
    using Minors=typename Solid::Minors;
    Count result;
    Minors y=solid.initial(m.hs,w,k);
    // With Y13=1, Y24=det Z. The weighted trace Z11/C + Z22/L
    // is the positive sum of the two decay rates. Z has at most one
    // negative eigenvalue. Use its negative inertia as the boundary seed.
    result.seed=y[I24]<0 ? -1 : 0;
    const double scale=std::abs(y[I14]*y[I23])+y[I12]*y[I12];
    const bool boundary=std::abs(y[I24])<=64*eps*scale;
    // At a bare dry surface take the lower count at numerical zero.
    if (boundary && m.first==int(m.layers.size())) result.seed=0;
    double last=-std::numeric_limits<double>::infinity(), height=0;
    for (int i=int(m.layers.size())-1;i>=m.first;--i) {
        const Material& p=m.layers[i];
        const int n=solid.substeps(p,w,k,m.h[i],refinement);
        const double dz=m.h[i]/n;
        const auto a=solid.generator(p,w,k), step=solid.reduced(p,{w,k,dz});
        // Both endpoint derivatives require all entries, including
        // -2*rho*g_s*k*Y12 in dY24/dz.
        const typename Solid::Reduced derivative=a*step;
        if (boundary && i==int(m.layers.size())-1) {
            const double dy=a.row(I24).dot(y);
            if (std::abs(dy)<=64*eps*a.row(I24).cwiseAbs().dot(y.cwiseAbs()))
                throw std::domain_error("Unresolved initial Cowling crossing");
            result.seed=dy<0 ? -1 : 0;
            // The seed already includes the interior limit. Start the
            // counting solution at that same zero. Propagating a residual
            // Y24 here can create a second crossing at -Y24/dY24 when
            // dY24 is small, well outside the absolute depth tolerance.
            y[I24]=0;
            last=0;
        }
        for (int j=0;j<n;++j) {
            const Minors top=step*y;
            const double norm=top.cwiseAbs().maxCoeff();
            if (!(norm>0 && std::isfinite(norm)))
                throw std::runtime_error("Lost solid Cowling counting state");
            const double d0=a.row(I24).dot(y), d1=derivative.row(I24).dot(y);
            // Normalize the Hermite data jointly within each substep.
            // The cubic crossing helper has an absolute endpoint floor.
            const double s=std::max({std::abs(y[I24]),std::abs(top[I24]),
                                     std::abs(dz*d0),std::abs(dz*d1)});
            if (!(s>0 && std::isfinite(s)))
                throw std::domain_error("Unresolved solid Cowling crossing");
            result.solid+=countBranHermiteCrossingsLazy(
                y[I24]/s,top[I24]/s,d0/s,d1/s,
                [&](double& c0,double& c1,double& dc0,double& dc1) {
                    c0=-(y[I14]+y[I23]);
                    c1=-(top[I14]+top[I23]);
                    dc0=-(a.row(I14)+a.row(I23)).dot(y);
                    dc1=-(derivative.row(I14)+derivative.row(I23)).dot(y);
                },dz,i,height+j*dz,&last,&result.crossings);
            y=top/norm;
        }
        height+=m.h[i];
    }
    result.order=-(result.seed+result.solid);
    return result;
}

inline void add_water(Count& count,const Ocean& o,const Wave& v,const Vec& bed,double f) {
    // At a bed zero use the interior solid limit. Positive QR and minor
    // rescaling make the traction orientation comparable across both paths.
    const bool negative=count.order%2!=0;
    const double stress=std::copysign(std::abs(bed[1]),negative ? -1. : 1.);
    if (v.n2>=0) {
        // At most one crossing. The common factor in Wave::row is
        // positive even when exp(log_t) is unrepresentable.
        if (std::signbit(f)!=negative) count.fluid=v.log_t ? -1 : 1;
    } else {
        const double q=std::sqrt(-v.n2);
        const double derivative=o.rw2*v.t*bed[0]-v.a*stress;
        double phase=std::atan2(q*stress,-derivative);
        // atan2(+0,+x) approaches zero from inside the water column.
        // Only the negative side (including -0) wraps to the next half-wave.
        if (std::signbit(phase)) phase+=M_PI;
        const double n=std::ceil((q*o.h-phase)/M_PI);
        if (!(n<=std::numeric_limits<int>::max()-std::abs(count.order)-1))
            throw std::runtime_error("Excessive oscillatory fluid count");
        count.fluid=std::max(0,int(n));
    }
    // In the small-c limit a gravitating ocean has one exiting
    // crossing. An acoustic ocean has none.
    count.order+=count.fluid+(o.g>0 ? 1 : 0);
}

} // namespace disper26::psv::coupled::solid_cowling
