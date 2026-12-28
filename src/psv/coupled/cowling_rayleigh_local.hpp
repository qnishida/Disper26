#pragma once

#include "cowling_common.hpp"
#include "cowling_refine.hpp"
#include "solution.hpp"
#include "../solid/cowling_whole_layer_ad.hpp"
#include <array>
#include <type_traits>

namespace disper26::psv::coupled::solid_cowling {

// Only the zero-gravity solution carries a mode number.
struct RayleighReference {
    double omega;
    int mode;
    double c;
    std::optional<double> lower,upper;
};

struct RayleighCandidate {
    RayleighReference reference;
    double c,group_velocity,residual;
    int evaluations;
};

enum class MatchIssue { Missing, Count, Neighbor, Untrapped, Lost, Ambiguous, Precision, Numerical };

struct RayleighFailure : std::runtime_error {
    MatchIssue issue;
    int evaluations;
    RayleighFailure(MatchIssue why,const char* message,int n)
        : std::runtime_error(message),issue(why),evaluations(n) {}
};

namespace rayleigh_local {

using whole_layer::ad::Scalar;

inline double ordinary_cap(const Stack& m) {
    return .9995*m.hs.vs();
}

// Test the fast edge at c/(1-target). Scale (omega,k,g) by c
// to preserve the margin without rounding a quotient at the cutoff.
inline bool trapped_window(const Material& hs,double omega,double g,double upper) {
    const vti_cowling::Expansion c(upper),w(omega);
    return vti_cowling::Polynomial(hs,w*c,w*(1-whole_layer::target),g*c).trapped();
}

struct Sample {
    double c,f;
    double displacement=0,traction=0;
};

inline Sample sample_at(const Stack& m,const Ocean& o,double g,double c) {
    const Wave v(o,c);
    const auto y=whole_layer::propagate(m,o.w,v.k,g).direction;
    return {c,v.secular(o,Vec(y[I14],y[I24],0,0)),y[I14],y[I24]};
}

struct DrySurface {
    double w,stiffness;

    DrySurface(const Stack& m,double omega) : w(omega) {
        if (!(m.first==0 && w>0 && std::isfinite(w)))
            throw std::invalid_argument("Expected positive frequency and a dry surface");
        vti_cowling::validate(m.hs);
        for (size_t i=0;i<m.layers.size();++i) {
            vti_cowling::validate(m.layers[i]);
            if (!(m.h[i]>0 && std::isfinite(m.h[i])))
                throw std::invalid_argument("Expected positive finite thicknesses");
        }
        const auto& top=m.layers.empty() ? m.hs : m.layers.front();
        // Both the layer action and the halfspace tangent need this product.
        const double cl=top.c33*top.c44;
        if (!std::isnormal(cl))
            throw RayleighFailure(MatchIssue::Precision,"Unresolved free-surface stiffness",0);
        stiffness=std::sqrt(cl);
    }

    double wavenumber(double c) const {
        const double k=w/c;
        if (!(k>0 && std::isnormal(k)))
            throw std::domain_error("Unresolved free-surface wavenumber");
        // Check the physical scale before either propagator uses it.
        if (!std::isnormal(k*stiffness))
            throw std::domain_error("Unresolved free-surface stress scale");
        return k;
    }

    // Use the same stress per displacement as the whole-layer action.
    // All five entries then have the same units, even at zero traction.
    template<class State,class Real>
    void balance(State& y,const Real& k) const {
        const Real stress=k*stiffness;
        y[I13]*=stress;
        y[I24]/=stress;
    }
};

struct DrySample {
    double c,f;
    whole_layer::Minors direction;
};

inline DrySample sample_at(const Stack& m,const DrySurface& surface,double g,double c) {
    const double k=surface.wavenumber(c);
    auto y=whole_layer::propagate(m,surface.w,k,g).direction;
    surface.balance(y,k);
    const double norm=whole_layer::safe_norm(y);
    if (!(norm>0 && std::isfinite(norm)))
        throw std::domain_error("Unresolved free-surface direction");
    y/=norm;
    // Rows 2 and 4 are the two tractions. Their minor vanishes at a free surface.
    return {c,y[I24],y};
}

// At fixed frequency dF/dlog(c) = -dF/dlog(k), so F_log(k) has the
// same sign as the determinant to the left of a simple crossing.
inline double checked_tangent(const Scalar& f,const Eigen::Vector2d& scale,double amplitude,
                              double c,double left,int evaluations) {
    whole_layer::ad::check_finite(f);
    const double fw=f.derivatives()[0],fk=f.derivatives()[1];
    constexpr double roundoff=128*eps;
    const double noise=roundoff*amplitude;
    // The relative errors of numerator and denominator add in U.
    // Screen both derivatives using the same roundoff allowance as F.
    if (!(fw!=0 && fk!=0 &&
          roundoff*(scale[0]/std::abs(fw)+scale[1]/std::abs(fk))<=whole_layer::target &&
          std::signbit(fk)==std::signbit(left) &&
          std::abs(f.value())+noise<=whole_layer::target*std::abs(fk) &&
          std::isfinite(-c*fk/fw)))
        throw RayleighFailure(MatchIssue::Precision,"Unresolved Rayleigh tangent",evaluations);
    return -c*fk/fw;
}

inline double tangent(const Scalar& p,const Scalar& q,double c,double left,int evaluations) {
    const Scalar f=p+q;
    const Eigen::Vector2d scale=p.derivatives().cwiseAbs()+q.derivatives().cwiseAbs();
    return checked_tangent(f,scale,std::abs(p.value())+std::abs(q.value()),c,left,evaluations);
}

inline double group(const Stack& m,const DrySurface& surface,double g,const DrySample& root,
                    double left,int evaluations) {
    const double c=root.c,k=surface.wavenumber(c);
    const Scalar w(surface.w,Eigen::Vector2d(surface.w,0)),wave(k,Eigen::Vector2d(0,k));
    auto y=whole_layer::ad::bed(m,w,wave,g,whole_layer::ad::Boundary::Traction);
    surface.balance(y,wave);
    whole_layer::Minors value;
    Eigen::Matrix<double,5,2> derivatives;
    for (int i=0;i<5;++i) {
        whole_layer::ad::check_finite(y[i]);
        value[i]=y[i].value();
        derivatives.row(i)=y[i].derivatives().transpose();
    }
    const double norm=whole_layer::safe_norm(value);
    if (!(norm>0 && std::isfinite(norm) && (value/norm-root.direction).norm()<=whole_layer::target))
        throw RayleighFailure(MatchIssue::Precision,"Inconsistent free-surface state",evaluations);
    // Differentiate the unit direction. Near a zero, common exponential
    // growth can amplify even a small residual if the norm is held fixed.
    // Estimate roundoff from the full columns before projection.
    const whole_layer::Minors direction=value/norm;
    Eigen::Vector2d scale,df;
    for (int j=0;j<2;++j) {
        const whole_layer::Minors column=derivatives.col(j)/norm;
        scale[j]=std::max(1.,whole_layer::safe_norm(column));
        df[j]=column[I24]-direction[I24]*direction.dot(column);
    }
    return checked_tangent(Scalar(direction[I24],df),scale,1.,c,left,evaluations);
}

// Differentiate the homogeneous traction condition directly.
// Both a pressure node and a displacement node are admissible. The common
// exponential scale of C and S may be held fixed at a zero of the row.
inline double group(const Stack& m,const Ocean& o,double g,const Sample& root,double left,int evaluations) {
    const double c=root.c,k=o.w/c;
    const Scalar w(o.w,Eigen::Vector2d(o.w,0)),wave(k,Eigen::Vector2d(0,k));
    const auto y=whole_layer::ad::bed(m,w,wave,g,whole_layer::ad::Boundary::Traction);
    // Compare signed directions in the units used by Wave::secular.
    // The propagators can choose different positive normalizations.
    auto direction=[&](double d,double p) -> Pair {
        p/=o.rw2*o.h;
        return Pair(d,p)/std::hypot(d,p);
    };
    const Pair phase=direction(root.displacement,root.traction);
    const Pair ad=direction(y[I14].value(),y[I24].value());
    if (!((phase-ad).norm()<=whole_layer::target))
        throw RayleighFailure(MatchIssue::Precision,"Inconsistent Rayleigh bed state",evaluations);
    const auto& water=m.layers.front();
    const Scalar rw2=water.rho*w*w,b=o.g*wave/(w*w),water_q=rw2/water.c33;
    Scalar t=b*b-1;
    t.value()=o.coordinate(c); // retain the analytic partials near critical speed
    const Scalar n2=wave*wave+water_q*t,z=o.h*o.h*n2;
    if (z.value()>.25) {
        // Here t < 0. Divide both terms by -t*sinh(nu*h)/nu.
        // Use the rationalized row of Wave to avoid subtracting growing terms.
        const Scalar nu=sqrt(n2);
        const double v=nu.value(),e=std::exp(o.log_e(v));
        const double de=e*(1/v+2*o.h/std::expm1(-2*o.h*v));
        const Scalar tail(e,de*nu.derivatives());
        const Scalar a=(wave*wave-water_q)/(b*wave+nu);
        const Scalar p=-rw2*y[I14],q=(a-tail/t)*y[I24];
        return tangent(p,q,c,left,evaluations);
    }
    const auto cs=whole_layer::phi(z.value(),std::sqrt(std::max(0.,z.value())));
    double ds;
    if (std::abs(z.value())<=.25) {
        // S'(0)=1/6. Use the same entire series as the fluid propagator.
        const auto& s=disper26_math::detail::kEntireSCoeffs;
        ds=0;
        for (int n=int(s.size())-1;n>0;--n) ds=ds*z.value()+n*s[n];
        if (z.value()>0) ds*=std::exp(-std::sqrt(z.value()));
    } else {
        ds=(cs.ch-cs.first)/(2*z.value());
    }
    const Scalar ch(cs.ch,.5*cs.first*z.derivatives()),sh(cs.first,ds*z.derivatives());
    const Scalar p=rw2*t*o.h*sh*y[I14],q=(ch-b*wave*o.h*sh)*y[I24];
    return tangent(p,q,c,left,evaluations);
}

inline bool opposite(double a,double b) {
    return a!=0 && b!=0 && std::signbit(a)!=std::signbit(b);
}

constexpr int panels=8;
using Scan=std::array<Sample,2*panels+1>;

// A single interior zero with opposite signs on either side counts once.
// The endpoints here are the outer search boundaries, not panel edges.
template<class Trial>
inline std::pair<Trial,Trial> isolate(const std::array<Trial,2*panels+1>& samples,
                                      double left,int evaluations) {
    auto ambiguous=[&]() {
        throw RayleighFailure(MatchIssue::Ambiguous,"Ambiguous Rayleigh crossing",evaluations);
    };
    if (std::abs(samples.front().f)<=brent_residual ||
        std::abs(samples.back().f)<=brent_residual) ambiguous();
    Trial prev=samples.front(),lo=prev,hi=prev;
    bool zero=false;
    for (size_t i=1;i<samples.size();++i) {
        const Trial& next=samples[i];
        if (next.f==0) {
            if (zero) ambiguous();
            zero=true;
            continue;
        }
        if (opposite(prev.f,next.f)) {
            if (hi.c>lo.c || opposite(prev.f,left)) ambiguous();
            lo=prev;
            hi=next;
        } else if (zero) ambiguous();
        zero=false;
        prev=next;
    }
    if (!(hi.c>lo.c))
        throw RayleighFailure(MatchIssue::Lost,"No local Rayleigh crossing",evaluations);
    return {lo,hi};
}

// The reference and surface must come from the same stack and frequency.
// This finite local isolation check cannot exclude a hidden pair of roots.
template<class Surface>
inline RayleighCandidate match(const Stack& m,const Surface& surface,SolidGravity solid,
                               const RayleighReference& ref) {
    // A NaN neighbor could silently disappear when clipping the window.
    // Checking root identity and neighbor availability belongs to the adapter.
    auto speed=[](double c) { return c>0 && std::isfinite(c); };
    if (!(ref.omega==surface.w && ref.mode>=0 && speed(ref.c) &&
          (!ref.lower || speed(*ref.lower)) && (!ref.upper || speed(*ref.upper))))
        throw std::invalid_argument("Invalid ordinary Rayleigh reference");
    int evaluations=0;
    auto fail=[&](MatchIssue reason,const char* message) {
        throw RayleighFailure(reason,message,evaluations);
    };
    try {
        // Split adjacent reference speeds halfway in log(c). Limit each
        // side to one log-speed step of the external-wave scan.
        const double radius=std::exp(1./64);
        double a=ref.c/radius,b=ref.c*radius;
        if (ref.lower) a=std::max(a,std::sqrt(*ref.lower*ref.c));
        if (ref.upper) b=std::min(b,std::sqrt(*ref.upper*ref.c));
        constexpr double dc=whole_layer::target;
        const double g=solid.value();
        Surface zero=surface;
        bool loaded=g>0;
        if constexpr (std::is_same_v<Surface,Ocean>) {
            // Only the fast side of the water critical speed is eligible.
            a=std::max(a,surface.critical*(1+dc));
            zero.critical=zero.g=0;
            loaded=loaded || surface.g>0;
        }
        b=std::min(b,ordinary_cap(m));
        // Hold a window reaching the cutoff instead of clipping it.
        if (!trapped_window(m.hs,surface.w,g,b))
            fail(MatchIssue::Untrapped,"Rayleigh window reaches the trapping limit");
        if (!(a<ref.c*(1-dc) && b>ref.c*(1+dc)))
            fail(MatchIssue::Ambiguous,"Unresolved ordinary Rayleigh interval");

        auto value=[&](double c,const Surface& boundary,double gravity) {
            ++evaluations;
            return sample_at(m,boundary,gravity,c);
        };
        auto sample=[&](double c) { return value(c,surface,g); };
        // Confirm the orientation at the reference. This check uses
        // the same signed minors and normalization as the loaded solve.
        const double left=value(ref.c*(1-dc),zero,0).f,right=value(ref.c*(1+dc),zero,0).f;
        if (!opposite(left,right))
            fail(MatchIssue::Precision,"Unresolved zero-gravity Rayleigh reference");

        using Trial=decltype(sample(ref.c));
        std::array<Trial,2*panels+1> points;
        for (int i=-panels;i<=panels;++i) {
            const double c=ref.c+((i<0 ? a : b)-ref.c)*std::abs(i)/panels;
            points[i+panels]=sample(c);
        }
        const auto bracket=isolate(points,left,evaluations);
        // Keep the best residual even if later trials round worse.
        Trial root=std::abs(bracket.first.f)<=std::abs(bracket.second.f) ?
                   bracket.first : bracket.second;
        const auto refined=refine_bracket(bracket.first,bracket.second,
            [](const Trial& s){ return s.c; },
            [&](double c) {
                const auto trial=sample(c);
                if (std::abs(trial.f)<std::abs(root.f)) root=trial;
                return trial;
            });
        if (std::nextafter(refined.first.c,refined.second.c)<refined.second.c)
            fail(MatchIssue::Precision,"Unresolved Rayleigh bracket");
        const double c=root.c,error=std::abs(root.f);
        // These probes bracket the computed determinant. They cannot
        // bound a systematic propagation error shared by both samples.
        if (!(error<=brent_residual && c*(1-dc)>a && c*(1+dc)<b &&
              (loaded || std::abs(c-ref.c)<=dc*ref.c) &&
              opposite(sample(c*(1-dc)).f,right) && opposite(sample(c*(1+dc)).f,left)))
            fail(MatchIssue::Precision,"Unresolved Rayleigh root");
        const double u=group(m,surface,g,root,left,evaluations);
        return {ref,c,u,error,evaluations};
    } catch (const whole_layer::Unresolved& e) {
        throw RayleighFailure(MatchIssue::Precision,e.what(),evaluations);
    } catch (const std::domain_error& e) {
        throw RayleighFailure(MatchIssue::Precision,e.what(),evaluations);
    } catch (const RayleighFailure&) {
        throw;
    } catch (const std::runtime_error& e) {
        throw RayleighFailure(MatchIssue::Numerical,e.what(),evaluations);
    }
}

} // namespace rayleigh_local
} // namespace disper26::psv::coupled::solid_cowling
