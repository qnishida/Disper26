#pragma once

#include "solid_cowling.hpp"
#include "../solid/cowling_whole_layer_ad.hpp"

namespace disper26::psv::coupled::solid_cowling {

// Internal, local compliance estimate. No global branch index or field.
struct ExternalCandidate {
    double c,log_t,group_velocity,ratio,residual;
    int evaluations;
};

namespace external_local {

inline double rigid(const Ocean& o) {
    double x=incompressible_seed(o);
    for (int i=0;i<16;++i) {
        const LoadTerms z(o,GravityPoint(o,x),x);
        const double next=x-(z.e-z.a)/z.derivative;
        if (next==x || std::abs(z.residual(0,0))<=4*eps) break;
        x=next;
    }
    if (!(std::isfinite(x) &&
          std::abs(LoadTerms(o,GravityPoint(o,x),x).residual(0,0))<=brent_residual))
        throw Failure(Reason::Precision,"Unresolved rigid ocean root",0,0);
    return x;
}

// R is a requested output. A water-column scale can mask a large
// relative discrepancy for a stiff bed.
inline bool resolved_response(double ratio,double differentiated) {
    return std::isfinite(ratio) && ratio!=0 &&
           std::abs(differentiated-ratio)<=whole_layer::target*std::abs(ratio);
}

constexpr double coordinate_tolerance=1.e-12;

// F=E/t-A-rho*w^2*R, R=displacement / Lagrangian pressure.
// At fixed x=log(t), d log k / d log w = 2. At fixed w, d log k / dx = s.
// Differentiate the unscaled equation, then apply the same positive scale
// to both partials. This also gives U=c/2 when exp(x) underflows.
inline double group(const Ocean& o,const Wave& wave,const whole_layer::ad::Scalar& r,
                    int evaluations) {
    const double x=wave.log_t.value(),k2=wave.k*wave.k,t=wave.t;
    const GravityPoint p(o,x);
    const LoadTerms z(o,p,x);
    const double nu=std::sqrt(wave.n2), nu_w=(2*k2+o.q*t)/nu;
    const double loge_w=nu_w*(1/nu-2*o.h/(-std::expm1(-2*nu*o.h)));
    const double a_w=(4*k2-2*o.q-p.a*(2*wave.a+nu_w))/(wave.a+nu);
    const double s=.5*t/(1+t),scale=std::exp(-std::max(0.,p.loge-x));
    const double rw=r.derivatives()[0],rk=r.derivatives()[1];
    const double fx=z.derivative-z.rw2*s*rk;
    const double fw=z.e*loge_w-scale*a_w-z.rw2*(2*r.value()+rw+2*rk);
    const double den=2*fx-s*fw;
    const double ax=z.e*std::abs(p.loge_x-1)+scale*std::abs(p.ax)+z.rw2*s*std::abs(rk);
    const double aw=z.e*std::abs(loge_w)+scale*std::abs(a_w)+
                    z.rw2*(2*std::abs(r.value())+std::abs(rw)+2*std::abs(rk));
    // Allow for uncertainty in the solid partials as well as the final sums.
    if (!(std::abs(fx)>whole_layer::target*ax &&
          std::abs(den)>whole_layer::target*(2*ax+s*aw)))
        throw Failure(Reason::Ambiguous,"Unresolved external-wave tangent",evaluations,1);
    const double u=wave.c*fx/den;
    if (!(fx<0 && u>128*eps*wave.c && std::isfinite(u)))
        throw Failure(Reason::Ambiguous,"Expected positive external-wave group velocity",evaluations,1);
    // Screen one perturbation at a time in R, log(w) or log(k) in the
    // solid calculation. At fixed ocean parameters, |dx| = rw2 |dR/Fx|.
    // This local conditioning test does not bound all propagation errors.
    const double noise=128*eps*std::max({std::abs(r.value()),std::abs(rw),std::abs(rk)});
    if (!(noise<=whole_layer::target*std::abs(r.value()) &&
          z.rw2*noise<=coordinate_tolerance*std::abs(fx)))
        throw Failure(Reason::Precision,"Ill-conditioned external-wave response",evaluations,1);
    return u;
}

struct Sample {
    double x,f,pressure,displacement;
};

// A sampled zero already counted once must separate opposite signs.
// Equal signs indicate a second crossing or an unresolved tangency.
inline bool new_crossing(double prior,double previous,double next) {
    if (next==0) return true;
    if (previous==0) return std::signbit(prior)==std::signbit(next);
    return std::signbit(previous)!=std::signbit(next);
}

// For t rounded to zero, all three probes share the same rounded log(E).
// Check x + 2 h w^2/g separately, retaining the cancellation in binary64
// expansions. The remaining terms are small and k = w^2/g in this limit.
inline bool deep_coordinate(const Ocean& o,const Wave& wave,double ratio,double dx) {
    using vti_cowling::Expansion;
    const double x=*wave.log_t;
    const double shift=(Expansion(2)*o.h*o.w*o.w+Expansion(o.g)*x).value()/o.g;
    const double load=GravityPoint(o,x).a+o.rw2*ratio;
    return load>0 && std::abs(std::log(2*wave.k)-std::log(load)-shift)<=dx;
}

} // namespace external_local

// Look only near the rigid ocean speed. A finite scan can detect competing
// crossings and poles, but cannot exclude an unresolved pair between probes.
// Use gravity in both media for external waves. Explicit zero solid gravity
// is useful for controls. There is no retry through the counting solver.
inline ExternalCandidate external_candidate(const Stack& m,double omega,VtiCowlingSolid solid) {
    using external_local::Sample;
    const Ocean o=checked_ocean<VtiCowlingSolid>(m,omega);
    if (!(o.g>0)) throw std::invalid_argument("Expected positive ocean gravity");
    const double g=solid.gravity();
    int evaluations=0;
    auto fail=[&](Reason r,const char* message) {
        throw Failure(r,message,evaluations,1);
    };
    try {
        const double center=external_local::rigid(o);
        // log(1+t) = 2 log(c_critical/c). Limit the fast side in x as
        // well, so a rounded deep-water speed never removes the bracket.
        // Ten 1/64 steps on the slow side cover the 0.135 log-speed
        // shift of the 466.65 s soft-bed control with an endpoint margin.
        constexpr int panels=10;
        constexpr double radius=panels/64.;
        const double q=std::log1p(std::exp(center));
        const double left=q>2*radius ?
            std::max(center-1,std::log(std::expm1(q-2*radius))) : center-1;
        const double right=std::log(std::expm1(q+2*radius));
        if (!(std::isfinite(left) && std::isfinite(right) && left<center && center<right))
            fail(Reason::Precision,"Unresolved external-wave search interval");
        const vti_cowling::Expansion c(Wave(o,left,true).c);
        if (!vti_cowling::Polynomial(m.hs,omega*c,omega,g*c).trapped())
            fail(Reason::Untrapped,"Local interval leaves the trapped sheet");

        int orientation=0;
        auto sample=[&](double x) -> Sample {
            ++evaluations;
            const Wave v(o,x,true);
            whole_layer::Minors y;
            try {
                y=whole_layer::propagate(m,omega,v.k,g).direction;
            } catch (const std::domain_error& e) {
                throw Failure(Reason::Untrapped,e.what(),evaluations,1);
            }
            const double d=y[I14],p=y[I24];
            if (!(std::abs(p)>128*eps*std::hypot(p,o.rw2*o.h*d)))
                fail(Reason::PressureNode,"Unresolved pressure at the seabed");
            if (!orientation) orientation=p>0 ? 1 : -1;
            if (orientation*p<0)
                fail(Reason::Ambiguous,"Pressure changes sign near the external wave");
            return {x,orientation*v.secular(o,Vec(d,p,0,0)),p,d};
        };
        Sample prev=sample(left),lo=prev,hi=prev;
        int roots=0;
        auto scan=[&](double x) {
            const Sample next=sample(x);
            if (external_local::new_crossing(lo.f,prev.f,next.f)) {
                if (++roots>1) fail(Reason::Ambiguous,"Competing local external-wave roots");
                lo=prev;
                hi=next;
            }
            prev=next;
        };
        if (std::abs(prev.f)<=brent_residual)
            fail(Reason::Ambiguous,"External-wave root at the search boundary");
        for (int i=1;i<=panels;++i) scan(left+(center-left)*i/panels);
        for (int i=1;i<=panels;++i) scan(std::log(std::expm1(q+2*radius*i/panels)));
        if (roots!=1 || std::abs(prev.f)<=brent_residual)
            fail(Reason::Ambiguous,"No isolated external-wave root inside the search interval");

        for (int i=0;i<80 && hi.f!=0;++i) {
            const double x=lo.x+(hi.x-lo.x)*.5;
            if (x==lo.x || x==hi.x) break;
            const Sample trial=sample(x);
            if (trial.f==0 || std::signbit(lo.f)!=std::signbit(trial.f)) hi=trial;
            else lo=trial;
        }
        const auto& root=std::abs(lo.f)<std::abs(hi.f) ? lo : hi;
        const double x=root.x,ratio=-root.displacement/root.pressure;
        const Wave wave(o,x,true);
        const LoadTerms z(o,GravityPoint(o,x),x);
        const double error=std::abs(z.residual(1,ratio));
        if (!(x>left && x<right && (hi.f==0 || hi.x-lo.x<=4*eps*std::max(1.,std::abs(x))) &&
              std::abs(root.f)<=brent_residual && error<=brent_residual))
            fail(Reason::Precision,"Unresolved external-wave coordinate or residual");
        // A small residual alone can result from rounding the large
        // log terms to the same value. Require a resolved sign change
        // within the absolute log-coordinate tolerance, even at f=0.
        constexpr double dx=external_local::coordinate_tolerance;
        if (!(x-dx>left && x+dx<right && x-dx<x && x<x+dx))
            fail(Reason::Precision,"Insufficient external-wave coordinate resolution");
        const auto below=sample(x-dx),above=sample(x+dx);
        // Pressure orientation makes f a positive multiple of F. Positive
        // energy and positive group velocity require a downward crossing.
        if (!(below.f>0 && above.f<0))
            fail(Reason::Precision,"Unresolved external-wave crossing");
        const auto r=whole_layer::ad::response(m,omega,wave.k,g);
        if (!external_local::resolved_response(ratio,r.value()))
            fail(Reason::Precision,"Unresolved differentiated seabed response");
        if (wave.t==0 && !external_local::deep_coordinate(o,wave,ratio,dx))
            fail(Reason::Precision,"Unresolved deep-water log coordinate");
        const double u=external_local::group(o,wave,r,evaluations);
        return {wave.c,x,u,ratio,std::max(error,std::abs(root.f)),evaluations};
    } catch (const whole_layer::Unresolved& e) {
        throw Failure(Reason::Precision,e.what(),evaluations,1);
    } catch (const std::domain_error& e) {
        throw Failure(Reason::Precision,e.what(),evaluations,1);
    } catch (const Failure&) {
        throw;
    } catch (const std::runtime_error& e) {
        throw Failure(Reason::Numerical,e.what(),evaluations,1);
    }
}

} // namespace disper26::psv::coupled::solid_cowling
