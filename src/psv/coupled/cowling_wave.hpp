#pragma once

#include "../solid/cowling_field.hpp"
#include "../fluid/cowling.hpp"
#include <optional>

namespace disper26::psv::coupled::solid_cowling {

using cowling::Amplitude;
using cowling::Integrals;
using cowling::Point;
using fluid::Ocean;

// Keep x even when c rounds to g/omega or exp(x) vanishes. Above the
// critical speed the ordinary (signed) fluid coordinate is sufficient.
struct Wave {
    double c, k, t, a, n2;
    std::optional<double> log_t;
    Pair row; // surface traction as a linear form on the bed state
    double row22_scale; // keep the two terms before cancellation at a rigid root

    Wave(const Ocean& o,double value,bool logarithmic=false) {
        if (logarithmic && !(o.g>0))
            throw std::invalid_argument("log_t requires positive fluid gravity");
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

    // Multiply the arbitrary shear-free bed state by this factor to
    // obtain surface w=1. Select the better conditioned endpoint equation.
    Amplitude normalization(const Ocean& o,const Vec& bed,double pressure) const {
        const double b=(o.q-k*k)/o.rw2;
        if (n2<=0) {
            const double q=std::sqrt(-n2);
            const double s=q==0 ? o.h : std::sin(q*o.h)/q;
            const double surface=(std::cos(q*o.h)+a*s)*bed[0]+b*s*bed[1];
            return Amplitude::exponential(-std::log(std::abs(surface)),surface);
        }
        const double nu=std::sqrt(n2), z=nu*o.h;
        const double sh=-std::expm1(-2*z)/(2*nu), ch=(1+std::exp(-2*z))/2;
        const double u=(ch+a*sh)*bed[0], p=b*sh*bed[1];
        const double up=std::abs(u+p)/(std::abs(u)+std::abs(p));
        // With x=log(t), relative changes of t are changes of x even
        // when exp(x) rounds to zero. In that coordinate a tiny t does
        // not penalize the traction equation. The opposite endpoint may
        // lose all digits from cancellation on a bed-localized mode.
        const double down=std::abs(pressure)*(log_t ? 1. : std::abs(t)/(1+std::abs(t)));
        if (down>up) {
            const double log_abs_t=log_t ? *log_t : std::log(-t);
            return Amplitude::exponential(log_abs_t+z+std::log(o.rw2*sh/std::abs(bed[1])),
                                           log_t ? -bed[1] : bed[1]);
        }
        return Amplitude::exponential(-z-std::log(std::abs(u+p)),u+p);
    }
};

// Integrate the two water basis functions on [0,h] analytically.
// The evanescent basis uses both endpoints. For oscillatory water use
// cos(q*d), sin(q*d)/(q*h) from the surface, also at a pressure node.
struct WaterField {
    Two states, gram;
    int power=0;

    WaterField(const Ocean& o,const Wave& v,const Vec& bed,Amplitude factor) {
        if (v.n2>0) {
            const auto [bottom,e]=cowling::scaled_pair(bed.head<2>(),factor);
            // Compare both endpoints in displacement units. In particular
            // a change in the arbitrary basis scale cannot erase the top.
            const double norm=std::max(std::abs(bottom[0]),std::abs(bottom[1])/(o.rw2*o.h));
            if (!(norm>0 && std::isfinite(norm)))
                throw std::runtime_error("Invalid Cowling water scale");
            power=std::max(0,e+std::ilogb(norm));
            states << std::scalbn(1.,-power),std::scalbn(bottom[0],e-power),
                      0,std::scalbn(bottom[1],e-power);
            const double x=o.h*std::sqrt(v.n2);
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
            gram << square,mixed,mixed,square;
        } else {
            states << 1,-v.a*o.h,0,-o.rw2*v.t*o.h;
            const double x=o.h*std::sqrt(-v.n2), y=x*x;
            const double sinc=x==0 ? 1 : std::sin(x)/x;
            const double ss=x<.01 ? 1./3+y*(-1./15+y*(2./315-y/2835))
                                   : (1-sinc*std::cos(x))/(2*y);
            gram << 1-y*ss,.5*sinc*sinc,.5*sinc*sinc,ss;
        }
        gram*=o.h;
    }

    Integrals energy(const Ocean& o,const Wave& v,const Material& f) const {
        const Pair w=states.row(0), t=states.row(1);
        const Pair r=(o.g*w-t/f.rho)/(o.w*v.c);
        const double radial=f.rho*r.dot(gram*r);
        const double wr=f.rho*w.dot(gram*r);
        return {f.rho*w.dot(gram*w)+radial,t.dot(gram*t)/f.c33+2*o.g*v.k*wr,
                v.c*v.c*radial,0,2*power};
    }
};

inline Point water_point(const Ocean& o,const Wave& v,const Material& f,
                         double depth,int layer,const Vec& bed,Amplitude factor) {
    Pair y;
    int power=0;
    if (depth==0) y << 1,0;
    else if (v.n2>0) {
        const double nu=std::sqrt(v.n2);
        auto shape=[&](double d) {
            if (d==0) return Amplitude{0};
            return Amplitude::exponential(-nu*(o.h-d)+
                std::log(std::expm1(-2*nu*d)/std::expm1(-2*nu*o.h)));
        };
        const auto top=shape(o.h-depth), base=shape(depth);
        const auto [bottom,e]=cowling::scaled_pair(bed.head<2>(),factor);
        power=base.exponent+e;
        if (top.value!=0) power=std::max(power,top.exponent);
        y=bottom*std::scalbn(base.value,base.exponent+e-power);
        y[0]+=std::scalbn(top.value,top.exponent-power);
    } else {
        const double q=std::sqrt(-v.n2), s=q==0 ? depth : std::sin(q*depth)/q;
        y << std::cos(q*depth)-v.a*s,-o.rw2*v.t*s;
    }
    const double r=(o.g*y[0]-y[1]/f.rho)/(o.w*v.c);
    return {depth,layer,Vec(y[0],y[1],r,0),power};
}

struct Response {
    double ratio, eta, slope; // R, -kR and -dR/dc at fixed frequency
};

struct Field {
    Integrals total, solid, tail;
    std::vector<Point> points;
    Amplitude bed_pressure;
    std::optional<Response> response;
    double group_velocity;
    std::optional<double> dc_dgs;
};

template<class Trace>
inline Field field(const Stack& m,const Ocean& o,const Wave& v,
                   const Trace& trace,double coarse_pressure) {
    const Plane& plane=trace.plane;
    const Vec bed=plane.bed();
    const double p=cowling::pressure(plane);
    const Amplitude factor=v.normalization(o,bed,p);
    const auto s=cowling::reconstruct(m,trace,factor,true);
    Field out{};
    out.solid=s.total;
    out.tail=s.tail;
    out.total=s.total;
    out.total.add(WaterField(o,v,bed,factor).energy(o,v,m.layers[0]));
    double depth=0;
    for (int i=0;i<m.first;++i) {
        out.points.push_back(water_point(o,v,m.layers[i],depth,i,bed,factor));
        depth+=m.h[i];
        out.points.push_back(water_point(o,v,m.layers[i],depth,i,bed,factor));
    }
    out.points.insert(out.points.end(),s.points.begin(),s.points.end());
    for (const auto& point : out.points)
        if (!point.y.allFinite()) throw std::runtime_error("Nonfinite Cowling interface state");
    out.bed_pressure=Amplitude{-bed[1],factor.exponent}.normalized();
    out.bed_pressure.value*=factor.value;
    if (cowling::resolved_pressure(p,coarse_pressure)) {
        const double ratio=-bed[0]/bed[1];
        const double slope=cowling::slope(s.total,o.w,v.c,out.bed_pressure);
        if (std::isfinite(v.k*ratio) && std::isfinite(slope))
            out.response=Response{ratio,-v.k*ratio,slope};
    }
    const auto& e=out.total;
    out.group_velocity=e.i3/(v.c*e.i1);
    if (!(e.i1>0 && std::isfinite(e.i1) && std::isfinite(e.i2) && std::isfinite(out.group_velocity)))
        throw std::runtime_error("Invalid coupled Cowling energy");
    // I3 = c U I1. Keep the solid numerator on its own binary scale.
    if (out.response && std::abs(out.group_velocity)>128*eps*v.c) {
        const double dc=std::scalbn(v.c*v.c*s.total.wr/(o.w*e.i3),s.total.exponent-e.exponent);
        if (std::isfinite(dc) && (dc!=0 || s.total.wr==0)) out.dc_dgs=dc;
    }
    return out;
}

} // namespace disper26::psv::coupled::solid_cowling
