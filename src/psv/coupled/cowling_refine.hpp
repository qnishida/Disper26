#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace disper26::psv::coupled::solid_cowling {

// Brent-Dekker on finite, signed samples. The caller retains any useful
// intermediate samples and checks the physical residual and orientation.
// A small residual alone does not resolve the coordinate. If the step
// budget runs out, the caller must check the returned bracket width.
template<class Sample,class Coord,class Eval>
inline std::pair<Sample,Sample> refine_bracket(Sample a,Sample b,Coord x,Eval sample,
                                              int max_steps=std::numeric_limits<int>::max()) {
    if (!(x(a)<x(b) && std::isfinite(a.f) && std::isfinite(b.f)))
        throw std::invalid_argument("Invalid Cowling bracket");
    if (a.f==0) return {a,a};
    if (b.f==0) return {b,b};
    if (std::signbit(a.f)==std::signbit(b.f))
        throw std::invalid_argument("Expected opposite Cowling signs");
    if (std::abs(a.f)<std::abs(b.f)) std::swap(a,b);
    Sample c=a;
    double d=x(c);
    bool bisected=true;
    for (int i=0;i<max_steps;++i) {
        const double xa=x(a),xb=x(b),xc=x(c);
        const double lo=std::min(xa,xb),hi=std::max(xa,xb);
        const double mid=lo+.5*(hi-lo);
        if (mid==lo || mid==hi) break;

        // Interpolate the offset from b, the endpoint with smaller |f|.
        double step;
        if (a.f!=c.f && b.f!=c.f) {
            step=(xa-xb)*(b.f/(a.f-b.f))*(c.f/(a.f-c.f))
                +(xc-xb)*(a.f/(c.f-a.f))*(b.f/(c.f-b.f));
        } else {
            step=(xa-xb)*(b.f/(b.f-a.f));
        }
        const double previous=bisected ? xb-xc : xc-d;
        const bool accept=std::isfinite(step) &&
            (step==0 || std::signbit(step)==std::signbit(xa-xb)) &&
            std::abs(step)<=.75*(hi-lo) && std::abs(step)<.5*std::abs(previous);
        double s=accept ? xb+step : mid;
        // Advance one representable value if interpolation rounds back to b.
        if (s==xb) s=std::nextafter(xb,xa);
        bisected=!accept || !(lo<s && s<hi);
        if (bisected) s=mid;
        const Sample t=sample(s);
        if (!std::isfinite(t.f)) throw std::domain_error("Nonfinite Cowling residual");
        if (t.f==0) return {t,t};
        d=xc;
        c=b;
        if (std::signbit(t.f)==std::signbit(a.f)) a=t;
        else b=t;
        if (std::abs(a.f)<std::abs(b.f)) std::swap(a,b);
    }
    if (x(a)>x(b)) std::swap(a,b);
    return {a,b};
}

} // namespace disper26::psv::coupled::solid_cowling
