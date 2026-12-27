#pragma once

#include "cowling_scale.hpp"
#include <array>
#include <optional>

namespace disper26::compliance::solid_cowling::detail {
using namespace disper26::psv;

// Distances are below the bed. Keep user labels, including when a decimal
// request rounds to a slightly different sum of thicknesses.
struct Location {
    int layer;
    double depth, label;
};

inline std::vector<Location> locations(const Stack& m,const std::vector<double>& depths) {
    double last=-1;
    for (double d : depths) {
        if (!(d>=0 && d>last && std::isfinite(d)))
            throw std::invalid_argument("Expected increasing finite depths below the bed");
        last=d;
    }
    std::vector<Location> points;
    size_t j=0;
    double bottom=0;
    for (int i=m.first;i<int(m.layers.size()) && j<depths.size();++i) {
        bottom+=m.h[i];
        auto it=std::lower_bound(depths.begin()+j,depths.end(),bottom);
        if (it==depths.end() || (it!=depths.begin()+j && bottom-it[-1]<*it-bottom)) --it;
        const double spacing=i+1==int(m.layers.size()) ? m.h[i] : std::min(m.h[i],m.h[i+1]);
        const double tol=std::min(.25*spacing,(i-m.first+2)*eps*bottom);
        const bool snap=std::abs(*it-bottom)<=tol;
        while (j<depths.size() && depths[j]<bottom && !(snap && &depths[j]==&*it)) {
            points.push_back({i,depths[j],depths[j]});
            ++j;
        }
        if (snap) {
            points.push_back({i,bottom,depths[j]});
            points.push_back({i+1==int(m.layers.size()) ? -1 : i+1,bottom,depths[j]});
            ++j;
        }
    }
    for (;j<depths.size();++j) points.push_back({-1,depths[j],depths[j]});
    return points;
}

// On the decaying subspace, exp(-d D) = exp(-d q_s) [I-phi (D-q_s I)].
// Obtain q_s from the compensated product, and the gap from q_f^2-q_s^2.
// The limit phi=d works at the repeated static rate as well.
inline cowling::Point tail_point(const Material& p,const CowlingSolid::Halfspace& hs,
        double omega,double k,double gs,Pair u,int power,double d) {
    const double s=omega/p.vs(), a=omega/p.vp();
    const double gap=std::hypot(s*s-a*a,2*gs*k/(p.vs()*p.vp()))/hs.sum;
    const double slow=hs.product/(.5*(hs.sum+gap));
    // Both meshes share this rate. One ulp in the decay argument
    // changes a squared amplitude by about 2 eps q_s d.
    if (2*eps*(slow*d)>1.e-9)
        throw std::runtime_error("Unresolved Cowling tail attenuation");
    const double phi=gap==0 ? d : -std::expm1(-gap*d)/gap;
    const auto decay=cowling::Amplitude::exponential(-slow*d);
    const Two b=tail_generator(p,hs.z,k)-slow*Two::Identity();
    u=(u-phi*(b*u)).eval()*decay.value;
    power+=decay.exponent;
    cowling::rescale(u,power);
    return {d,-1,lift(hs.z)*u,power};
}

// In the halfspace B=t-2Lkr and J=s-2Lkw satisfy
// B''=(k^2-w^2/Vp^2) B + rho*g*k J/L and the second equation
// interchanges B,J and C,L. Project B before propagating. At g=0
// it has exactly zero slow (SV) component, however deep the sample.
struct TailDilatation {
    Scaled slow,fast;
    double qs=0,qf=0;

    void initialize(const Material& p,const CowlingSolid::Halfspace& hs,
                    double w,double k,double gs,const Pair& u,int power) {
        const Vec y=lift(hs.z)*u;
        const double b=std::fma(-2*p.c44*k,y[2],y[1]);
        const double j=std::fma(-2*p.c44*k,y[0],y[3]);
        const double s=w/p.vs(), a=w/p.vp(), diff=s*s-a*a;
        const double coupling=gs*k/(p.vs()*p.vp());
        const double gap2=std::hypot(diff,2*coupling);
        qf=.5*(hs.sum+gap2/hs.sum);
        qs=hs.product/qf;
        // Rationalize (gap2-diff)/2 when gravity is small.
        const double fraction=gap2==0 ? 0 : coupling/gap2;
        const double mix=gap2==0 ? 0 : 2*fraction*(coupling/(gap2+diff));
        const double cross=fraction*(p.vp()/p.vs())*j;
        slow={mix*b-cross,power};
        fast={(1-mix)*b+cross,power};
    }

    // h=0 samples the point, h=infinity integrates the entire tail.
    Scaled square(double d,double h=0) const {
        auto decay=[&](Scaled value,double q) {
            if (!value.fraction) return value;
            if (2*eps*(q*d)>1.e-9)
                throw std::runtime_error("Unresolved dilatation attenuation");
            const auto a=cowling::Amplitude::exponential(-q*d);
            return value*Scaled(a.value,a.exponent);
        };
        const auto a=decay(slow,qs), b=decay(fast,qf);
        if (!h) return (a+b)*(a+b);
        auto integral=[&](double q) { return -std::expm1(-q*h)/q; };
        const double ss=integral(2*qs), ff=integral(2*qf), sf=integral(qs+qf);
        // Complete the square to keep the Gram integral nonnegative.
        const auto sum=a+b*(sf/ss);
        return sum*sum*ss+b*b*std::max(0.,std::fma(-sf/ss,sf,ff));
    }
};

// Transform t to t-2 L k r before taking a square. Subtracting the
// three large integrated terms afterwards loses the small dilatation.
inline Mat strain_moment(const Slab& slab,const Vec& y,double lk) {
    Slab transformed=slab;
    const double shift=2*lk/slab.scale;
    transformed.a.row(1)-=shift*transformed.a.row(2);
    transformed.a.col(2)+=shift*transformed.a.col(1);
    Vec state=y;
    state[1]=std::fma(-shift,state[2],state[1]);
    Mat result=moments(transformed,state);
    // If roundoff in the largest moment can exceed the relative target
    // for B^2, integrate the squared strain itself. For x in [0,1] the
    // projection of x^n onto shifted Legendre polynomial j is
    // (n!)^2/((n-j)!(n+j+1)!). Parseval gives a sum of squares even
    // at a dilatation node. Use the same 64-term cap as moments().
    if (result(1,1)*1.e-9<=eps*result.cwiseAbs().maxCoeff()) {
        std::array<double,64> coefficients{};
        Vec term=state;
        for (int n=0;n<64;++n) {
            double weight=1./(n+1);
            for (int j=0;j<=n;++j) {
                coefficients[j]+=weight*term[1];
                weight*=double(n-j)/(n+j+2);
            }
            term=(transformed.a*term)/(n+1);
        }
        double square=0;
        for (int j=0;j<64;++j) square+=(2*j+1)*coefficients[j]*coefficients[j];
        result(1,1)=slab.height*square;
    }
    return unscale(result,slab.scale);
}

inline Mat tail_strain_moment(const Material& p,const CowlingSolid::Halfspace& hs,
                              double k,const Pair& u) {
    Basis v=lift(hs.z);
    v(1,1)-=2*p.c44*k;
    const Two adj=hs.sum*Two::Identity()-tail_generator(p,hs.z,k);
    const Vec a=v*u, b=v*(adj*u);
    return (a*a.transpose()+b*b.transpose()/hs.product)/(2*hs.sum);
}

// The QR traversal is shared with Step 3. Consumer receives physical
// one-sided states and integrals in the transformed basis, plus exponents.
template<class Consumer>
struct Visitor {
    const Stack& model;
    const std::vector<Location>& points;
    double omega,k,gs;
    Consumer& consume;
    const CowlingSolid::Halfspace& halfspace;
    int extended;
    double start=0;
    Pair initial=Pair::Zero();
    TailDilatation dil;
    int initial_power=0;
    size_t next=0;
    double top=0;
    int step=0;

    Visitor(const Stack& m,const std::vector<Location>& requests,double w,
            const CowlingSolid::Trace& trace,Consumer& output)
        : model(m),points(requests),omega(w),k(trace.k),gs(trace.gravity),
          consume(output),halfspace(trace.tail),extended(int(m.layers.size())) {
        // On an exact continuation of the halfspace, repeated QR solves
        // can accumulate error in a nearly repeated decaying pair. Anchor
        // the analytic solution at the top, retaining each layer's label.
        while (extended>m.first) {
            const auto& p=m.layers[extended-1];
            if (p.rho!=m.hs.rho || p.c33!=m.hs.c33 || p.c44!=m.hs.c44 ||
                p.c13!=m.hs.c13 || p.c11!=m.hs.c11 || p.c66!=m.hs.c66) break;
            --extended;
        }
    }

    void slab(const Slab& s,Vec y,int power,const cowling::Integrals& e,bool last) {
        const int i=s.index;
        const auto& p=model.layers[i];
        ++step;
        const double base=top+(last ? model.h[i] : step*s.height);
        if (i>=extended) {
            if (i==extended && step==1) {
                const Vec state=exponential(s.a)*y;
                initial << state[0],state[2];
                initial_power=power;
                start=top;
                dil.initialize(p,halfspace,omega,k,gs,initial,initial_power);
            }
            const auto state=tail_point(p,halfspace,omega,k,gs,initial,initial_power,base-start);
            y=state.y;
            power=state.exponent;
            y[1]/=s.scale;
            y[3]/=s.scale;
        }
        while (next<points.size() && points[next].layer==i && points[next].depth<=base) {
            const auto& point=points[next++];
            const Mat a=((base-point.depth)/s.height)*s.a;
            Vec state=exponential(a)*y;
            state[1]*=s.scale;
            state[3]*=s.scale;
            consume.point(point,p,state,power,i>=extended ?
                          std::optional<Scaled>(dil.square(point.depth-start)) : std::nullopt);
        }
        std::optional<Scaled> square;
        if (i>=extended) square=dil.square(top-start+(step-1)*s.height,s.height);
        consume.moment(i,p,strain_moment(s,y,p.c44*k),2*power,e,square);
        if (last) { top=base; step=0; }
    }

    void tail(const CowlingSolid::Halfspace& hs,Pair u,int power,const cowling::Integrals& e) {
        const auto& p=model.hs;
        if (extended<int(model.layers.size())) {
            const auto state=tail_point(p,hs,omega,k,gs,initial,initial_power,top-start);
            u << state.y[0],state.y[2];
            power=state.exponent;
        } else {
            start=top;
            dil.initialize(p,hs,omega,k,gs,u,power);
        }
        while (next<points.size()) {
            const auto& point=points[next++];
            if (point.layer!=-1) throw std::logic_error("Missing solid sample");
            try {
                const auto state=tail_point(p,hs,omega,k,gs,u,power,point.depth-top);
                consume.point(point,p,state.y,state.exponent,dil.square(point.depth-start));
            } catch (const std::runtime_error&) {
                // A distance beyond the scaled exponent range affects
                // only this request. Keep the analytic integral intact.
                consume.unavailable(point);
            }
        }
        consume.moment(-1,p,tail_strain_moment(p,hs,k,u),2*power,e,
                       dil.square(top-start,std::numeric_limits<double>::infinity()));
    }
};

} // namespace disper26::compliance::solid_cowling::detail
