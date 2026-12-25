#pragma once

#include "solid_cowling.hpp"

namespace disper26::compliance::solid_cowling::vti {
using namespace disper26::psv;

// The additional variations are density at fixed speeds and eta, and
// the common increment dA=dC=dF. Neither is a seventh material axis.
enum Stiffness : size_t { A,C,F,L,N,Rho };
enum Velocity : size_t { Density,Vph,Vpv,Vsh,Vsv,Eta };
using Gradient=std::array<detail::Sum,8>;
constexpr size_t density_at_speed=6, compression=7;

namespace integration {
using detail::Location;
using Halfspace=VtiCowlingSolid::Halfspace;

// Schur complement of the slow exponential in the two-mode Gram
// matrix. Direct subtraction loses the integral at a strain node when
// gap*h is small. For finite slabs x <= 0.5, use the positive series
// for (sinhc(x)-sinhc(y))/(x^2-y^2).
inline double remainder_weight(double slow,double gap,double h,double ss) {
    if (!h) return 0;
    const double fast=slow+gap, sum=slow+fast;
    if (std::isinf(h)) return std::pow(gap/sum,2)/(2*fast);
    const double x=.5*sum*h, y=.5*gap*h;
    double powers=1, ypower=1, factorial=6, series=1./6;
    for (int n=2;n<=16;++n) {
        ypower*=y*y;
        powers=powers*x*x+ypower;
        factorial*=(2*n)*(2*n+1);
        series+=powers/factorial;
        if (powers/factorial<=eps*series) break;
    }
    auto sinhc=[](double t) { return t==0 ? 1. : std::sinh(t)/t; };
    return h*(h/ss)*std::exp(-2*x)*y*y*(sinhc(x)+sinhc(y))*series;
}

// Project linear functionals of each Taylor coefficient in the original
// bounded slab coordinates. Transforming the entire generator can amplify
// its norm by C/L in very soft layers. The slab norm is at most 1/2, so
// after 24 terms the omitted amplitude is below 2e-31 of the state scale.
inline Mat strain_integrals(const Slab& s,const Vec& y,const Material& p,double k) {
    constexpr int terms=24;
    std::array<Vec,terms> legendre;
    for (auto& x : legendre) x.setZero();
    Vec term=y;
    for (int n=0;n<terms;++n) {
        const double t=term[1]*s.scale;
        const Vec projected(std::fma((p.c13-p.c33)*k,term[2],t),
                            std::fma(p.c13*k,term[2],t),term[2],0.);
        double weight=1./(n+1);
        for (int j=0;j<=n;++j) {
            legendre[j]+=weight*projected;
            weight*=double(n-j)/(n+j+2);
        }
        term=(s.a*term)/(n+1);
    }
    Mat sum=Mat::Zero();
    for (int j=0;j<terms;++j) sum+=(2*j+1)*(legendre[j]*legendre[j].transpose());
    return s.height*sum;
}

// Real action of exp(-d D). Use the polynomial discriminant for the
// rate gap, including at a Jordan block. Factor out the slow envelope.
struct Tail {
    const Halfspace& hs;
    double slow=0,gap=0;
    bool conjugate=false;
    Pair u;
    int power=0;
    std::optional<detail::TailDilatation> iso;
    std::optional<Pair> slow_compression;

    void initialize(const Material& p,double w,double k,double gs,Pair initial,int exponent) {
        u=initial;
        power=exponent;
        int shift;
        const double unit=std::frexp(k,&shift);
        const vti_cowling::Polynomial poly(p,std::scalbn(w,-shift),unit,std::scalbn(gs,-shift));
        conjugate=poly.disc.sign()<0;
        gap=std::scalbn(std::sqrt(std::abs(poly.disc.value()))/poly.cl.value()/
                        std::scalbn(hs.sum,-shift),shift);
        slow=conjugate ? hs.sum/2 : hs.product/(.5*(hs.sum+gap));
        if (!(std::isfinite(gap) && slow>0 && std::isfinite(slow)))
            throw std::runtime_error("Unresolved VTI attenuation");
        // Only an exactly isotropic P-SV block permits the uncoupled
        // fast compression mode. N does not enter the P-SV equations.
        if (p.c11==p.c33 &&
            (vti_cowling::Expansion(p.c33)-2*vti_cowling::Expansion(p.c44)-p.c13).sign()==0) {
            iso.emplace();
            iso->initialize(p,{hs.z,hs.sum,hs.product},w,k,gs,u,power);
        } else if (!conjugate && gap>0) {
            // Eliminate q^2 r from the two modal equations. For B=q w-k r,
            // alpha=C-F-L, X=L k^2-rho omega^2, Z=A k^2-rho omega^2,
            // (CL q^2-LX-alpha k J) B =
            //   k [LX+alpha(k J-Z)] r + gamma(L q r-alpha k w).
            // The bracket vanishes at isotropy. Form it with expansions,
            // before any rounded eigenvectors enter the projection.
            using vti_cowling::Expansion;
            const Expansion alpha=Expansion(p.c33)-p.c13-p.c44;
            const auto lx=p.c44*poly.x;
            const auto mix=lx+alpha*(unit*poly.j-poly.z);
            const double q=std::scalbn(slow,-shift);
            const double left=(poly.cl*q*q).value(), right=(lx+alpha*unit*poly.j).value();
            // Use the direct projection if the eliminated equation is
            // itself ill-conditioned at the requested relative tolerance.
            if (std::abs(left-right)*1.e-9>16*eps*(std::abs(left)+std::abs(right))) {
                const double scale=std::scalbn(1/(left-right),shift);
                slow_compression=Pair(-(poly.gamma*alpha*unit).value()*scale,
                                       (unit*mix+poly.gamma*p.c44*q).value()*scale);
            }
        }
    }

    // Once the modes separate, forming the attenuated state with one
    // exponent can erase an entire derivative (e.g. F=-L, g=0). Keep
    // both modal coefficients of each linear functional until integration.
    bool separated(double d) const { return !conjugate && gap*d>1; }

    Gradient modal(const Material& p,double w,double k,double gs,double d,double h) const {
        const double fast=slow+gap;
        // Above the fast attenuation limit, keep slow contributions only
        // if even the full binary64 coefficient range cannot bridge the
        // gap (exp(-1600) < eps * min_subnormal / max_double).
        const bool lost=2*eps*(fast*d)>1.e-9;
        if (2*eps*(slow*d)>1.e-9 || (lost && gap*d<1600))
            throw std::runtime_error("Unresolved VTI modal attenuation");
        const auto as=cowling::Amplitude::exponential(-slow*d);
        const auto af=lost ? cowling::Amplitude{0} : cowling::Amplitude::exponential(-fast*d);
        // P_s=(q_f I-D)/gap. Recover the smaller diagonal using det P_s=0.
        const double diff=(hs.d(1,1)-hs.d(0,0))/gap;
        const double x=-hs.d(0,1)/gap, y=-hs.d(1,0)/gap;
        const double large=.5*(1+std::abs(diff)), small=x*y/large;
        const double a=diff>=0 ? large : small, b=diff>=0 ? small : large;
        const Pair us(a*u[0]+x*u[1],y*u[0]+b*u[1]);
        const Pair uf(b*u[0]-x*u[1],a*u[1]-y*u[0]);
        struct Modes { Scaled s,f; bool resolved; };
        auto project=[&](double vs,double vf) {
            return Modes{Scaled(vs*as.value,power+as.exponent),Scaled(vf*af.value,power+af.exponent),
                         !lost || vs!=0 || vf==0};
        };
        const auto vertical=project(us[0],uf[0]), radial=project(us[1],uf[1]);
        const auto strain=project(slow*us[0],fast*uf[0]);
        const auto shear=project(hs.z.row(1).dot(us),hs.z.row(1).dot(uf));
        const auto stress=project(hs.z.row(0).dot(us),hs.z.row(0).dot(uf));
        double bs=std::fma(slow,us[0],-k*us[1]);
        if (slow_compression && std::abs(bs)*1.e-9<=16*eps*(std::abs(slow*us[0])+std::abs(k*us[1])))
            bs=slow_compression->dot(us);
        const auto div=iso ? project(std::scalbn(iso->slow.fraction,iso->slow.exponent-power)/p.c33,
                                     std::scalbn(iso->fast.fraction,iso->fast.exponent-power)/p.c33) :
                             project(bs,std::fma(fast,uf[0],-k*uf[1]));
        auto integral=[&](double q) { return h ? -std::expm1(-q*h)/q : 1.; };
        const double ss=integral(2*slow), sf=integral(hs.sum), ff=integral(2*fast);
        auto product=[&](Modes v,Modes t) {
            return v.s*t.s*ss+(v.s*t.f+v.f*t.s)*sf+v.f*t.f*ff;
        };
        const double remainder=remainder_weight(slow,gap,h,ss);
        auto square=[&](Modes v) {
            const Scaled sum=v.s+v.f*(sf/ss);
            return sum*sum*ss+v.f*v.f*remainder;
        };
        Gradient g{};
        g[A].add(square(radial)*k*k);
        g[C].add(square(strain));
        g[F].add(product(radial,strain)*(-2*k));
        g[L].add(square(shear)/p.c44/p.c44);
        g[Rho].add((square(vertical)+square(radial))*(-w*w));
        g[Rho].add(product(vertical,radial)*(2*gs*k));
        g[density_at_speed]=g[Rho];
        g[density_at_speed].add(square(stress)/p.c33/p.rho);
        g[density_at_speed].add(square(shear)/p.c44/p.rho);
        g[density_at_speed].add(g[A].value*vti_cowling::horizontal(p)/p.rho);
        g[compression].add(square(div));
        g[A].resolved=radial.resolved;
        g[C].resolved=strain.resolved;
        g[F].resolved=radial.resolved && strain.resolved;
        g[L].resolved=shear.resolved;
        g[Rho].resolved=vertical.resolved && radial.resolved;
        g[density_at_speed].resolved=g[Rho].resolved && shear.resolved && stress.resolved;
        g[compression].resolved=div.resolved;
        return g;
    }

    cowling::Point state(double depth) const {
        if (2*eps*(std::max(slow,conjugate ? gap : 0.)*depth)>1.e-9)
            throw std::runtime_error("Unresolved VTI tail phase or attenuation");
        double a=1, phi=depth;
        if (conjugate) {
            const double phase=.5*gap*depth;
            a=std::cos(phase);
            if (phase!=0) phi=depth*(std::sin(phase)/phase);
        } else if (gap*depth!=0) phi=-std::expm1(-gap*depth)/gap;
        const auto scale=cowling::Amplitude::exponential(-slow*depth);
        Pair v=(a*u-phi*((hs.d-slow*Two::Identity())*u))*scale.value;
        int e=power+scale.exponent;
        cowling::rescale(v,e);
        return {depth,-1,lift(hs.z)*v,e};
    }
};

// m is in physical coordinates. strain replaces t with t+Fkr before
// integrating, so its 11 and 12 entries contain C^2 w'^2 and C w'r.
inline Gradient variation(const Material& p,const Mat& m,const Mat& strain,
                          int power,double w,double k,double gs,Scaled square) {
    Gradient g{};
    g[A].add({k*k*m(2,2),power});
    g[C].add(Scaled(strain(1,1),power)/p.c33/p.c33);
    g[F].add(Scaled(-2*k*strain(1,2),power)/p.c33);
    g[L].add(Scaled(m(3,3),power)/p.c44/p.c44);
    g[Rho].add({-w*w*(m(0,0)+m(2,2)),power});
    g[Rho].add({2*gs*k*m(0,2),power});
    g[density_at_speed]=g[Rho];
    for (double term : {m(1,1)/p.c33,m(3,3)/p.c44,k*k*vti_cowling::horizontal(p)*m(2,2)})
        g[density_at_speed].add(Scaled(term,power)/p.rho);
    g[compression].add(square/p.c33/p.c33);
    return g;
}

struct Visitor;
struct Accumulator {
    using Traversal=Visitor;
    double w,k,gs;
    std::vector<Gradient> layers;
    std::vector<std::optional<Gradient>> points;
    Scaled flux_scale;
    int last=-2;

    void add(int i,const Gradient& gradient,const cowling::Integrals& e) {
        if (last!=i) {
            layers.emplace_back();
            last=i;
        }
        for (size_t j=0;j<gradient.size();++j) layers.back()[j]=layers.back()[j]+gradient[j];
        flux_scale=flux_scale+Scaled(std::abs(e.i3),e.exponent);
    }
};

struct Visitor {
    const Stack& model;
    const std::vector<Location>& points;
    Accumulator& out;
    Tail decay;
    int extended,step=0;
    size_t next=0;
    double top=0,start=0;

    Visitor(const Stack& m,const std::vector<Location>& requests,double,
            const VtiCowlingSolid::Trace& trace,Accumulator& sums)
        : model(m),points(requests),out(sums),decay{trace.tail},extended(int(m.layers.size())) {
        while (extended>m.first) {
            const auto& p=m.layers[extended-1];
            if (p.rho!=m.hs.rho || p.c33!=m.hs.c33 || p.c44!=m.hs.c44 ||
                p.c13!=m.hs.c13 || p.c11!=m.hs.c11 || p.c66!=m.hs.c66) break;
            --extended;
        }
    }

    void point(const Material& p,Vec y,int power,double d,bool analytic) {
        if (d==0) y[3]=0; // exact shear-free boundary
        Vec strain=y;
        strain[1]=std::fma(p.c13*out.k,y[2],y[1]);
        const double b=std::fma((p.c13-p.c33)*out.k,y[2],y[1]);
        const auto square=analytic && decay.iso ? decay.iso->square(d-start) :
                          Scaled(b,power)*Scaled(b,power);
        out.points.push_back(variation(p,y*y.transpose(),strain*strain.transpose(),
                                      2*power,out.w,out.k,out.gs,square));
    }

    void tail_point(const Material& p,double d) {
        try {
            if (decay.separated(d-start)) {
                out.points.push_back(decay.modal(p,out.w,out.k,out.gs,d-start,0));
            } else {
                const auto v=decay.state(d-start);
                point(p,v.y,v.exponent,d,true);
            }
        } catch (const std::runtime_error&) {
            out.points.emplace_back(std::nullopt);
        }
    }

    void slab(const Slab& s,Vec y,int power,const cowling::Integrals& e,bool last) {
        const int i=s.index;
        const auto& p=model.layers[i];
        const double offset=step*s.height;
        ++step;
        const double base=top+(last ? model.h[i] : step*s.height);
        const bool analytic=i>=extended;
        if (analytic) {
            if (i==extended && step==1) {
                const Vec v=exponential(s.a)*y;
                start=top;
                decay.initialize(p,out.w,out.k,out.gs,{v[0],v[2]},power);
            }
            const auto v=decay.state(base-start);
            y=v.y;
            power=v.exponent;
            y[1]/=s.scale;
            y[3]/=s.scale;
        }
        while (next<points.size() && points[next].layer==i && points[next].depth<=base) {
            const double d=points[next++].depth;
            if (analytic) {
                tail_point(p,d);
            } else {
                const Mat a=((base-d)/s.height)*s.a;
                Vec v=exponential(a)*y;
                v[1]*=s.scale;
                v[3]*=s.scale;
                point(p,v,power,d,false);
            }
        }
        if (analytic && decay.separated(top-start+offset)) {
            out.add(i,decay.modal(p,out.w,out.k,out.gs,top-start+offset,s.height),e);
        } else {
            const auto strain=strain_integrals(s,y,p,out.k);
            const auto square=analytic && decay.iso ? decay.iso->square(top-start+offset,s.height) :
                Scaled(strain(0,0),2*power);
            out.add(i,variation(p,unscale(moments(s,y),s.scale),strain,2*power,
                                out.w,out.k,out.gs,square),e);
        }
        if (last) { top=base; step=0; }
    }

    void tail(const Halfspace& hs,Pair u,int power,const cowling::Integrals& e) {
        const auto& p=model.hs;
        if (extended<int(model.layers.size())) {
            const auto v=decay.state(top-start);
            u << v.y[0],v.y[2];
            power=v.exponent;
        } else {
            start=top;
            decay.initialize(p,out.w,out.k,out.gs,u,power);
        }
        while (next<points.size()) {
            const auto& loc=points[next++];
            if (loc.layer!=-1) throw std::logic_error("Missing VTI solid sample");
            tail_point(p,loc.depth);
        }
        if (decay.separated(top-start)) {
            out.add(-1,decay.modal(p,out.w,out.k,out.gs,top-start,
                                   std::numeric_limits<double>::infinity()),e);
            return;
        }
        // Apply each projected row before squaring the two Lyapunov factors.
        const Pair adj=(hs.sum*Two::Identity()-hs.d)*u;
        auto projected=[&](double shift)->Mat {
            Basis v=lift(hs.z);
            v(1,1)+=shift;
            const Vec a=v*u,b=v*adj;
            return (a*a.transpose()+b*b.transpose()/hs.product)/(2*hs.sum);
        };
        const auto square=decay.iso ? decay.iso->square(top-start,std::numeric_limits<double>::infinity()) :
            Scaled(projected((p.c13-p.c33)*out.k)(1,1),2*power);
        out.add(-1,variation(p,cowling::tail_moment(p,hs,out.k,u),projected(p.c13*out.k),
                             2*power,out.w,out.k,out.gs,square),e);
    }
};

} // namespace integration
} // namespace disper26::compliance::solid_cowling::vti
