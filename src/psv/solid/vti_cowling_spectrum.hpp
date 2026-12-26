#pragma once

#include "cowling_minors.hpp"

namespace disper26::psv::vti_cowling {

// Nonoverlapping binary64 terms in increasing magnitude. Keep a separate
// exponent per term: a tiny product can determine an exact cutoff sign
// after cancellation, even when it underflows in physical units.
class Expansion {
    struct Term {
        double f;
        int e;
        Term(double x,int power=0) {
            int shift=0;
            f=std::frexp(x,&shift);
            e=power+shift;
        }
        double value() const { return std::scalbn(f,e); }
    };
    std::vector<Term> terms;

    void add(Term x) {
        if (x.f==0) return;
        size_t n=0;
        for (Term y : terms) {
            if (x.f==0) { x=y; continue; }
            if (x.e<y.e || (x.e==y.e && std::abs(x.f)<std::abs(y.f)))
                std::swap(x,y);
            if (x.e-y.e>std::numeric_limits<double>::digits) {
                terms[n++]=y;
                continue;
            }
            // FastTwoSum at the larger exponent, without underflow.
            const double small=std::scalbn(y.f,y.e-x.e);
            const double sum=x.f+small, error=small-(sum-x.f);
            if (error!=0) terms[n++]=Term(error,x.e);
            x=Term(sum,x.e);
        }
        terms.erase(terms.begin()+n,terms.end());
        if (x.f!=0) terms.push_back(x);
    }

public:
    Expansion(double x=0) {
        if (!std::isfinite(x)) throw std::runtime_error("Nonfinite VTI polynomial input");
        if (x!=0) terms.emplace_back(x);
    }

    int sign() const { return terms.empty() ? 0 : (terms.back().f>0 ? 1 : -1); }

    double value() const {
        double v=0;
        for (Term x : terms) v+=x.value();
        if (!std::isfinite(v)) throw std::runtime_error("VTI polynomial overflow");
        return v;
    }

    friend Expansion operator+(Expansion a,const Expansion& b) {
        for (Term x : b.terms) a.add(x);
        return a;
    }
    friend Expansion operator-(Expansion a,const Expansion& b) {
        for (Term x : b.terms) { x.f=-x.f; a.add(x); }
        return a;
    }
    friend Expansion operator*(const Expansion& a,const Expansion& b) {
        Expansion result;
        for (Term x : a.terms) for (Term y : b.terms) {
            const double hi=x.f*y.f;
            result.add(Term(std::fma(x.f,y.f,-hi),x.e+y.e));
            result.add(Term(hi,x.e+y.e));
        }
        return result;
    }
};

inline double horizontal(const Material& p) {
    const Expansion ac=Expansion(p.c11)*p.c33, ff=Expansion(p.c13)*p.c13;
    return (ac-ff).value()/p.c33;
}

inline void validate(const Material& p) {
    for (double v : {p.rho,p.c11,p.c33,p.c13,p.c44,p.c66,p.gravity,
                     p.gravity_internal_scale,p.gravity_surface_scale})
        if (!std::isfinite(v)) throw std::invalid_argument("Nonfinite VTI solid");
    if (!(p.rho>0 && p.c33>0 && p.c44>0 && !isLiquidLayer(p) &&
          p.c11>p.c66 && p.c66>0 && p.gravity==0 &&
          ((Expansion(p.c11)-p.c66)*p.c33-Expansion(p.c13)*p.c13).sign()>0))
        throw std::invalid_argument("Expected a stable VTI solid with explicit gravity");
}

inline void check_gravity(double g) {
    if (!(g>=0 && std::isfinite(g))) throw std::invalid_argument("Invalid VTI gravity");
}

inline void check_wave(const Material& p,double w,double k) {
    validate(p);
    if (!(w>=0 && k>0 && std::isfinite(w) && std::isfinite(k)))
        throw std::invalid_argument("Invalid VTI frequency or wavenumber");
}

enum class Spectrum { Real, Repeated, Conjugate, Mixed, Imaginary, Zero };

// CL q^4 + b q^2 + m. Use x=-X and z=-Z to keep the trapped side positive.
struct Polynomial {
    Expansion x,z,j,gamma,cl,b,m,disc;

    Polynomial(const Material& p,const Expansion& w,const Expansion& k,const Expansion& g)
        : x(p.c44*k*k-p.rho*w*w),z(p.c11*k*k-p.rho*w*w),
          j((Expansion(p.c13)+p.c44)*k),gamma(p.rho*g*k),cl(Expansion(p.c33)*p.c44),
          b(j*j-p.c44*x-p.c33*z),m(x*z-gamma*gamma),disc(b*b-4*cl*m) {}

    Spectrum spectrum() const {
        if (m.sign()==0) return Spectrum::Zero;
        if (m.sign()<0) return Spectrum::Mixed;
        if (disc.sign()<0) return Spectrum::Conjugate;
        if (b.sign()>0) return Spectrum::Imaginary;
        return disc.sign()==0 ? Spectrum::Repeated : Spectrum::Real;
    }

    bool trapped() const {
        return x.sign()>0 && z.sign()>0 && m.sign()>0 &&
               (b.sign()<=0 || disc.sign()<0);
    }

    double sum(double product) const {
        // Rationalize 2P - b/(CL) at the oblique cutoff.
        const double t=2*product*cl.value();
        return std::sqrt((b.value()>0 ? -disc.value()/(t+b.value()) :
                          t-b.value())/cl.value());
    }
};

struct Halfspace {
    Two z;
    double sum, product;
    Two d;
    const Two& decay(const Material&,double) const { return d; }
};

inline Halfspace halfspace(const Material& p,double w,double k,
                                        double g,bool rates) {
    check_gravity(g);
    int power;
    k=std::frexp(k,&power);
    auto scale=[&](double value) {
        const double scaled=std::scalbn(value,-power);
        if (value!=0 && !std::isnormal(scaled))
            throw std::runtime_error("Unresolved VTI frequency or gravity scale");
        return scaled;
    };
    w=scale(w);
    g=scale(g);
    const Polynomial a(p,w,k,g);
    if (!a.trapped()) throw std::domain_error("Untrapped VTI Cowling halfspace");
    const double c=p.c33, l=p.c44, f=p.c13;
    const double cl=a.cl.value(), product=std::sqrt(a.m.value()/cl), sum=a.sum(product);
    const double j=a.j.value(), gamma=a.gamma.value();
    const double det=cl*sum*sum+j*j;
    const double h=c*product+a.x.value(), i=l*product+a.z.value();
    // Eliminate D21. For small shear stiffness C*i-F*h can lose most
    // digits. Rationalize U+V*P using the exact product squared m/(CL).
    const Expansion u=c*a.z-f*a.x, v=c*(Expansion(l)-f);
    const double vp=v.value()*product;
    double difference=u.value()+vp;
    if (std::abs(difference)<.5*(std::abs(u.value())+std::abs(vp)))
        difference=(a.cl*u*u-v*v*a.m).value()/(cl*(u.value()-vp));
    const double coupling=l*(c*sum*gamma+k*difference)/det;
    Two z;
    z << c*(l*sum*h+j*gamma)/det,coupling,
         coupling,l*(c*sum*i-j*gamma)/det;
    for (int n=0;n<4;++n) z(n)=std::scalbn(z(n),power);
    if (!z.allFinite() || !(sum>0 && product>0))
        throw std::runtime_error("Unresolved VTI impedance");
    if (!rates) return {z,0,0,Two::Zero()};
    // Near simultaneous small S and J the off-diagonals of D cannot
    // be recovered by subtracting O(k) terms in the rounded impedance.
    Two d;
    d << z(0,0)/c,std::scalbn((l*sum*gamma+j*i)/det,power),
         std::scalbn((c*sum*gamma-j*h)/det,power),z(1,1)/l;
    if (!d.allFinite()) throw std::runtime_error("Unresolved VTI decay matrix");
    const double s=std::scalbn(sum,power), t=std::scalbn(product,2*power);
    if (!(s>0 && t>0 && std::isfinite(s) && std::isfinite(t)))
        throw std::runtime_error("Unrepresentable VTI decay rates");
    return {z,s,t,d};
}

inline cowling::Minors initial(const Material& p,double w,double k,double g) {
    check_gravity(g);
    check_wave(p,w,k);
    return cowling::initial_minors(halfspace(p,w,k,g,false).z,"Unrepresentable VTI minors");
}

} // namespace disper26::psv::vti_cowling
