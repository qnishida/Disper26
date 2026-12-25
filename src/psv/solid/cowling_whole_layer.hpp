#pragma once

#include "vti_cowling.hpp"

// Experimental phase-only action. No mode counting, field reconstruction
// or implicit fallback to a subdivided layer.
namespace disper26::psv::whole_layer {

using Minors = VtiCowlingSolid::Minors;
constexpr double target=1.e-9;
constexpr double roundoff=32*eps;

// Only these failures are candidates for a higher-precision stack retry.
// Keep loss of trapping and invalid inputs distinct.
struct Unresolved : std::runtime_error {
    enum class Reason { exponent, cancellation };
    const Reason reason;
    explicit Unresolved(Reason why)
        : std::runtime_error(why==Reason::exponent ? "Unresolved whole-layer exponent"
                                                   : "Unresolved whole-layer cancellation"),
          reason(why) {}
};

// Skip expansion arithmetic only on a well separated stable material.
// The margin allows for subtraction, multiplication and rounding of F^2.
inline void check(const Material& p,double w,double k,double g) {
    if (!(w>=0 && k>0 && g>=0 && std::isfinite(w) && std::isfinite(k) && std::isfinite(g)))
        throw std::invalid_argument("Invalid whole-layer wave");
    const double ac=(p.c11-p.c66)*p.c33;
    if (!(p.rho>0 && std::isfinite(p.rho) && p.c33>0 && p.c44>0 &&
          std::isfinite(p.c44) && !isLiquidLayer(p) && p.c66>0 &&
          p.gravity==0 && std::isfinite(p.gravity_internal_scale) &&
          std::isfinite(p.gravity_surface_scale) && std::isnormal(ac) &&
          ac>(1+16*eps)*p.c13*p.c13))
        vti_cowling::validate(p);
}

inline Minors initial(const Material& p,double w,double k,double g) {
    check(p,w,k,g);
    auto compensated=[&]() { return VtiCowlingSolid(g).initial(p,w,k); };
    const double c=p.c33,l=p.c44,f=p.c13,cl=c*l;
    const double d=p.rho*w*w,j=(f+l)*k,gamma=p.rho*g*k;
    const double x=l*k*k-d,z=p.c11*k*k-d,m=x*z-gamma*gamma;
    const double bound=(l*k*k+d)*(p.c11*k*k+d)+gamma*gamma;
    // Keep at least 1/64 of each uncancelled scale. This conservative
    // screen leaves room for successive cancellations before the 1e-9
    // target. Only the expansion path may declare a loss of trapping.
    if (!(x>0 && z>0 && std::isnormal(x) && std::isnormal(z) &&
          std::isnormal(m) && m>bound/64 && std::isnormal(cl)))
        return compensated();
    const double product=std::sqrt(m/cl);
    const double terms=l*x+c*z+2*cl*product, diff=terms-j*j;
    if (!(diff>(terms+j*j)/64 && std::isnormal(diff) && std::isnormal(product)))
        return compensated();
    const double sum=std::sqrt(diff/cl),h=c*product+x,i=l*product+z;
    const double a=l*sum*h,b=c*sum*i,offset=j*gamma;
    const double u=c*sum*gamma,v=k*c*i,r=k*f*h;
    const double cross=u+v-r;
    if (!(a+offset>(a+std::abs(offset))/64 && b-offset>(b+std::abs(offset))/64 &&
          std::abs(cross)>(u+v+std::abs(r))/64))
        return compensated();
    const double z11=c*(a+offset)/terms,z22=l*(b-offset)/terms,z12=l*cross/terms;
    const double det=z11*z22-z12*z12;
    if (!(std::isnormal(z11) && std::isnormal(z22) && std::isnormal(z12) &&
          std::isnormal(det) && std::abs(det)>(z11*z22+z12*z12)/64))
        return compensated();
    return Minors(z12,1,z22,z11,det);
}

// exp(M) = I + M f1(M^2) + M^2 f2(M^2), M = H S N S^-1.
// Each fj is linear in x-u, modulo (x-u)^2-v. All five coefficients
// include the same positive scale exp(-sigma).
struct Weights {
    double sigma, identity, a1, a2, b1, b2;
};

struct Values {
    double first, second, ch;
};

inline Values phi(double x,double sigma) {
    // Half-angle identity for (cosh(sqrt(x))-1)/x, also near a zero node.
    if (x<=0) {
        const double z=std::sqrt(-x), scale=std::exp(-sigma);
        if (z==0) return {scale,.5*scale,scale};
        const double s=std::sin(.5*z)/z;
        return {scale*std::sin(z)/z,2*scale*s*s,scale*std::cos(z)};
    }
    const double z=std::sqrt(x), e=std::exp(z-sigma);
    const double s=-std::expm1(-z)/z;
    return {-.5*e*std::expm1(-2*z)/z,.5*e*s*s,.5*(e+std::exp(-z-sigma))};
}

inline Weights coefficients(double u,double v,double product) {
    const double gap=std::sqrt(std::abs(v));
    if (!std::isfinite(std::abs(u)+gap) || !std::isfinite(product))
        throw std::runtime_error("Unrepresentable Cowling nodes");
    if (std::abs(u)+gap<=1) {
        // Reduce x^n directly. After n=10 the larger tail is bounded
        // by 2*11/23! < 1e-21. No exponential scaling is needed here.
        double a=1,b=0,inv=1;
        Weights r{0,1,1,.5,0,0};
        for (int n=1;n<=10;++n) {
            const double next=u*a+v*b;
            b=a+u*b;
            a=next;
            inv/=double(2*n*(2*n+1));
            const double even=inv/(2*n+2);
            r.a1+=a*inv; r.b1+=b*inv;
            r.a2+=a*even; r.b2+=b*even;
        }
        return r;
    }
    // A phase or log amplitude that rounds by more than the absolute
    // target cannot be recovered by scaling the exponential.
    if (roundoff*std::sqrt(std::abs(u)+gap)>target)
        throw Unresolved(Unresolved::Reason::exponent);
    const double large=u+std::copysign(gap,u);
    const double small=v>=0 ? product/large : 0;
    const double sigma=v>=0 ? std::sqrt(std::max({0.,large,small})) :
        (u>=0 ? std::sqrt(.5*(std::hypot(u,gap)+u)) :
                gap/std::sqrt(2*(std::hypot(u,gap)-u)));
    const double identity=std::exp(-sigma);
    // Taylor through v^4. The change in sqrt(x) is below 0.07, so its
    // tenth power divided by 10! is below roundoff. The wider switch
    // avoids subtracting almost equal large phases in the slope.
    if (gap<=.125*std::sqrt(std::abs(u))) {
        const auto f=phi(u,sigma);
        double a=f.first,b=f.second,c=f.ch;
        Weights r{sigma,identity,a,b,0,0};
        double factor=1;
        for (int n=1;n<=9;++n) {
            const double next=(c-(2*n-1)*a)/(2*u);
            b=(a/2-n*b)/u;
            c=a/2;
            a=next;
            factor/=n;
            if (n%2) {
                r.b1+=factor*a;
                r.b2+=factor*b;
                factor*=v;
            } else {
                r.a1+=factor*a;
                r.a2+=factor*b;
            }
        }
        return r;
    }
    if (v<0) {
        // Conjugate nodes. Work with exp(+-z-sigma) to avoid overflow.
        using Complex=std::complex<double>;
        const Complex z=std::sqrt(Complex(u,gap));
        const auto plus=std::exp(z-sigma), minus=std::exp(-z-sigma);
        const auto a=(plus-minus)*.5/z;
        const auto b=((plus+minus)*.5-identity)/Complex(u,gap);
        return {sigma,identity,a.real(),b.real(),a.imag()/gap,b.imag()/gap};
    }
    const auto a=phi(large,sigma), b=phi(small,sigma);
    const double delta=2*std::copysign(gap,u);
    return {sigma,identity,.5*(a.first+b.first),.5*(a.second+b.second),
            (a.first-b.first)/delta,(a.second-b.second)/delta};
}

struct Result {
    Minors direction;
    double log_norm;
    double cancellation;
};

inline double safe_norm(const Minors& y) {
    const double squared=y.squaredNorm();
    return std::isnormal(squared) ? std::sqrt(squared) : y.stableNorm();
}

// For A=C write b=b0+r, b0=(C+L)d-2CLk^2 and
// r=(F+2L-C)(F+C)k^2. This avoids subtracting nearly equal fourth
// powers at low speed. Keep the actual stored F, even for ISO inputs.
inline bool equal_diagonal_disc(double c,double l,double f,double d,double gamma,
                                double k,double close,double& disc) {
    if (l>c) return false;
    // Sterbenz: either C-2L or F-C is exact in the selected interval.
    if (l<c/4 && !(f>=c/2 && f<=2*c)) return false;
    const double residual=l>=c/4 ? f-(c-2*l) : (f-c)+2*l;
    // A later large k can hide underflow in an earlier product.
    const double factor=residual*(f+c), linear=factor*k, r=linear*k;
    if (residual!=0 && !(std::isnormal(factor) && std::isnormal(linear) &&
                        std::isnormal(r))) return false;
    const double rate=(c-l)*d, gravity=4*c*l*gamma*gamma;
    const double first=rate*rate+gravity;
    const double a=(c+l)*d,b=2*c*l*k*k;
    const double value=first+r*(2*(a-b)+r);
    const double scale=first+std::abs(r)*(2*(a+b)+std::abs(r));
    if (!(std::isnormal(value) && std::abs(value)>close*scale)) return false;
    disc=value;
    return true;
}

inline Result apply(const Material& p,double w,double k,double g,double h,const Minors& input) {
    check(p,w,k,g);
    if (!std::isfinite(h)) throw std::invalid_argument("Invalid layer thickness");
    if (!input.allFinite() || input.isZero(0))
        throw std::invalid_argument("Invalid initial minors");
    if (h==0) {
        const double norm=input.stableNorm();
        if (!(norm>0 && std::isfinite(norm))) throw std::runtime_error("Invalid initial minors");
        return {input/norm,std::log(norm),1};
    }
    const double c=p.c33,l=p.c44,f=p.c13,cl=c*l,stress=k*std::sqrt(cl);
    // Normalize extreme wave numbers by an exact power of two before
    // forming fourth powers. Keep physical traction units at both ends.
    if (k<0x1p-180 || k>0x1p180) {
        int power;
        k=std::frexp(k,&power);
        w=std::scalbn(w,-power);
        g=std::scalbn(g,-power);
        h=std::scalbn(h,power);
    }
    const double t=k*std::sqrt(cl);
    const double d=p.rho*w*w,gamma=p.rho*g*k,j=(f+l)*k;
    const double x=d-l*k*k,z=d-p.c11*k*k;
    double b=l*x+c*z+j*j,det=x*z-gamma*gamma,disc=b*b-4*cl*det;
    // The exponent amplifies errors in the squared rates with thickness.
    // Use the uncancelled rate scale to budget relative error in b, det
    // and disc, including the subtractions inside X and Z.
    const double bound=(d+l*k*k)*(d+p.c11*k*k)+gamma*gamma;
    const double sum=l*(d+l*k*k)+c*(d+p.c11*k*k)+j*j;
    const double close=(roundoff/target)*std::max(1.,std::abs(h)*std::sqrt(sum/cl));
    // Require positive evidence of separation. In particular inf-inf
    // can produce NaN even when the factored discriminant is finite.
    if (!(std::isfinite(det) && std::abs(det)>close*bound) ||
        !(std::isfinite(b) && std::abs(b)>close*sum) ||
        (!(std::isfinite(disc) && std::abs(disc)>close*(sum*sum+4*cl*bound)) &&
         !(p.c11==c && equal_diagonal_disc(c,l,f,d,gamma,k,close,disc)))) {
        const vti_cowling::Polynomial poly(p,w,k,g);
        b=poly.b.value();
        det=poly.m.value();
        disc=poly.disc.value();
    }
    const double hh=h*h/cl,u=-hh*b;
    if (!(std::isnormal(stress) && std::isnormal(t) && std::isnormal(cl) &&
          std::isfinite(hh) && (std::isnormal(hh) || std::abs(h)*std::sqrt(sum/cl)<eps)))
        throw std::runtime_error("Unrepresentable whole-layer scale");
    const double v=4*hh*h*h*det;
    const auto r=coefficients(u,v,hh*hh*disc);
    const double coupling=f*k/c;
    const double horizontal=p.c11-f*f/c;
    const double a=(horizontal>p.c11/64 ? horizontal : vti_cowling::horizontal(p))*k*k-d;
    auto multiply=[&](const Minors& y) -> Minors {
        const double i=y[I12], q=y[I13]/t, m=y[I14], n=y[I23], s=y[I24]*t;
        return h*Minors(gamma*q+k*m-coupling*n,t*(m/l+n/c),
                        -2*coupling*i+a*q+s/c,2*k*i-d*q+s/l,
                        (-2*gamma*i-d*m+a*n)/t);
    };
    Minors y=input;
    y[I13]*=stress;
    y[I24]/=stress;
    const Minors first=multiply(y), second=multiply(first);
    const Minors third=multiply(second-u*y), fourth=multiply(third);
    Minors out=r.identity*y+r.a1*first+r.a2*second+r.b1*third+r.b2*fourth;
    // Propagate absolute products through every subtraction, including
    // the centered recurrence. A null input can otherwise appear reliable
    // because all five computed terms are already contaminated.
    auto bound_product=[&](const Minors& x) -> Minors {
        const double i=x[I12],q=x[I13]/t,m=x[I14],n=x[I23],s=x[I24]*t;
        return std::abs(h)*Minors(gamma*q+k*m+std::abs(coupling)*n,t*(m/l+n/c),
            2*std::abs(coupling)*i+std::abs(a)*q+s/c,2*k*i+d*q+s/l,
            (2*gamma*i+d*m+std::abs(a)*n)/t);
    };
    const Minors x0=y.cwiseAbs(),x1=bound_product(x0),x2=bound_product(x1);
    const Minors x3=bound_product(x2+std::abs(u)*x0),x4=bound_product(x3);
    Minors envelope=r.identity*x0+std::abs(r.a1)*x1+std::abs(r.a2)*x2+
        std::abs(r.b1)*x3+std::abs(r.b2)*x4;
    const double size=safe_norm(out);
    const double total=r.identity*safe_norm(y)+std::abs(r.a1)*safe_norm(first)+
        std::abs(r.a2)*safe_norm(second)+std::abs(r.b1)*safe_norm(third)+std::abs(r.b2)*safe_norm(fourth);
    const double balanced=safe_norm(envelope)/size;
    out[I13]/=stress;
    out[I24]*=stress;
    envelope[I13]/=stress;
    envelope[I24]*=stress;
    const double norm=safe_norm(out);
    if (!(std::isfinite(norm) && std::isfinite(size) && std::isfinite(total) &&
          envelope.allFinite()))
        throw std::runtime_error("Unrepresentable whole-layer action");
    const double physical=safe_norm(envelope)/norm;
    const double exponent=std::sqrt(std::abs(u)+std::sqrt(std::abs(v)));
    // The final sum also amplifies exponent error. These screens are
    // normwise and do not certify individual small bed entries.
    const double loss=std::max({balanced,physical,exponent*total/size});
    if (!(norm>0 && physical>0 && balanced>0 &&
          roundoff*loss<=target))
        throw Unresolved(Unresolved::Reason::cancellation);
    return {out/norm,r.sigma+std::log(norm),loss};
}

inline Result propagate(const Stack& model,double w,double k,double g) {
    const Minors start=initial(model.hs,w,k,g);
    const double norm=start.stableNorm();
    if (!(norm>0 && std::isfinite(norm)))
        throw std::runtime_error("Invalid whole-layer initial norm");
    Result state{start/norm,std::log(norm),1};
    double correction=0, accumulated=0;
    for (int i=int(model.layers.size())-1;i>=model.first;--i) {
        if (!(model.h[i]>0)) throw std::invalid_argument("Invalid solid thickness");
        const auto next=apply(model.layers[i],w,k,g,model.h[i],state.direction);
        state.direction=next.direction;
        const double add=next.log_norm-correction, sum=state.log_norm+add;
        correction=(sum-state.log_norm)-add;
        state.log_norm=sum;
        // Budget the local estimates across the stack. This additive
        // screen does not bound amplification of incoming direction errors.
        accumulated+=next.cancellation;
        if (roundoff*accumulated>target)
            throw Unresolved(Unresolved::Reason::cancellation);
        state.cancellation=std::max(state.cancellation,next.cancellation);
    }
    return state;
}

} // namespace disper26::psv::whole_layer
