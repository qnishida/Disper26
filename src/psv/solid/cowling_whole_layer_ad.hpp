#pragma once

#include "cowling_whole_layer.hpp"

namespace disper26::psv::whole_layer::ad {

// Logarithmic derivatives in omega and k, at fixed material and gravity.
// Only ratios are used. Every common positive normalization can be held
// fixed during differentiation.
using Scalar=Eigen::AutoDiffScalar<Eigen::Vector2d>;
using State=Eigen::Matrix<Scalar,5,1>;

inline void check_finite(const Scalar& a) {
    if (!(std::isfinite(a.value()) && a.derivatives().allFinite()))
        throw Unresolved(Unresolved::Reason::cancellation);
}

enum class Boundary { PressureRatio, Traction };

inline State initial(const Material& p,const Scalar& w,const Scalar& k,double g,
                     Boundary boundary=Boundary::PressureRatio) {
    const double c=p.c33,l=p.c44,f=p.c13,cl=c*l;
    const Scalar d=p.rho*w*w,j=(f+l)*k,gamma=p.rho*g*k;
    const Scalar x=l*k*k-d,z=p.c11*k*k-d;
    // Apply the same separation margin as the fast halfspace calculation.
    // Its compensated value fallback cannot supply the two derivatives.
    const Scalar m=x*z-gamma*gamma;
    const double k2=k.value()*k.value();
    const double bound=(l*k2+d.value())*(p.c11*k2+d.value())+gamma.value()*gamma.value();
    if (!(x.value()>0 && z.value()>0 && m.value()>bound/64 && std::isnormal(cl)))
        throw Unresolved(Unresolved::Reason::cancellation);
    const Scalar product=sqrt(m/cl);
    const Scalar terms=l*x+c*z+2*cl*product, diff=terms-j*j;
    if (!(diff.value()>(terms.value()+j.value()*j.value())/64))
        throw Unresolved(Unresolved::Reason::cancellation);
    const Scalar sum=sqrt(diff/cl);
    const Scalar h=c*product+x,i=l*product+z;
    const Scalar a=l*sum*h,b=c*sum*i,offset=j*gamma;
    const Scalar u=c*sum*gamma,v=k*c*i,r=k*f*h,cross=u+v-r;
    if (!(a.value()+offset.value()>(a.value()+std::abs(offset.value()))/64 &&
          b.value()-offset.value()>(b.value()+std::abs(offset.value()))/64 &&
          std::abs(cross.value())>(u.value()+v.value()+std::abs(r.value()))/64))
        throw Unresolved(Unresolved::Reason::cancellation);
    const Scalar z11=c*(a+offset)/terms,z22=l*(b-offset)/terms,z12=l*cross/terms;
    const Scalar det=z11*z22-z12*z12;
    // A homogeneous traction equation admits a pressure node. Its
    // derivative is checked on the full boundary row, without division
    // by this minor. Keep the relative screen for the pressure ratio.
    if (boundary==Boundary::PressureRatio &&
        !(std::abs(det.value())>(z11.value()*z22.value()+z12.value()*z12.value())/64))
        throw Unresolved(Unresolved::Reason::cancellation);
    const State y(z12,Scalar(1),z22,z11,det);
    for (int i=0;i<5;++i) check_finite(y[i]);
    return y;
}

struct Weights {
    double identity;
    Scalar a1,a2,b1,b2;
};

// Reduce each scalar function to a+b*delta with delta^2=v and z=u+delta.
// The series and duplication identities are entire even at a double node.
// Only scalar coefficients change argument. Each layer acts once on y.
inline Weights coefficients(Scalar u,Scalar v) {
    check_finite(u);
    check_finite(v);
    int shifts=0;
    double size=std::abs(u.value())+std::sqrt(std::abs(v.value()));
    if (!std::isfinite(size) || roundoff*std::sqrt(size)>target)
        throw Unresolved(Unresolved::Reason::exponent);
    for (;size>1;size*=.25) {
        u*=.25;
        v*=.0625;
        ++shifts;
    }
    Weights r{1,1,.5,0,0};
    Scalar a=1,b=0;
    double inv=1;
    for (int n=1;n<=10;++n) {
        const Scalar next=u*a+v*b;
        b=a+u*b;
        a=next;
        inv/=double(2*n*(2*n+1));
        const double even=inv/(2*n+2);
        r.a1+=a*inv; r.b1+=b*inv;
        r.a2+=a*even; r.b2+=b*even;
    }
    // f1(4z)=f1(z) cosh(sqrt(z)), f2(4z)=f1(z)^2/2.
    // Divide the odd coefficients by four as delta also quadruples.
    for (int j=0;j<shifts;++j) {
        const Scalar ca=r.identity+u*r.a2+v*r.b2, cb=r.a2+u*r.b2;
        const Scalar a1=r.a1*ca+v*r.b1*cb, b1=(r.a1*cb+r.b1*ca)*.25;
        const Scalar a2=(r.a1*r.a1+v*r.b1*r.b1)*.5, b2=r.a1*r.b1*.25;
        const double id=r.identity*r.identity;
        check_finite(a1); check_finite(a2); check_finite(b1); check_finite(b2);
        const double gap=4*std::sqrt(std::abs(v.value()));
        const double scale=std::max({id,std::abs(a1.value()),std::abs(a2.value()),
                                     gap*std::abs(b1.value()),gap*std::abs(b2.value())});
        if (!(scale>0 && std::isfinite(scale)))
            throw Unresolved(Unresolved::Reason::cancellation);
        r={id/scale,a1/scale,a2/scale,b1/scale,b2/scale};
        u*=4;
        v*=16;
    }
    return r;
}

inline State apply(const Material& p,const Scalar& w,const Scalar& k,double g,
                   double h,const State& y) {
    const double c=p.c33,l=p.c44,f=p.c13;
    const Scalar d=p.rho*w*w,gamma=p.rho*g*k;
    const Scalar x=d-l*k*k,z=d-p.c11*k*k;
    const double hh=h*h/(c*l);
    // In a soft bed AC and F^2 can be much larger than their difference.
    // Form the material coefficient once before differentiating in k.
    using vti_cowling::Expansion;
    const Expansion acff=Expansion(c)*p.c11-Expansion(f)*f;
    const double b=(acff-2*Expansion(f)*l).value();
    const Scalar u=hh*(b*k*k-(l+c)*d), v=4*hh*h*h*(x*z-gamma*gamma);
    const auto r=coefficients(u,v);
    const Scalar coupling=f*k/c,a=(acff.value()/c)*k*k-d;
    auto multiply=[&](const State& y) -> State {
        const auto &i=y[I12],&q=y[I13],&m=y[I14],&n=y[I23],&s=y[I24];
        return State(h*(gamma*q+k*m-coupling*n),h*(m/l+n/c),
                     h*(-2*coupling*i+a*q+s/c),h*(2*k*i-d*q+s/l),
                     h*(-2*gamma*i-d*m+a*n));
    };
    const State first=multiply(y), second=multiply(first);
    const State third=multiply(second-u*y), fourth=multiply(third);
    State out=r.identity*y+r.a1*first+r.a2*second+r.b1*third+r.b2*fourth;
    double scale=0;
    for (int i=0;i<5;++i) {
        check_finite(out[i]);
        scale=std::max(scale,std::abs(out[i].value()));
    }
    if (!(scale>0 && std::isfinite(scale)))
        throw Unresolved(Unresolved::Reason::cancellation);
    return out/scale;
}

inline State bed(const Stack& m,const Scalar& frequency,const Scalar& wave,double g,Boundary boundary) {
    State y=initial(m.hs,frequency,wave,g,boundary);
    for (int i=int(m.layers.size())-1;i>=m.first;--i)
        y=apply(m.layers[i],frequency,wave,g,m.h[i],y);
    return y;
}

inline Scalar response(const Stack& m,double omega,double k,double g) {
    const Scalar frequency(omega,Eigen::Vector2d(omega,0)),wave(k,Eigen::Vector2d(0,k));
    const State y=bed(m,frequency,wave,g,Boundary::PressureRatio);
    if (y[I24].value()==0) throw Unresolved(Unresolved::Reason::cancellation);
    const Scalar ratio=-y[I14]/y[I24];
    check_finite(ratio);
    return ratio;
}

} // namespace disper26::psv::whole_layer::ad
