#pragma once

#include "impedance.hpp"

namespace disper26::psv::isotropic_cowling {

struct Halfspace {
    Two z;
    double sum, product; // physical q1+q2 and q1*q2 on the trapped sheet
    Two decay(const Material& p,double k) const { return tail_generator(p,z,k); }
};

// Nonoverlapping binary64 terms, smallest first. FastTwoSum recovers
// addition roundoff and an explicit FMA recovers product roundoff.
// Only used near the gravity cutoff, including on 53-bit long double.
template<int Capacity>
struct Expansion {
    std::array<double,Capacity> terms;
    int size=0;

    void add(double x) {
        int n=0;
        for (int i=0;i<size;++i) {
            double y=terms[i];
            if (std::abs(x)<std::abs(y)) std::swap(x,y);
            const double sum=x+y, error=y-(sum-x);
            if (error!=0) terms[n++]=error;
            x=sum;
        }
        if (x!=0) terms[n++]=x;
        size=n;
    }

    void add_product(double a,double b) {
        const double hi=a*b;
        add(std::fma(a,b,-hi));
        add(hi);
    }

    void add_square(double a,double b,double sign) {
        const double hi=a*b, lo=std::fma(a,b,-hi);
        add_product(sign*hi,hi);
        add_product(sign*2*hi,lo);
        add_product(sign*lo,lo);
    }
};

inline double cutoff_margin(double vs,double vp,double w,double k,double gravity) {
    // (XZ - Gamma^2)/rho^2. Each (k V)^2 - w^2 needs at most
    // 3 products for the square and one for w^2, two terms each.
    Expansion<8> shear, pressure;
    shear.add_square(k,vs,1);
    shear.add_product(-w,w);
    pressure.add_square(k,vp,1);
    pressure.add_product(-w,w);
    Expansion<2*8*8+6> difference;
    for (int i=0;i<shear.size;++i)
        for (int j=0;j<pressure.size;++j)
            difference.add_product(shear.terms[i],pressure.terms[j]);
    difference.add_square(k,gravity,-1);
    double sum=0;
    for (int i=0;i<difference.size;++i) sum+=difference.terms[i];
    return sum;
}

inline void check_gravity(double g) {
    if (!(g>=0 && std::isfinite(g)))
        throw std::invalid_argument("Expected finite nonnegative solid gravity");
}

inline void check_wave(const Material& p, double omega, double k) {
    if (!isotropic(p) || !std::isfinite(p.rho))
        throw std::invalid_argument("Solid Cowling propagation requires isotropic solids");
    if (!(omega>=0 && k>0 && std::isfinite(omega) && std::isfinite(k)))
        throw std::invalid_argument("Invalid solid frequency or wavenumber");
}

// On the decaying sheet u' = D u for u = [w, r]. Use the product
// and sum of the two vertical rates, with no division by their gap.
inline Halfspace halfspace(const Material& p,double omega,double k,double g,bool need_rates) {
    check_gravity(g);
    check_wave(p,omega,k);
    const double c=p.c33, l=p.c44;
    const double vs=p.vs(), vp=p.vp();
    // Compare to the rounded shear cutoff before any fused subtraction.
    if (!(omega<k*vs && omega<k*vp))
        throw std::domain_error("Solid Cowling halfspace requires two decaying modes");

    // A common power of two on (k, omega, g) scales the impedance by
    // that same factor. Keep k^4 in range in the constant coefficient.
    int exponent;
    k=std::frexp(k,&exponent);
    omega=std::scalbn(omega,-exponent);
    const double gravity=std::scalbn(g,-exponent);
    const double x=p.rho*std::fma(-k,vs,omega)*(omega+k*vs);
    const double z=p.rho*std::fma(-k,vp,omega)*(omega+k*vp);
    const double j=(p.c13+l)*k, gamma=p.rho*gravity*k;
    double margin=x*z-gamma*gamma;
    // Tail moments divide by the square root of the margin. Allow
    // eight eps of roundoff on the uncancelled product before testing
    // the 1e-9 relative target. This changes no trapping criterion.
    if (g>0 && std::abs(margin)<=(8*eps/1.e-9)*(x*z))
        margin=p.rho*p.rho*cutoff_margin(vs,vp,omega,k,gravity);
    if (!(margin>0))
        throw std::domain_error("Solid Cowling halfspace requires two decaying modes");
    const double product=std::sqrt(margin/(c*l));
    // Isotropic form of -(L X + C Z + J^2)/(C L) + 2 P.
    const double sum=std::sqrt(-x/l-z/c+2*product);
    Two lhs, rhs;
    lhs << c*sum,-j,j,l*sum;
    rhs << c*product-x,gamma,gamma,l*product-z;
    const Two a=lhs.inverse()*rhs;
    // L*(D10+k) loses the small coupling as L/C and omega tend to
    // zero. Eliminate D10 and rationalize CL*(k^2-P) using P^2.
    const double gap=(p.rho*omega*omega*(c*k*k-x)+gamma*gamma)/(k*k+product);
    const double coupling=(c*l*sum*gamma+k*(2*l*l*rhs(0,0)+(c-l)*gap))
                          /lhs.determinant();
    Two result;
    result << c*a(0,0),coupling,coupling,l*a(1,1);
    for (int i=0;i<result.size();++i) result(i)=std::scalbn(result(i),exponent);
    if (!result.allFinite()) throw std::runtime_error("Nonfinite solid impedance");
    // The physical rate product scales quadratically and may be out
    // of range even if every impedance entry is representable.
    if (!need_rates) return {result,0.,0.};
    const double rate_sum=std::scalbn(sum,exponent);
    const double rate_product=std::scalbn(product,2*exponent);
    if (!(rate_sum>0 && rate_product>0 && std::isfinite(rate_sum) && std::isfinite(rate_product)))
        throw std::runtime_error("Unrepresentable solid Cowling decay rates");
    return {result,rate_sum,rate_product};
}

} // namespace disper26::psv::isotropic_cowling
