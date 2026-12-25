#pragma once

#include "cowling.hpp"

namespace disper26::psv::cowling {

// The physical value is the stored mantissa times 2^exponent. Keep the
// solid and tail contributions even when they are negligible in the total.
struct Amplitude {
    double value;
    int exponent=0;

    Amplitude normalized() const {
        int shift=0;
        const double fraction=std::frexp(value,&shift);
        return {fraction,exponent+shift};
    }

    static Amplitude exponential(double log_value,double sign=1.) {
        constexpr double ln2=0.69314718055994530942;
        const double power=std::floor(log_value/ln2);
        // Leave room for products, squared fields and differences of powers.
        if (!(std::abs(power)<std::numeric_limits<int>::max()/16))
            throw std::runtime_error("Unresolved wavefield scale");
        return {std::copysign(std::exp(std::fma(-power,ln2,log_value)),sign),int(power)};
    }
};

// Separate the arbitrary basis scale from the physical amplitude before
// forming products. This also covers a bare halfspace with no QR steps.
inline void rescale(Pair& y,int& power) {
    const double norm=y.cwiseAbs().maxCoeff();
    if (!(norm>0 && std::isfinite(norm)))
        throw std::runtime_error("Lost Cowling coefficients");
    const int shift=std::ilogb(norm);
    for (double& x : y) x=std::scalbn(x,-shift);
    power+=shift;
}

inline std::pair<Pair,int> scaled_pair(Pair y,Amplitude factor) {
    auto a=factor.normalized();
    rescale(y,a.exponent);
    return {y*a.value,a.exponent};
}

struct Point {
    double depth;
    int layer; // -1 for the halfspace
    Vec y;     // w, t, r, s
    int exponent;
};

struct Integrals {
    double i1=0, i2=0, i3=0, wr=0;
    int exponent=0;

    bool empty() const { return i1==0 && i2==0 && i3==0 && wr==0; }

    void add(const Integrals& b) {
        // An empty contribution has no scale, even if the other term is
        // smaller than the smallest subnormal in physical units.
        if (b.empty()) return;
        if (empty()) { *this=b; return; }
        const int e=std::max(exponent,b.exponent);
        auto sum=[&](double x,double y) {
            return std::scalbn(x,exponent-e)+std::scalbn(y,b.exponent-e);
        };
        i1=sum(i1,b.i1);
        i2=sum(i2,b.i2);
        i3=sum(i3,b.i3);
        wr=sum(wr,b.wr);
        exponent=e;
    }

    double normalized(double value,Amplitude amplitude) const {
        const auto a=amplitude.normalized();
        return std::scalbn(value/(a.value*a.value),exponent-2*a.exponent);
    }
};

template<class Trace>
inline Integrals solid_terms(const Material& p,const Mat& m,double k,double gs,int power) {
    const double wr=p.rho*m(0,2);
    const double horizontal=Trace::horizontal(p)*m(2,2);
    return {p.rho*(m(0,0)+m(2,2)),
            m(1,1)/p.c33+m(3,3)/p.c44+k*k*horizontal+2*gs*k*wr,
            horizontal+(m(0,3)-p.c13/p.c33*m(1,2)+gs*wr)/k,wr,2*power};
}

// Solve D M + M D^T = u u^T with the compensated halfspace product.
// Recomputing det(D) from its entries loses accuracy at the cutoff.
template<class Halfspace>
inline Mat tail_moment(const Material& p,const Halfspace& hs,
                       double k,const Pair& u) {
    const Two d=hs.decay(p,k);
    const Two adj=hs.sum*Two::Identity()-d;
    const Two rhs=u*u.transpose();
    const Two m=(rhs+adj*rhs*adj.transpose()/hs.product)/(2*hs.sum);
    const Two dm=d*m;
    const double scale=rhs.norm()+2*d.norm()*m.norm();
    if (!(hs.sum>0 && hs.product>0 && m.allFinite() && std::isfinite(scale) &&
          (dm+dm.transpose()-rhs).norm()<=128*eps*scale))
        throw std::runtime_error("Unresolved solid Cowling halfspace integral");
    const Basis v=lift(hs.z);
    return v*m*v.transpose();
}

struct SolidField {
    Integrals total, tail;
    std::vector<Point> points;
};

// The same shear-free state supports a homogeneous eigenmode at a pressure
// node or a forced unit-pressure evaluation. No downward transfer matrix.
template<class Visitor=std::nullptr_t,class Trace>
inline SolidField reconstruct(const Stack& m,const Trace& trace,
                              Amplitude factor,bool samples,Visitor* visitor=nullptr) {
    SolidField out;
    const double k=trace.k, gs=trace.gravity;
    auto [coeff,power]=scaled_pair(trace.plane.free_shear(),factor);
    double depth=m.water;
    Vec top=trace.plane.basis*coeff;
    auto slabs=trace.plane.slabs.rbegin();
    for (int i=m.first;i<int(m.layers.size());++i) {
        if (slabs==trace.plane.slabs.rend() || slabs->index!=i)
            throw std::logic_error("Missing solid Cowling QR trace");
        if (samples) out.points.push_back({depth,i,top,power});
        do {
            const Slab& s=*slabs++;
            coeff=s.r.triangularView<Eigen::Upper>().solve(coeff);
            rescale(coeff,power);
            const Vec y=s.bottom*coeff;
            const auto terms=solid_terms<Trace>(m.layers[i],unscale(moments(s,y),s.scale),k,gs,power);
            out.total.add(terms);
            if constexpr (!std::is_same_v<Visitor,std::nullptr_t>)
                if (visitor) visitor->slab(s,y,power,terms,slabs==trace.plane.slabs.rend() || slabs->index!=i);
            top=y;
            top[1]*=s.scale;
            top[3]*=s.scale;
        } while (slabs!=trace.plane.slabs.rend() && slabs->index==i);
        depth+=m.h[i];
        if (samples) out.points.push_back({depth,i,top,power});
    }
    if (samples) out.points.push_back({depth,-1,lift(trace.tail.z)*coeff,power});
    out.tail=solid_terms<Trace>(m.hs,tail_moment(m.hs,trace.tail,k,coeff),k,gs,power);
    if constexpr (!std::is_same_v<Visitor,std::nullptr_t>)
        if (visitor) visitor->tail(trace.tail,coeff,power,out.tail);
    out.total.add(out.tail);
    const auto& e=out.total;
    if (!(e.i1>0 && std::isfinite(e.i1) && std::isfinite(e.i2) &&
          std::isfinite(e.i3) && std::isfinite(e.wr)))
        throw std::runtime_error("Invalid solid Cowling energy");
    return out;
}

// Signed normalized pressure determinant. Both traction rows use the
// same units and positive QR factors preserve the orientation.
inline double pressure(const Plane& plane) {
    const double scale=plane.determinant_scale();
    if (!(plane.basis.row(3).norm()>0 && std::isfinite(scale)))
        throw std::domain_error("Degenerate solid shear boundary");
    return scale==0 ? 0 : plane.bed()[1]/scale;
}

inline bool resolved_pressure(double fine,double coarse) {
    return std::abs(fine)>128*eps+std::abs(fine-coarse);
}

inline double slope(const Integrals& energy,double omega,double c,Amplitude pressure) {
    return 2*omega*omega*energy.normalized(energy.i3,pressure)/(c*c*c);
}

} // namespace disper26::psv::cowling
