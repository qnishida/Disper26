#pragma once

#include "impedance.hpp"

namespace disper26::psv::cowling {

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

} // namespace disper26::psv::cowling
