#pragma once

#include "../stack.hpp"

namespace disper26::psv {

// Lift [w, r] to [w, Tzz, r, Tzr] using the halfspace impedance.
inline Basis lift(const Two& z) {
    Basis v;
    v << 1,0, z(0,0),z(0,1), 0,1, z(1,0),z(1,1);
    return v;
}

// B is the upward displacement generator on the decaying subspace.
inline Two tail_generator(const Material& m,const Two& z,double k) {
    Two b;
    b << z(0,0)/m.c33,(z(0,1)+m.c13*k)/m.c33,
         z(1,0)/m.c44-k,z(1,1)/m.c44;
    return b;
}

} // namespace disper26::psv
