#pragma once

#include "../stack.hpp"

namespace disper26::psv::cowling {

using Minors = Eigen::Matrix<double,5,1>;
using Reduced = Eigen::Matrix<double,5,5>;

// Exterior square of the impedance lift in upward [w,t,r,s] order.
// Fix Y13=1 to preserve the orientation used for signed mode counts.
inline Minors initial_minors(const Two& z,const char* error) {
    Minors y(z(0,1),1,z(1,1),z(0,0),z.determinant());
    if (!y.allFinite()) throw std::runtime_error(error);
    return y;
}

} // namespace disper26::psv::cowling
