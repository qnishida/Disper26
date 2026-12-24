#pragma once

#include "../core/physics.hpp"

namespace disper26::psv {

using Material = PhysicalParameters<double>;
using Layers = std::vector<Material>;
using Vec = Eigen::Vector4d;
using Mat = Eigen::Matrix4d;
using Basis = Eigen::Matrix<double,4,2>;
using Pair = Eigen::Vector2d;
using Two = Eigen::Matrix2d;
constexpr double eps = std::numeric_limits<double>::epsilon();

inline bool same(double a, double b, double scale) {
    // Allow round-off from interpolating identical stiffnesses on a GRID.
    return std::abs(a-b) <= 64*eps*scale;
}

inline bool isotropic(const Material& p) {
    return p.rho > 0 && p.c44 > 0 && p.c33 > (4.0/3)*p.c44 &&
        same(p.c11,p.c33,p.c33) && same(p.c66,p.c44,p.c44) &&
        same(p.c13,p.c33-2*p.c44,p.c33);
}

// Non-owning view of the layer stack. The ocean, if present, starts at the surface.
struct Stack {
    const Layers& layers;
    const std::vector<double>& h;
    const Material& hs;
    int first = 0;
    double water = 0;
    Stack(const Layers& ls, const std::vector<double>& thickness, const Material& half)
        : layers(ls), h(thickness), hs(half) {
        if (layers.size()!=h.size()) throw std::invalid_argument("Missing layer thickness");
        while (first<int(h.size()) && isLiquidLayer(layers[first])) water+=h[first++];
    }
};

} // namespace disper26::psv
