#pragma once

#include "../stack.hpp"

namespace disper26::psv::fluid {

inline double gravity(const Material& p) { return p.gravity*p.gravity_internal_scale; }

template<class T, class CT>
Eigen::Matrix<T, 2, 2> cowling_matrix(const T& effective_gravity,
        const CT& k_c, const CT& omega_sq, const CT& rho_c,
        const CT& nu_sq, const CT& z_c) {
    CT gravity_c = toComplex(effective_gravity);
    // Experimental Cowling-style constant-g fluid approximation in
    // the state [w, Tzz]^T, with g = effective_gravity:
    //
    //   dw/dz   = (k^2 g / omega^2) w
    //            + (1/C - k^2/(rho omega^2)) Tzz
    //   dTzz/dz = (-rho omega^2 + k^2 rho g^2 / omega^2) w
    //            - (k^2 g / omega^2) Tzz
    // This correction acts only within fluid layers.
    CT kg = k_c * k_c * gravity_c / omega_sq;
    CT a = kg;
    CT b = -nu_sq / (rho_c * omega_sq);
    CT c = -rho_c * omega_sq + k_c * k_c * rho_c * gravity_c * gravity_c / omega_sq;
    CT d = -kg;
    CT tr_half = (a + d) * toComplex(T(0.5));
    CT delta_sq = ((a - d) * (a - d)) * toComplex(T(0.25)) + b * c;
    CT E = ad_exp(tr_half * z_c);
    const auto cs = disper26_math::compute_entire_cs(CT(delta_sq*z_c*z_c));
    CT Cg = cs.c;
    CT Sg_over_delta = z_c*cs.s;

    Eigen::Matrix<T, 2, 2> B;
    B(0, 0) = (E * (Cg + (a - tr_half) * Sg_over_delta)).real();
    B(0, 1) = (E * b * Sg_over_delta).real();
    B(1, 0) = (E * c * Sg_over_delta).real();
    B(1, 1) = (E * (Cg + (d - tr_half) * Sg_over_delta)).real();
    return B;
}

inline Eigen::Matrix2d cowling_generator(const Material& p, double effective_gravity,
        double k_sq, double omega_sq, double rho_omega_sq, double b) {
    Eigen::Matrix2d A;
    const double kg = (k_sq * effective_gravity) / omega_sq;
    A(0, 0) = kg;
    A(0, 1) = b;
    A(1, 0) = -rho_omega_sq + (k_sq * p.rho * effective_gravity * effective_gravity) / omega_sq;
    A(1, 1) = -kg;
    return A;
}

// Uniform surface ocean, Tzz=0 at the top. Write t=(g/(omega*c))^2-1,
// a=g k^2/omega^2, nu^2=k^2+omega^2 t/alpha^2. For nu^2>0,
// B22 / (sinh(nu h)/nu) = E - t A, B21 / (sinh(nu h)/nu) = rho omega^2 t,
// E=2 nu/expm1(2 nu h), A=(k^2-omega^2/alpha^2)/(a+nu).
// This rationalizes a-nu and avoids subtracting two growing exponentials.
struct Ocean {
    double h, g, w, rw2, q, critical;
    Ocean(const Stack& m,double omega)
        : h(m.water),g(gravity(m.layers[0])),w(omega),
          rw2(m.layers[0].rho*w*w),q(rw2/m.layers[0].c33),critical(g/w) {}

    double coordinate(double c) const {
        return ((critical-c)/c)*((critical+c)/c);
    }
    double log_e(double nu) const {
        const double d=2*h*nu;
        return std::log(2*nu)-d-std::log(-std::expm1(-d));
    }

    // Initial search scale only. A compliant bed can put the first
    // coupled mode below half the slowest shear speed.
    double lower(const Stack& m) const {
        double v=std::min({critical,std::sqrt(g*h),m.hs.vs(),m.layers[0].vp()});
        for (size_t i=m.first;i<m.layers.size();++i) v=std::min(v,m.layers[i].vs());
        return 0.5*v;
    }

    // Common positive scaling by cosh(nu*h) in the evanescent regime.
    double secular(double c,const Vec& y) const {
        const double k=w/c, a=g/(c*c), t=coordinate(c), n2=k*k+q*t;
        double b21,b22;
        if (n2>0) {
            const double nu=std::sqrt(n2), z=nu*h;
            const double s=std::tanh(z)/nu;
            b21=rw2*t*s;
            b22=std::exp(log_e(nu))*s-t*((k*k-q)/(a+nu))*s;
        } else {
            const double nu=std::sqrt(-n2);
            const double s=nu==0 ? h : std::sin(nu*h)/nu;
            b21=rw2*t*s;
            b22=std::cos(nu*h)-a*s;
        }
        return (b21*y[0]+b22*y[1])/std::hypot(rw2*h*y[0],y[1]);
    }
};

} // namespace disper26::psv::fluid
