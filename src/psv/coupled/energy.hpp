#pragma once

#include "eigenfunctions.hpp"

namespace disper26::psv::coupled {

// The ordinary group-velocity AD trace can overflow before rescaling
// when kh is large. Use the stationary energy quotient on this branch.
inline EnergyIntegralResult<double> gravity_energy(const Stack& m,double w,double c) {
    const auto plane=SolidPropagation::subspace(m,w,c,true);
    const WaterTrace trace(m,w,c,plane);
    const auto solid=integrate_load(m,w,c,plane);
    const double x=trace.nu*m.water;
    // Integrals of the squared and mixed endpoint shape functions / h.
    double square, mixed;
    if (x<.003) {
        const double y=x*x;
        square=1./3+y*(-2./45+y*2./315);
        mixed=1./6+y*(-7./180+y*31./5040);
    } else {
        const double coth=1/std::tanh(x), csch=-2*std::exp(-x)/std::expm1(-2*x);
        square=(coth/x-csch*csch)/2;
        mixed=csch*(coth-1/x)/2;
    }
    const auto& f=m.layers[0];
    auto norm=[&](double a,double b) {
        return f.rho*m.water*(square*(a*a+b*b)+2*mixed*a*b);
    };
    const double p=-trace.bed[1], g=gravity(f);
    const double rs=g/(w*c), rb=(g*trace.bed[0]+p/f.rho)/(w*c);
    const double radial=norm(rs,rb);
    const double wr=f.rho*m.water*(square*(rs+trace.bed[0]*rb)+mixed*(rb+trace.bed[0]*rs));
    const double i1=solid.inertia*p*p+norm(1,trace.bed[0])+radial;
    const double i2=solid.potential*p*p+m.water*square*p*p/f.c33+2*g*(w/c)*wr;
    const double i3=solid.slope*p*p*c*c*c/(2*w*w)+c*c*radial;
    return {i1,i2,i3,c,i3/(c*i1)};
}

// For an oscillatory uniform ocean the upward fluid transfer is bounded.
// Normalize the shear-free solid state by surface displacement. Propagating
// the resulting state down a thick solid in one step would amplify roundoff
// in the growing solution, so integrate it on the stored decaying subspace.
template<class LayerIntegrals>
EnergyIntegralResult<double> oscillatory_energy(const Stack& m,double w,double c,
                                                LayerIntegrals integrate_layer) {
    const auto& f=m.layers.front();
    const auto plane=SolidPropagation::subspace(m,w,c,true);
    const Vec bed=plane.bed();
    const double k=w/c;
    const auto b=computeLayerMatrixLiquid(f,WaveVariables<double>{w,k,m.water});
    const double surface=b(0,0)*bed[0]+b(0,1)*bed[1];
    if (!std::isfinite(surface) || surface==0)
        throw std::runtime_error("Unresolved oscillatory ocean normalization");
    const auto solid=integrate_field(m,w,c,plane,plane.free_shear()/surface,{},
        [](int,double,const Material&,const Vec&) {}, [](const Material&,const Mat&) {});
    const auto fluid=integrate_layer(
        1.,0.,gravity(f)/(w*c),0.,f,m.water,w,k);
    const double i3=f.rho*c*c*fluid.int_ur2;
    const double i1=solid.inertia+f.rho*fluid.int_uz2_ur2;
    const double i2=solid.potential+fluid.int_szz2/f.c33+2*k*(k*i3+fluid.int_szz_ur);
    return {i1,i2,solid.i3+i3,c,(solid.i3+i3)/(c*i1)};
}

} // namespace disper26::psv::coupled

// Compute Rayleigh Energy Integrals (Standardized Ikeda Mapping)
template <typename T>
EnergyIntegralResult<T> computeRayleighEnergyIntegrals(
    const std::vector<RayleighEigenfunctionPoint<T>>& eigenfunctions,
    const std::vector<PhysicalParameters<T>>& layers,
    const std::vector<T>& thicknesses,
    const PhysicalParameters<T>& halfSpaceParams,
    T omega,
    T phaseVelocity
) {
    EnergyIntegralResult<T> res; res.I1 = T(0.0); res.I2 = T(0.0); res.I3 = T(0.0); res.phaseVelocity = phaseVelocity;
    if (eigenfunctions.size() < 2) return res;
    T k = omega / phaseVelocity; T k_sq = k * k;
    bool cowling=false;
    if constexpr (std::is_same_v<T,double>)
        cowling=disper26::psv::coupled::cowling_ocean(layers,halfSpaceParams);

    for (size_t i = 0; i < eigenfunctions.size() - 1; ++i) {
        const auto& p1 = eigenfunctions[i]; const auto& p2 = eigenfunctions[i+1];
        T dz = p2.depth - p1.depth; T z_mid = (p1.depth + p2.depth) * 0.5;
        PhysicalParameters<T> p = halfSpaceParams; T dep = 0.0;
        for(size_t l=0; l<layers.size(); ++l) { if(z_mid < dep+thicknesses[l]) { p=layers[l]; break; } dep+=thicknesses[l]; }

        auto integrands = [&](const RayleighEigenfunctionPoint<T>& pt) {
            // Ikeda: y1=uz, y2=szz, y3=ur, y4=szr.
            // Our struct has: ur, uz, szz, szr.
            // Be careful to map correctly.
            T y1 = pt.uz.real(); T y2 = pt.szz.real(); T y3 = pt.ur.real(); T y4 = pt.szr.real();

            // I1 = rho * (y1^2 + y3^2)
            T i1 = p.rho * (y1*y1 + y3*y3);
            if (isLiquidLayer(p)) {
                T i2_fluid = y2*y2 / p.c33;
                T i3_fluid = -(y2*y3) / k;
                if (cowling) {
                    const T cross=p.rho*(p.gravity*p.gravity_internal_scale)*y1*y3;
                    i2_fluid+=2.0*k*cross;
                    i3_fluid+=cross/k;
                }
                return std::vector<T>{i1, i2_fluid, i3_fluid};
            }
            // I2 = y2^2/C + y4^2/L + k^2(A - F^2/C)y3^2
            T i2 = (y2*y2/p.c33) + (y4*y4/p.c44) + k_sq * (p.c11 - p.c13*p.c13/p.c33) * y3*y3;
            // I3 = (A - F^2/C)y3^2 + (y1 y4 - F/C y2 y3)/k
            T i3 = (p.c11 - p.c13*p.c13/p.c33) * y3*y3 + (y1*y4 - (p.c13/p.c33)*y2*y3)/k;
            return std::vector<T>{i1, i2, i3};
        };
        auto v1 = integrands(p1); auto v2 = integrands(p2);
        res.I1 += (v1[0] + v2[0]) * 0.5 * dz; res.I2 += (v1[1] + v2[1]) * 0.5 * dz; res.I3 += (v1[2] + v2[2]) * 0.5 * dz;
    }
    // Half-space (Analytic)
    WaveVariables<T> wave; wave.omega = omega; wave.k = k; wave.z = T(0.0);
    DerivedComplexValues<T> dv = computeDerivedValues(halfSpaceParams, wave);
    T y1_0 = eigenfunctions.back().uz.real(); T y3_0 = eigenfunctions.back().ur.real();
    std::complex<T> eps1 = dv.eps1; std::complex<T> eps3 = dv.eps3; std::complex<T> det = eps1 - eps3;
    // c1 = (y3 - y1*eps3) / (eps1 - eps3)
    // c3 = (y1*eps1 - y3) / (eps1 - eps3)

    std::complex<T> c1 = (toComplex(y3_0) - eps3 * toComplex(y1_0)) / det;
    std::complex<T> c3 = (eps1 * toComplex(y1_0) - toComplex(y3_0)) / det;

    std::complex<T> cs[2] = {c1, c3}; std::complex<T> nus[2] = {dv.nu1, dv.nu3};

    std::complex<T> e_v[2] = {eps1, eps3};
    // d_v[0] = d1, d_v[1] = d2 (from DerivedComplexValues)
    // h_v[0] = d3*c44, h_v[1] = d4*c44 (from DerivedComplexValues)
    std::complex<T> d_v[2] = {dv.d1, dv.d2};
    std::complex<T> h_v[2] = {dv.d3 * toComplex(halfSpaceParams.c44), dv.d4 * toComplex(halfSpaceParams.c44)};

    T rho = halfSpaceParams.rho; T C = halfSpaceParams.c33; T L = halfSpaceParams.c44; T A = halfSpaceParams.c11; T F = halfSpaceParams.c13;

    for(int i=0; i<2; ++i) {
        for(int j=0; j<2; ++j) {
            // Integral of exp(-(nu_i + nu_j*)z) from 0 to inf is 1/(nu_i + nu_j*)
            std::complex<T> w = (cs[i] * std::conj(cs[j])) / (nus[i] + std::conj(nus[j]));

            // I1 = rho * (uz^2 + ur^2)
            // uz = c1*exp(-nu1*z) + c3*exp(-nu3*z)
            // ur = c1*eps1*exp(-nu1*z) + c3*eps3*exp(-nu3*z)
            // uz*uz* + ur*ur* = (c_i exp(-nu_i z) + c_j exp(-nu_j z)) * (c_k* exp(-nu_k* z) + c_l* exp(-nu_l* z))
            // This is sum over i,j of c_i c_j* (1 + eps_i eps_j*) exp(-(nu_i + nu_j*)z)
            res.I1 += (w * rho * (T(1.0) + e_v[i]*std::conj(e_v[j]))).real();

            // I2 = szz^2/C + szr^2/L + k^2(A - F^2/C)ur^2
            // szz = c1*d1*exp(-nu1*z) + c3*d2*exp(-nu3*z)
            // szr = c1*h1*exp(-nu1*z) + c3*h2*exp(-nu3*z)
            res.I2 += (w * (d_v[i]*std::conj(d_v[j])/C + h_v[i]*std::conj(h_v[j])/L + k_sq*(A - F*F/C)*e_v[i]*std::conj(e_v[j]))).real();

            // I3 = (A - F^2/C)ur^2 + (uz szr - F/C szz ur)/k
            // uz szr = (c_i exp(-nu_i z)) * (c_j* h_j* exp(-nu_j* z))
            // szz ur = (c_i d_i exp(-nu_i z)) * (c_j* e_j* exp(-nu_j* z))
            res.I3 += (w * ((A-F*F/C)*e_v[i]*std::conj(e_v[j]) + (T(1.0)*std::conj(h_v[j]) - (F/C)*d_v[i]*std::conj(e_v[j])) / k)).real();
        }
    }
    // get_magnitude, not std::abs: the latter has no AutoDiffScalar overload.
    if (get_magnitude(res.I1) > 1e-20) res.groupVelocity_Energy = res.I3 / (phaseVelocity * res.I1);
    return res;
}
