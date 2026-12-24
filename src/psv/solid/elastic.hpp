#pragma once

#include "../../core/physics.hpp"

// Rayleigh state propagator evaluated without the P/SV modal eigenvectors.
// The state ordering is [uz, szz, ur, szr], and the signs match the existing
// computeLayerMatrixP_SV formulas (the derivative at z=0 is G below).  This
// representation is entire in the material parameters at nu1=0 and nu3=0;
// unlike the modal formula it never forms eps1, d1, or a difference of nearly
// identical modal exponentials.
template <typename T>
Eigen::Matrix<typename ComplexType<T>::type, 4, 4>
computeRayleighStatePropagatorRegular(
    const PhysicalParameters<T>& p,
    const WaveVariables<T>& v
) {
    using CT = typename ComplexType<T>::type;
    using Matrix4 = Eigen::Matrix<CT, 4, 4>;

    auto scalar_constant = [&](double value) {
        T out = make_zero_like(p.rho);
        out = out + value;
        return out;
    };

    const CT zero = toComplex(make_zero_like(p.rho));
    const CT one = toComplex(scalar_constant(1.0));
    const CT c33 = toComplex(p.c33);
    const CT c44 = toComplex(p.c44);
    const CT c13 = toComplex(p.c13);
    const CT rho = toComplex(p.rho);
    const CT omega = toComplex(v.omega);
    const CT k = toComplex(v.k);

    Matrix4 G;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            G(i,j) = zero;

    G(0,1) = one / c33;
    G(0,2) = c13 * k / c33;
    G(1,0) = -rho * omega * omega;
    G(1,3) = k;
    G(2,0) = -k;
    G(2,3) = one / c44;
    G(3,1) = -c13 * k / c33;
    G(3,2) = (toComplex(p.c11) - c13*c13/c33) * k*k - rho*omega*omega;

    Matrix4 H;
    const CT z = toComplex(v.z);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            H(i,j) = G(i,j) * z;

    // Scale from primal values only.  With ||H||_inf <= 0.5, 24 Taylor terms
    // leave a remainder far below double precision; repeated squaring then
    // restores the requested thickness while preserving AD derivatives.
    double norm_inf = 0.0;
    for (int i = 0; i < 4; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < 4; ++j)
            row_sum += std::abs(get_val(H(i,j).real())) + std::abs(get_val(H(i,j).imag()));
        if (!std::isfinite(row_sum))
            throw std::runtime_error("Nonfinite solid propagation matrix");
        norm_inf = std::max(norm_inf, row_sum);
    }
    int squarings = 0;
    if (norm_inf > std::numeric_limits<double>::max() * 0.5)
        squarings = std::numeric_limits<double>::max_exponent + 1;
    else if (norm_inf > 0.5)
        squarings = static_cast<int>(std::ceil(std::log2(norm_inf / 0.5)));
    const double inv_scale = std::ldexp(1.0, -squarings);
    const CT inv_scale_c = toComplex(scalar_constant(inv_scale));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            H(i,j) = H(i,j) * inv_scale_c;

    auto multiply = [&](const Matrix4& A, const Matrix4& B) {
        Matrix4 C;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                CT acc = zero;
                for (int q = 0; q < 4; ++q) acc = acc + A(i,q) * B(q,j);
                C(i,j) = acc;
            }
        }
        return C;
    };

    Matrix4 result, term;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const CT identity = (i == j) ? one : zero;
            result(i,j) = identity;
            term(i,j) = identity;
        }
    }
    for (int n = 1; n <= 24; ++n) {
        term = multiply(term, H);
        const CT divisor = toComplex(scalar_constant(double(n)));
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                term(i,j) = term(i,j) / divisor;
                result(i,j) = result(i,j) + term(i,j);
            }
    }
    for (int n = 0; n < squarings; ++n) result = multiply(result, result);
    return result;
}

// Second compound of the regular 4x4 propagator, reduced from the six minors
// [12,13,14,23,24,34] with the Rayleigh invariant Y_34=-Y_12.  This reproduces
// the existing five-component Dunkin state without modal divisions.
template <typename T>
Eigen::Matrix<T, 5, 5> computeRayleighReducedPropagatorRegular(
    const PhysicalParameters<T>& p,
    const WaveVariables<T>& v
) {
    using CT = typename ComplexType<T>::type;
    const auto P = computeRayleighStatePropagatorRegular(p, v);
    constexpr int pairs[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
    CT C2[6][6];
    for (int r = 0; r < 6; ++r) {
        const int i = pairs[r][0], j = pairs[r][1];
        for (int c = 0; c < 6; ++c) {
            const int k = pairs[c][0], l = pairs[c][1];
            C2[r][c] = P(i,k)*P(j,l) - P(i,l)*P(j,k);
        }
    }

    Eigen::Matrix<T, 5, 5> B;
    for (int r = 0; r < 5; ++r) {
        B(r,0) = (C2[r][0] - C2[r][5]).real();
        for (int c = 1; c < 5; ++c) B(r,c) = C2[r][c].real();
    }
    return B;
}

// Closed-form z-derivative generator A = B'(0) of the 5-component reduced
// Dunkin propagator B(z) = exp(A z) for a homogeneous VTI solid layer.
// Derived from the 4x4 state generator G in computeRayleighStatePropagatorRegular
// and the second-compound reduction with Y_34 = -Y_12.  Only 12 of the 25
// entries are nonzero, and the formula is regular across critical speeds,
// uncoupled layers, and coalescing roots.
inline Eigen::Matrix<double, 5, 5> computeRayleighReducedGeneratorSolid(
    const PhysicalParameters<double>& p,
    double omega,
    double k
) {
    const double inv_c33 = 1.0 / p.c33;
    const double g01 = inv_c33;
    const double g02 = (p.c13 * k) * inv_c33;
    const double g10 = -p.rho * omega * omega;
    const double g23 = 1.0 / p.c44;
    const double g32 = (p.c11 - (p.c13 * p.c13) * inv_c33) * (k * k) + g10;

    Eigen::Matrix<double, 5, 5> A = Eigen::Matrix<double, 5, 5>::Zero();
    A(I12, I14) = k;
    A(I12, I23) = -g02;
    A(I13, I14) = g23;
    A(I13, I23) = g01;
    A(I14, I12) = -2.0 * g02;
    A(I14, I13) = g32;
    A(I14, I24) = g01;
    A(I23, I12) = 2.0 * k;
    A(I23, I13) = g10;
    A(I23, I24) = g23;
    A(I24, I14) = g10;
    A(I24, I23) = g32;
    return A;
}

#include "../../dispersion_rayleigh.hpp"

template <typename T>
Eigen::Matrix<T, 5, 5> computeLayerMatrix(
    const PhysicalParameters<T>& physParams,
    const WaveVariables<T>& waveVars
) {
    return computeRayleighReducedPropagatorEntire(physParams, waveVars);
}
