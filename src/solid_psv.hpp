#pragma once

// Internal flat, isotropic P-SV solver. Included after PhysicalParameters.
// State [w,Tzz,r,Tzr], z upwards. Stress is in GPa and length in km.
#include <stdexcept>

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

// For the decaying halfspace, [Tzz,Tzr] = Z [w,r]. Rationalize
// (c/Vs)^2 / (1-p*s) before evaluation. The two exponential modes
// themselves are almost linearly dependent at gravity-wave speeds.
inline Two impedance(const Material& m, double k, double c) {
    const double b = m.rho*c*c/m.c44;
    if (!(b<1)) throw std::domain_error("The solid P-SV solution requires a decaying halfspace");
    const double a = m.c44/m.c33;
    const double p = std::sqrt(1-a*b), s = std::sqrt(1-b);
    const double d = (1+p*s)/(1+a*s*s);
    Two z;
    z << s*d, 2-d, 2-d, p*d;
    return (k*m.c44)*z;
}

inline Basis lift(const Two& z) {
    Basis v;
    v << 1,0, z(0,0),z(0,1), 0,1, z(1,0),z(1,1);
    return v;
}

// Matrix exponential on a bounded substep. Scaling the traction rows
// avoids any inverse P/SV wavenumber difference, including at cutoff.
template<class Matrix>
inline Matrix exponential(Matrix a) {
    double norm=a.cwiseAbs().rowwise().sum().maxCoeff();
    if (!std::isfinite(norm)) throw std::runtime_error("Nonfinite propagation distance");
    int n=0;
    while (norm>0.5) { a*=0.5; norm*=0.5; ++n; }
    Matrix term=Matrix::Identity(), sum=term;
    for (int j=1;j<=18;++j) {
        term=(term*a)/j;
        sum+=term;
        if (term.cwiseAbs().maxCoeff()<eps/4) break;
    }
    for (int j=0;j<n;++j) sum=sum*sum;
    return sum;
}

struct Slab {
    int index;
    double height, scale;
    Mat a; // generator times height, in the scaled coordinates
    Basis bottom;
    Two r;
};

struct Plane {
    Basis basis;
    std::vector<Slab> slabs; // bottom to top
    Pair free_shear() const { return {basis(3,1),-basis(3,0)}; }
    Vec bed() const { return basis*free_shear(); }
    double determinant_scale() const {
        return basis.row(1).norm()*basis.row(3).norm();
    }
    void require_pressure() const {
        if (!(std::abs(bed()[1])>128*eps*determinant_scale()))
            throw std::domain_error("Seabed pressure node or singular solid response");
    }
};

// Twice-orthogonalized 4 x 2 QR with positive diagonal. Coefficients
// transform by R, so downward recovery never propagates an unstable mode.
inline Two orthogonalize(Basis& v) {
    Two r=Two::Zero();
    r(0,0)=v.col(0).norm();
    v.col(0)/=r(0,0);
    for (int i=0;i<2;++i) {
        const double a=v.col(0).dot(v.col(1));
        v.col(1)-=a*v.col(0);
        r(0,1)+=a;
    }
    r(1,1)=v.col(1).norm();
    if (!(r(0,0)>0 && r(1,1)>0 && r.allFinite()))
        throw std::runtime_error("Lost the decaying solid subspace");
    v.col(1)/=r(1,1);
    return r;
}

inline Plane propagate(const Stack& model,double w,double c,bool save=false) {
    const double k=w/c;
    Plane p;
    p.basis=lift(impedance(model.hs,k,c));
    for (int i=int(model.layers.size())-1;i>=model.first;--i) {
        const auto& m=model.layers[i];
        const double rate=std::max(k,w/m.vs());
        const double scale=m.c44*rate, f=m.c13/m.c33;
        // z in km, stresses divided by scale. The regular generator has
        // no singularities at c=Vp, c=Vs or in the limit c/Vs -> 0.
        Mat a;
        a << 0,scale/m.c33,f*k,0,
             -m.rho*w*w/scale,0,0,k,
             -k,0,0,scale/m.c44,
             0,-f*k,((m.c11-f*m.c13)*k*k-m.rho*w*w)/scale,0;
        const double divisions=std::ceil(model.h[i]*rate);
        if (!(divisions>=1 && divisions<=1000000))
            throw std::runtime_error("Invalid or excessive solid propagation distance");
        const int n=int(divisions);
        const double dz=model.h[i]/n;
        a*=dz;
        const Mat e=exponential(a);
        p.basis.row(1)/=scale;
        p.basis.row(3)/=scale;
        for (int j=0;j<n;++j) {
            const Basis bottom=p.basis;
            p.basis.noalias()=e*bottom;
            const Two r=orthogonalize(p.basis);
            if (save) p.slabs.push_back({i,dz,scale,a,bottom,r});
        }
        p.basis.row(1)*=scale;
        p.basis.row(3)*=scale;
    }
    return p;
}

// Integral of y y^T from the bottom to the top of a slab. Evaluate
// phi_1(A (.) + (.) A^T) by its entire series on the bounded step.
inline Mat moments(const Slab& s,const Vec& y) {
    Mat term=y*y.transpose(), integral=term;
    for (int n=2;n<=64;++n) {
        const Mat v=s.a*term;
        term=(v+v.transpose())/n;
        integral+=term;
        if (term.cwiseAbs().maxCoeff()<=eps*integral.cwiseAbs().maxCoeff())
            return s.height*integral;
    }
    throw std::runtime_error("Solid moment series failed to converge");
}

// B is the upward displacement generator on the decaying subspace.
// The infinite tail solves B M + M B^T = u u^T, including repeated roots.
inline Two tail_generator(const Material& m,const Two& z,double k) {
    Two b;
    b << z(0,0)/m.c33,(z(0,1)+m.c13*k)/m.c33,
         z(1,0)/m.c44-k,z(1,1)/m.c44;
    return b;
}
inline Two tail_moments(const Two& b,const Pair& u) {
    const Two q=u*u.transpose();
    const Two adj=b.trace()*Two::Identity()-b;
    return (q+(adj*q*adj.transpose())/b.determinant())/(2*b.trace());
}

inline Mat unscale(Mat m,double scale) {
    m.row(1)*=scale; m.row(3)*=scale;
    m.col(1)*=scale; m.col(3)*=scale;
    return m;
}

struct LoadIntegrals {
    Vec bed;
    double slope=0; // -dRs/dc for unit pressure
    double inertia=0, potential=0, i3=0;
};

// The same bounded slabs work for either free-surface displacement or
// bed pressure normalization, including a pressure node in the former.
template<class Point, class Layer>
inline LoadIntegrals integrate_field(const Stack& model,double w,double c,const Plane& plane,
        Pair coefficients,const std::vector<double>& depths,Point on_point,Layer on_layer) {
    const double k=w/c;
    LoadIntegrals out;
    out.bed=plane.basis*coefficients;
    const int end=int(model.layers.size());
    // A decimal request and the accumulated interface depth can differ
    // by the roundoff of the thickness sum. Snap only the closest sample,
    // never across a neighbouring interface. Preserve the input labels.
    auto locations=depths;
    double interface_depth=0;
    for (int i=model.first;i<end && !depths.empty();++i) {
        interface_depth+=model.h[i];
        auto it=std::lower_bound(depths.begin(),depths.end(),interface_depth);
        if (it==depths.end() || (it!=depths.begin() &&
            interface_depth-*(it-1)<*it-interface_depth)) --it;
        const double spacing=i+1==end ? model.h[i] : std::min(model.h[i],model.h[i+1]);
        const double tol=std::min(.25*spacing,(i-model.first+2)*eps*interface_depth);
        if (std::abs(*it-interface_depth)<=tol)
            locations[it-depths.begin()]=interface_depth;
    }
    size_t next=0;
    double top=0, i3=0;
    auto slab=plane.slabs.rbegin();
    for (int i=model.first;i<=end;++i) {
        const Material& p=i==end ? model.hs : model.layers[i];
        auto point=[&](double d,const Vec& y) {
            on_point(i==end ? -1 : i,d,p,y);
        };
        Mat sum=Mat::Zero();
        if (i==end) {
            const Two z=impedance(p,k,c), b=tail_generator(p,z,k);
            const Basis v=lift(z);
            sum=v*tail_moments(b,coefficients)*v.transpose();
            for (;next<depths.size();++next) {
                const Two a=(top-locations[next])*b;
                point(depths[next],v*(exponential(a)*coefficients));
            }
        } else {
            const double bottom=top+model.h[i];
            int j=0;
            while (slab!=plane.slabs.rend() && slab->index==i) {
                const Slab& s=*slab++;
                coefficients=s.r.triangularView<Eigen::Upper>().solve(coefficients);
                const Vec y=s.bottom*coefficients;
                sum+=unscale(moments(s,y),s.scale);
                const bool last=slab==plane.slabs.rend() || slab->index!=i;
                ++j;
                const double base=last ? bottom : top+j*s.height;
                while (next<locations.size() && locations[next]<=base) {
                    const Mat a=((base-locations[next])/s.height)*s.a;
                    Vec v=exponential(a)*y;
                    v[1]*=s.scale; v[3]*=s.scale;
                    point(depths[next++],v);
                }
            }
            // Return both one-sided limits at a material interface.
            if (next && locations[next-1]==bottom) --next;
            top=bottom;
        }
        const double f=p.c13, c33=p.c33;
        i3+=(p.c11-f*f/c33)*sum(2,2)+(sum(0,3)-f/c33*sum(1,2))/k;
        out.inertia+=p.rho*(sum(0,0)+sum(2,2));
        out.potential+=sum(1,1)/p.c33+sum(3,3)/p.c44+
            k*k*(p.c11-p.c13*p.c13/p.c33)*sum(2,2);
        on_layer(p,sum);
    }
    out.i3=i3;
    out.slope=2*w*w*i3/(c*c*c);
    if (!std::isfinite(out.slope) || !out.bed.allFinite())
        throw std::runtime_error("Nonfinite pressure-load integral");
    return out;
}

template<class Point, class Layer>
inline LoadIntegrals integrate_load(const Stack& model,double w,double c,const Plane& plane,
        const std::vector<double>& depths,Point on_point,Layer on_layer) {
    plane.require_pressure();
    return integrate_field(model,w,c,plane,plane.free_shear()/(-plane.bed()[1]),
                           depths,on_point,on_layer);
}

inline LoadIntegrals integrate_load(const Stack& model,double w,double c,const Plane& plane) {
    return integrate_load(model,w,c,plane,{},
        [](int,double,const Material&,const Vec&) {},
        [](const Material&,const Mat&) {});
}
} // namespace disper26::psv
