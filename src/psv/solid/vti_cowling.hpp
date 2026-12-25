#pragma once

#include "vti_cowling_spectrum.hpp"

namespace disper26::psv {

// Explicit internal VTI policy. No implicit selection based on layer data.
class VtiCowlingSolid {
    const double g;

    static void check(const Material& p,double w,double k) {
        vti_cowling::validate(p);
        if (!(w>=0 && k>0 && std::isfinite(w) && std::isfinite(k)))
            throw std::invalid_argument("Invalid VTI frequency or wavenumber");
    }

public:
    using Reduced=CowlingSolid::Reduced;
    using Minors=CowlingSolid::Minors;
    using Halfspace=vti_cowling::Halfspace;
    struct Trace {
        double k, gravity;
        Halfspace tail;
        Plane plane;
        static double horizontal(const Material& p) { return vti_cowling::horizontal(p); }
    };

    explicit VtiCowlingSolid(double gravity) : g(gravity) {
        if (!(g>=0 && std::isfinite(g))) throw std::invalid_argument("Invalid VTI gravity");
    }
    double gravity() const { return g; }

    vti_cowling::Spectrum spectrum(const Material& p,double w,double k) const {
        check(p,w,k);
        return vti_cowling::Polynomial(p,w,k,g).spectrum();
    }

    enum class Fixed { Wavenumber, Frequency };

    // First untrapped binary64 speed. Zero denotes an empty low-speed sheet.
    double speed_limit(const Material& p,Fixed fixed,double value) const {
        check(p,0,value);
        using namespace vti_cowling;
        auto trapped=[&](double speed) {
            const Expansion c(speed);
            // At fixed omega multiply (omega,k,g) by c to avoid k=omega/0.
            return Polynomial(p,value*c,value,fixed==Fixed::Frequency ? g*c : Expansion(g)).trapped();
        };
        if (!trapped(0)) return 0;
        double lo=0, hi=std::sqrt(std::min(p.c44,p.c11)/p.rho);
        if (!(hi>0 && std::isfinite(hi))) throw std::runtime_error("Invalid VTI speed scale");
        if (trapped(hi)) hi*=2;
        if (!std::isfinite(hi) || trapped(hi))
            throw std::runtime_error("Cannot bracket the VTI trapping boundary");
        for (;;) {
            const double mid=lo+(hi-lo)*.5;
            if (mid==lo || mid==hi) return hi;
            if (trapped(mid)) lo=mid;
            else hi=mid;
        }
    }

    Halfspace halfspace(const Material& p,double w,double k) const {
        check(p,w,k);
        return vti_cowling::halfspace(p,w,k,g,true);
    }
    Two impedance(const Material& p,double w,double k) const {
        check(p,w,k);
        return vti_cowling::halfspace(p,w,k,g,false).z;
    }
    Minors initial(const Material& p,double w,double k) const {
        const Two z=impedance(p,w,k);
        Minors y(z(0,1),1,z(1,1),z(0,0),z.determinant());
        if (!y.allFinite()) throw std::runtime_error("Unrepresentable VTI minors");
        return y;
    }

    Mat state_generator(const Material& p,double w,double k) const {
        check(p,w,k);
        const double d=p.rho*w*w, gamma=p.rho*g*k, b=p.c13*k/p.c33;
        Mat a;
        a << 0,1/p.c33,b,0,
             -d,0,gamma,k,
             -k,0,0,1/p.c44,
             gamma,-b,vti_cowling::horizontal(p)*k*k-d,0;
        if (!a.allFinite()) throw std::runtime_error("Nonfinite VTI state generator");
        return a;
    }

    Reduced generator(const Material& p,double w,double k) const {
        check(p,w,k);
        Reduced b=computeRayleighReducedGeneratorSolid(p,w,k);
        b(I14,I13)=b(I24,I23)=vti_cowling::horizontal(p)*k*k-p.rho*w*w;
        b(I12,I13)=p.rho*g*k;
        b(I24,I12)=-2*b(I12,I13);
        if (!b.allFinite()) throw std::runtime_error("Nonfinite VTI compound generator");
        return b;
    }

private:
    struct Layer {
        Mat a;
        Reduced b;
        double stress;

        Vec state_scale() const { return Vec(1,1/stress,1,1/stress); }
        Minors minor_scale() const { return Minors(1,stress,1,1,1/stress); }

        int steps(const Material& p,double w,double k,double g,double h,int refinement) const {
            if (!(h>0 && std::isfinite(h) && refinement>0))
                throw std::invalid_argument("Invalid VTI thickness or refinement");
            // Scale all rates together before projecting the discriminant
            // (fourth order in wavenumber) back to binary64.
            int power;
            const double unit=std::frexp(k,&power);
            const vti_cowling::Polynomial poly(p,std::scalbn(w,-power),unit,
                                              std::scalbn(g,-power));
            // Use both real and imaginary parts, including mixed finite layers.
            using Complex=std::complex<double>;
            const Complex gap=std::sqrt(Complex(poly.disc.value(),0));
            const double den=2*poly.cl.value();
            const Complex q1=std::sqrt((-poly.b.value()+gap)/den);
            const Complex q2=std::sqrt((-poly.b.value()-gap)/den);
            // For a conjugate pair the compound oscillates at twice the
            // individual phase rate and decays at twice the real part.
            const double factor=poly.disc.sign()<0 ? 2. : 1.;
            const double spectral=std::max({
                factor*std::max(std::abs(q1.imag()),std::abs(q2.imag()))/.02,
                factor*std::min(q1.real(),q2.real())/.1,std::max(q1.real(),q2.real())/.5});
            const double rate=std::max({std::scalbn(spectral,power),
                2*a.cwiseAbs().rowwise().sum().maxCoeff(),
                2*b.cwiseAbs().rowwise().sum().maxCoeff()});
            if (!(rate>0 && std::isfinite(rate))) throw std::runtime_error("Invalid VTI rate");
            const double n=refinement*std::max(1.,std::ceil(h*rate));
            if (!(n>=1 && n<=1000000)) throw std::runtime_error("Excessive VTI mesh");
            return int(n);
        }
    };

    Layer layer(const Material& p,double w,double k) const {
        Layer s{state_generator(p,w,k),generator(p,w,k),0};
        // Balance the traction and displacement blocks with a common stress.
        const double r=std::max(std::abs(s.a(1,0)),std::abs(s.a(3,2)))+std::abs(s.a(1,2));
        s.stress=std::sqrt(r)*std::sqrt(std::min(p.c33,p.c44));
        if (!(s.stress>0 && std::isfinite(s.stress) && std::isfinite(1/s.stress)))
            throw std::runtime_error("Invalid VTI traction scale");
        const auto u=s.state_scale();
        const auto v=s.minor_scale();
        s.a=u.asDiagonal()*s.a*u.cwiseInverse().asDiagonal();
        s.b=v.asDiagonal()*s.b*v.cwiseInverse().asDiagonal();
        if (!s.a.allFinite() || !s.b.allFinite()) throw std::runtime_error("Invalid VTI scaling");
        return s;
    }

    template<class Matrix,class Scale>
    static Matrix physical(const Matrix& a,const Scale& scale,double h) {
        if (h==0) return Matrix::Identity();
        const Matrix e=scale.cwiseInverse().asDiagonal()*exponential(Matrix(a*h))*scale.asDiagonal();
        if (!e.allFinite()) throw std::runtime_error("VTI propagation overflow");
        return e;
    }

public:
    int substeps(const Material& p,double w,double k,double h,int refinement) const {
        return layer(p,w,k).steps(p,w,k,g,h,refinement);
    }
    Mat state(const Material& p,const WaveVariables<double>& v) const {
        const auto s=layer(p,v.omega,v.k);
        return physical(s.a,s.state_scale(),v.z);
    }
    Reduced reduced(const Material& p,const WaveVariables<double>& v) const {
        const auto s=layer(p,v.omega,v.k);
        return physical(s.b,s.minor_scale(),v.z);
    }

    // The log scale refers to physical minors with initial Y13=1.
    Minors propagate_at_k(const Stack& m,double w,double k,int refinement=1,
                          double* log_scale=nullptr) const {
        if (refinement<1) throw std::invalid_argument("Invalid VTI refinement");
        Minors y=initial(m.hs,w,k);
        double log=0, correction=0;
        auto normalize=[&]() {
            const double norm=y.stableNorm();
            if (!(norm>0 && std::isfinite(norm))) throw std::runtime_error("Lost VTI minors");
            y/=norm;
            if (log_scale) {
                const double add=std::log(norm)-correction, next=log+add;
                correction=(next-log)-add;
                log=next;
            }
        };
        for (int i=int(m.layers.size())-1;i>=m.first;--i) {
            const auto s=layer(m.layers[i],w,k);
            const int n=s.steps(m.layers[i],w,k,g,m.h[i],refinement);
            const Reduced e=exponential(Reduced(s.b*(m.h[i]/n)));
            y=s.minor_scale().asDiagonal()*y;
            for (int j=0;j<n;++j) {
                y=e*y;
                normalize();
            }
            y=s.minor_scale().cwiseInverse().asDiagonal()*y;
        }
        normalize();
        if (log_scale) *log_scale=log;
        return y;
    }

    Trace trace_at_k(const Stack& m,double w,double k,bool save=true,int refinement=1) const {
        if (refinement<1) throw std::invalid_argument("Invalid VTI refinement");
        Trace trace{k,g,halfspace(m.hs,w,k),{}};
        Basis& q=trace.plane.basis;
        q=lift(trace.tail.z);
        for (int i=int(m.layers.size())-1;i>=m.first;--i) {
            const auto s=layer(m.layers[i],w,k);
            const int n=s.steps(m.layers[i],w,k,g,m.h[i],refinement);
            const double dz=m.h[i]/n;
            const Mat step=s.a*dz, e=exponential(step);
            q=s.state_scale().asDiagonal()*q;
            for (int j=0;j<n;++j) {
                const Basis bottom=q;
                q.noalias()=e*bottom;
                const Two r=orthogonalize(q);
                if (save) trace.plane.slabs.push_back({i,dz,s.stress,step,bottom,r});
            }
            q=s.state_scale().cwiseInverse().asDiagonal()*q;
        }
        return trace;
    }
    Basis subspace_at_k(const Stack& m,double w,double k) const {
        return trace_at_k(m,w,k,false).plane.basis;
    }
};

} // namespace disper26::psv
