#pragma once

#include "../../../psv/solid/cowling_halfspace.hpp"
#include "../../../psv/solid/cowling_minors.hpp"
#include "../../../psv/solid/elastic.hpp"
#include "../../../psv/solid/subspace.hpp"

namespace disper26::psv {

// Internal, flat isotropic solid propagation. Gravity is a prescribed
// downward acceleration (km/s^2), independent of every fluid setting.
// The upward state is [w, t, r, s] with moving-interface tractions.
// No surface correction or hydrostatic traction jump is needed here.
class CowlingSolid {
public:
    using Reduced = cowling::Reduced;
    using Minors = cowling::Minors;
    using Halfspace = isotropic_cowling::Halfspace;

    explicit CowlingSolid(double gravity) : g(gravity) {
        isotropic_cowling::check_gravity(g);
    }

    double gravity() const { return g; }

    struct Trace {
        double k, gravity;
        Halfspace tail;
        Plane plane;
        static double horizontal(const Material& p) { return CowlingSolid::horizontal_stiffness(p); }
    };

    Mat state_generator(const Material& p, double omega, double k) const {
        isotropic_cowling::check_wave(p,omega,k);
        const double d=p.rho*omega*omega, b=p.c13*k/p.c33, gamma=p.rho*g*k;
        Mat a;
        a << 0,1/p.c33,b,0,
             -d,0,gamma,k,
             -k,0,0,1/p.c44,
             gamma,-b,horizontal_stiffness(p)*k*k-d,0;
        return a;
    }

    Reduced generator(const Material& p, double omega, double k) const {
        isotropic_cowling::check_wave(p,omega,k);
        const double gamma=p.rho*g*k;
        auto b=computeRayleighReducedGeneratorSolid(p,omega,k);
        // Use the same isotropic coefficient as the four-state generator.
        b(I14,I13)=b(I24,I23)=horizontal_stiffness(p)*k*k-p.rho*omega*omega;
        // Reduce the second compound with Y34 = -Y12 before exponentiation.
        b(I12,I13)+=gamma;
        b(I24,I12)-=2*gamma;
        return b;
    }

    Halfspace halfspace(const Material& p, double omega, double k) const {
        return isotropic_cowling::halfspace(p,omega,k,g,true);
    }

    Two impedance(const Material& p, double omega, double k) const {
        return isotropic_cowling::halfspace(p,omega,k,g,false).z;
    }

    // Return physical Haskell matrices for short signed increments only.
    // Use the normalized stack operations below for thick layers.
    Mat state(const Material& p, const WaveVariables<double>& v) const {
        return scaled_generator<4>(p,v.omega,v.k).physical(v.z);
    }

    Reduced reduced(const Material& p, const WaveVariables<double>& v) const {
        return scaled_generator<5>(p,v.omega,v.k).physical(v.z);
    }

    Minors initial(const Material& p, double omega, double k) const {
        return cowling::initial_minors(impedance(p,omega,k),"Nonfinite solid halfspace minors");
    }

    // Positive normalization preserves orientation for later counting.
    Minors propagate_at_k(const Stack& model, double omega, double k) const {
        return advance(model,omega,k,initial(model.hs,omega,k));
    }

    // Return a basis only. The elastic Plane integrals assume a different
    // halfspace and omit the solid gravitational terms in the energy.
    Basis subspace_at_k(const Stack& model, double omega, double k) const {
        return advance(model,omega,k,lift(impedance(model.hs,omega,k)));
    }

    // The two isotropic squared vertical rates are real, also when one
    // changes sign. Use the same phase and decay caps as the Bran counter.
    int substeps(const Material& p,double omega,double k,double h,int refinement) const {
        isotropic_cowling::check_wave(p,omega,k);
        const double s=omega/p.vs(), a=omega/p.vp();
        const double gap=std::hypot(.5*(s*s-a*a),g*k/(p.vs()*p.vp()));
        const double mid=k*k-.5*(s*s+a*a);
        const double phase=std::sqrt(std::max(0.,gap-mid));
        const double slow=std::sqrt(std::max(0.,mid-gap));
        const double fast=std::sqrt(std::max(0.,mid+gap));
        const double rate=std::max({k,s,std::sqrt(g*k)/p.vs(),phase/.02,slow/.1,fast/.5});
        const double n=refinement*std::ceil(h*rate);
        if (!(n>=1 && n<=1000000))
            throw std::runtime_error("Invalid or excessive solid propagation distance");
        return int(n);
    }

    Trace trace_at_k(const Stack& model,double omega,double k,
                     bool save=true,int refinement=1) const {
        if (refinement<1) throw std::invalid_argument("Expected positive Cowling refinement");
        Trace out{k,g,halfspace(model.hs,omega,k),{}};
        out.plane.basis=advance(model,omega,k,lift(out.tail.z),refinement,
                                save ? &out.plane.slabs : nullptr);
        return out;
    }

private:
    const double g;

    // A - F^2/C without subtracting nearly equal moduli in a soft solid.
    static double horizontal_stiffness(const Material& p) {
        return 4*p.c44*(1-p.c44/p.c33);
    }

    template<int Size>
    struct ScaledGenerator {
        using Matrix=Eigen::Matrix<double,Size,Size>;
        double rate;
        Eigen::Matrix<double,Size,1> scale, inv;
        Matrix a;

        Matrix step(double height) const {
            const Matrix increment=a*height;
            if (!increment.allFinite())
                throw std::invalid_argument("Nonfinite solid propagation step");
            const Matrix e=exponential(increment);
            if (!e.allFinite()) throw std::runtime_error("Solid propagation overflow");
            return e;
        }

        Matrix physical(double height) const {
            if (height==0) return Matrix::Identity();
            const Matrix e=inv.asDiagonal()*step(height)*scale.asDiagonal();
            if (!e.allFinite()) throw std::runtime_error("Solid propagation overflow");
            return e;
        }
    };

    // Divide both tractions by the same stress scale before exponentiation.
    // For minors the factors are the pair products up to a common scale.
    template<int Size>
    ScaledGenerator<Size> scaled_generator(const Material& p,double omega,double k) const {
        ScaledGenerator<Size> layer;
        if constexpr (Size==4) layer.a=state_generator(p,omega,k);
        else layer.a=generator(p,omega,k);
        const double vs=p.vs();
        layer.rate=std::max({k,omega/vs,std::sqrt(g*k)/vs});
        const double stress=p.c44*layer.rate;
        if (!(stress>0 && std::isfinite(stress) && std::isfinite(1/stress)))
            throw std::runtime_error("Invalid solid stress scale");
        if constexpr (Size==4) layer.scale << 1,1/stress,1,1/stress;
        else layer.scale << 1,stress,1,1,1/stress;
        layer.inv=layer.scale.cwiseInverse();
        layer.a=layer.scale.asDiagonal()*layer.a*layer.inv.asDiagonal();
        return layer;
    }

    template<class Field>
    Field advance(const Stack& model, double omega, double k, Field y,
                  int refinement=0,std::vector<Slab>* slabs=nullptr) const {
        constexpr bool reduced_field=std::is_same_v<Field,Minors>;
        for (int i=int(model.layers.size())-1;i>=model.first;--i) {
            const auto layer=scaled_generator<Field::RowsAtCompileTime>(model.layers[i],omega,k);
            const double n=refinement ? substeps(model.layers[i],omega,k,model.h[i],refinement)
                                      : std::ceil(model.h[i]*layer.rate);
            if (!(n>=1 && n<=1000000))
                throw std::runtime_error("Invalid or excessive solid propagation distance");
            const auto e=layer.step(model.h[i]/n);
            y=layer.scale.asDiagonal()*y;
            for (int step=0;step<int(n);++step) {
                if constexpr (reduced_field) {
                    y=e*y;
                    const double norm=y.cwiseAbs().maxCoeff();
                    if (!(norm>0 && std::isfinite(norm)))
                        throw std::runtime_error("Lost the reduced solid subspace");
                    y/=norm;
                } else {
                    const Basis bottom=y;
                    y.noalias()=e*bottom;
                    const Two r=orthogonalize(y);
                    if (slabs) {
                        const double dz=model.h[i]/n;
                        slabs->push_back({i,dz,layer.inv[1],layer.a*dz,bottom,r});
                    }
                }
            }
            y=layer.inv.asDiagonal()*y;
        }
        return y;
    }
};

} // namespace disper26::psv
