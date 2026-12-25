#pragma once

#include "elastic.hpp"
#include "subspace.hpp"

namespace disper26::psv {

// Internal, flat isotropic solid propagation. Gravity is a prescribed
// downward acceleration (km/s^2), independent of every fluid setting.
// The upward state is [w, t, r, s] with moving-interface tractions.
// No surface correction or hydrostatic traction jump is needed here.
class CowlingSolid {
public:
    using Reduced = Eigen::Matrix<double,5,5>;
    using Minors = Eigen::Matrix<double,5,1>;

    explicit CowlingSolid(double gravity) : g(gravity) {
        if (!(g>=0 && std::isfinite(g)))
            throw std::invalid_argument("Expected finite nonnegative solid gravity");
    }

    double gravity() const { return g; }

    struct Halfspace {
        Two z;
        double sum, product; // physical q1+q2 and q1*q2 on the trapped sheet
        Two decay(const Material& p,double k) const { return tail_generator(p,z,k); }
    };

    struct Trace {
        double k, gravity;
        Halfspace tail;
        Plane plane;
        static double horizontal(const Material& p) { return CowlingSolid::horizontal_stiffness(p); }
    };

    Mat state_generator(const Material& p, double omega, double k) const {
        check(p,omega,k);
        const double d=p.rho*omega*omega, b=p.c13*k/p.c33, gamma=p.rho*g*k;
        Mat a;
        a << 0,1/p.c33,b,0,
             -d,0,gamma,k,
             -k,0,0,1/p.c44,
             gamma,-b,horizontal_stiffness(p)*k*k-d,0;
        return a;
    }

    Reduced generator(const Material& p, double omega, double k) const {
        check(p,omega,k);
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
        return solve_halfspace(p,omega,k,true);
    }

    Two impedance(const Material& p, double omega, double k) const {
        return solve_halfspace(p,omega,k,false).z;
    }

private:
    // On the decaying sheet u' = D u for u = [w, r]. Use the product
    // and sum of the two vertical rates, with no division by their gap.
    Halfspace solve_halfspace(const Material& p, double omega, double k,bool need_rates) const {
        check(p,omega,k);
        const double c=p.c33, l=p.c44;
        const double vs=p.vs(), vp=p.vp();
        // Compare to the rounded shear cutoff before any fused subtraction.
        if (!(omega<k*vs && omega<k*vp))
            throw std::domain_error("Solid Cowling halfspace requires two decaying modes");

        // A common power of two on (k, omega, g) scales the impedance by
        // that same factor. Keep k^4 in range in the constant coefficient.
        int exponent;
        k=std::frexp(k,&exponent);
        omega=std::scalbn(omega,-exponent);
        const double gravity=std::scalbn(g,-exponent);
        const double x=p.rho*std::fma(-k,vs,omega)*(omega+k*vs);
        const double z=p.rho*std::fma(-k,vp,omega)*(omega+k*vp);
        const double j=(p.c13+l)*k, gamma=p.rho*gravity*k;
        double margin=x*z-gamma*gamma;
        // Tail moments divide by the square root of the margin. Allow
        // eight eps of roundoff on the uncancelled product before testing
        // the 1e-9 relative target. This changes no trapping criterion.
        if (g>0 && std::abs(margin)<=(8*eps/1.e-9)*(x*z))
            margin=p.rho*p.rho*cutoff_margin(vs,vp,omega,k,gravity);
        if (!(margin>0))
            throw std::domain_error("Solid Cowling halfspace requires two decaying modes");
        const double product=std::sqrt(margin/(c*l));
        // Isotropic form of -(L X + C Z + J^2)/(C L) + 2 P.
        const double sum=std::sqrt(-x/l-z/c+2*product);
        Two lhs, rhs;
        lhs << c*sum,-j,j,l*sum;
        rhs << c*product-x,gamma,gamma,l*product-z;
        const Two a=lhs.inverse()*rhs;
        // L*(D10+k) loses the small coupling as L/C and omega tend to
        // zero. Eliminate D10 and rationalize CL*(k^2-P) using P^2.
        const double gap=(p.rho*omega*omega*(c*k*k-x)+gamma*gamma)/(k*k+product);
        const double coupling=(c*l*sum*gamma+k*(2*l*l*rhs(0,0)+(c-l)*gap))
                              /lhs.determinant();
        Two result;
        result << c*a(0,0),coupling,coupling,l*a(1,1);
        for (int i=0;i<result.size();++i) result(i)=std::scalbn(result(i),exponent);
        if (!result.allFinite()) throw std::runtime_error("Nonfinite solid impedance");
        // The physical rate product scales quadratically and may be out
        // of range even if every impedance entry is representable.
        if (!need_rates) return {result,0.,0.};
        const double rate_sum=std::scalbn(sum,exponent);
        const double rate_product=std::scalbn(product,2*exponent);
        if (!(rate_sum>0 && rate_product>0 && std::isfinite(rate_sum) && std::isfinite(rate_product)))
            throw std::runtime_error("Unrepresentable solid Cowling decay rates");
        return {result,rate_sum,rate_product};
    }

public:
    // Return physical Haskell matrices for short signed increments only.
    // Use the normalized stack operations below for thick layers.
    Mat state(const Material& p, const WaveVariables<double>& v) const {
        return scaled_generator<4>(p,v.omega,v.k).physical(v.z);
    }

    Reduced reduced(const Material& p, const WaveVariables<double>& v) const {
        return scaled_generator<5>(p,v.omega,v.k).physical(v.z);
    }

    Minors initial(const Material& p, double omega, double k) const {
        const Two z=impedance(p,omega,k);
        Minors y;
        y << z(0,1),1,z(1,1),z(0,0),z.determinant();
        if (!y.allFinite()) throw std::runtime_error("Nonfinite solid halfspace minors");
        return y;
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
        check(p,omega,k);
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

    // Nonoverlapping binary64 terms, smallest first. FastTwoSum recovers
    // addition roundoff and an explicit FMA recovers product roundoff.
    // Only used near the gravity cutoff, including on 53-bit long double.
    template<int Capacity>
    struct Expansion {
        std::array<double,Capacity> terms;
        int size=0;

        void add(double x) {
            int n=0;
            for (int i=0;i<size;++i) {
                double y=terms[i];
                if (std::abs(x)<std::abs(y)) std::swap(x,y);
                const double sum=x+y, error=y-(sum-x);
                if (error!=0) terms[n++]=error;
                x=sum;
            }
            if (x!=0) terms[n++]=x;
            size=n;
        }

        void add_product(double a,double b) {
            const double hi=a*b;
            add(std::fma(a,b,-hi));
            add(hi);
        }

        void add_square(double a,double b,double sign) {
            const double hi=a*b, lo=std::fma(a,b,-hi);
            add_product(sign*hi,hi);
            add_product(sign*2*hi,lo);
            add_product(sign*lo,lo);
        }
    };

    static double cutoff_margin(double vs,double vp,double w,double k,double gravity) {
        // (XZ - Gamma^2)/rho^2. Each (k V)^2 - w^2 needs at most
        // 3 products for the square and one for w^2, two terms each.
        Expansion<8> shear, pressure;
        shear.add_square(k,vs,1);
        shear.add_product(-w,w);
        pressure.add_square(k,vp,1);
        pressure.add_product(-w,w);
        Expansion<2*8*8+6> difference;
        for (int i=0;i<shear.size;++i)
            for (int j=0;j<pressure.size;++j)
                difference.add_product(shear.terms[i],pressure.terms[j]);
        difference.add_square(k,gravity,-1);
        double sum=0;
        for (int i=0;i<difference.size;++i) sum+=difference.terms[i];
        return sum;
    }

    static void check(const Material& p, double omega, double k) {
        if (!isotropic(p) || !std::isfinite(p.rho))
            throw std::invalid_argument("Solid Cowling propagation requires isotropic solids");
        if (!(omega>=0 && k>0 && std::isfinite(omega) && std::isfinite(k)))
            throw std::invalid_argument("Invalid solid frequency or wavenumber");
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
