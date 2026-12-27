#include "../src/validation/psv/solid/vti_cowling.hpp"
#include "../src/validation/psv/solid/cowling.hpp"
#include "../src/validation/psv/coupled/cowling_count.hpp"
#include "fixtures/vti_cowling_propagation.hpp"

using namespace disper26::psv;
using Solid=VtiCowlingSolid;
using Spectrum=vti_cowling::Spectrum;
using Minors=Solid::Minors;
using Fixed=Solid::Fixed;

static void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error,class F>
static void reject(F operation) {
    try { operation(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Unexpected VTI acceptance");
}

static Material rock(double f) {
    auto p=createIsotropicParameters(1.,2.,3.);
    p.c11=7; p.c33=4; p.c13=f; p.c44=4; p.c66=1;
    return p;
}

static Minors minors(const Basis& v) {
    auto det=[&](int i,int j) { return v(i,0)*v(j,1)-v(i,1)*v(j,0); };
    return Minors(det(0,1),det(0,2),det(0,3),det(1,2),det(1,3));
}

static void boundaries() {
    const Solid zero(0);
    auto p=rock(2);
    reject<std::invalid_argument>([&]{CowlingSolid(0).impedance(p,1,1);});
    require(zero.speed_limit(p,Fixed::Frequency,1)==1 &&
            zero.speed_limit(p,Fixed::Wavenumber,1)==1,"Oblique cutoff");
    for (double f : {2.,std::nextafter(2.,3.)})
        reject<std::domain_error>([&]{zero.impedance(rock(f),1,1);});
    require(zero.spectrum(rock(std::nextafter(-2.,-3.)),1,1)==Spectrum::Real &&
            zero.spectrum(rock(-2),1,1)==Spectrum::Repeated &&
            zero.spectrum(rock(std::nextafter(-2.,0.)),1,1)==Spectrum::Conjugate,
            "Repeated-rate transition");
    const double k=3./256, g=1./128;
    p=rock(-3);
    require(Solid(g).speed_limit(p,Fixed::Frequency,k)==1 &&
            Solid(g).speed_limit(p,Fixed::Wavenumber,k)==1,"Gravity cutoff");
    require(Solid(g).spectrum(p,k,k)==Spectrum::Zero,"Zero rate");
    for (double a : {g,std::nextafter(g,1.)})
        reject<std::domain_error>([&]{Solid(a).impedance(p,k,k);});
    require(Solid(g).speed_limit(p,Fixed::Wavenumber,1./256)==0 &&
            Solid(5./512).speed_limit(rock(4),Fixed::Wavenumber,3./512)==0,
            "Empty trapped sheet");
    require(Solid(g).speed_limit(p,Fixed::Frequency,2*k)!=
            Solid(g).speed_limit(p,Fixed::Wavenumber,2*k),"Different scan coordinates");
    p.c11=5; p.c13=4;
    reject<std::invalid_argument>([&]{zero.impedance(p,1,1);});
    p.c66=std::nextafter(1.,0.);
    zero.state_generator(p,1,1);
    p.c66=std::numeric_limits<double>::quiet_NaN();
    reject<std::invalid_argument>([&]{zero.state_generator(p,1,1);});
}

static void dense_cutoffs() {
    // Exercise the expansion storage with non-dyadic decimal inputs.
    // Power-of-two k makes the conversion from speed to frequency exact.
    for (int i=1;i<=16;++i) {
        auto p=rock((i-8)*.317);
        p.c11+=i*.137;
        p.c33+=i*.097;
        p.c44+=i*.019;
        p.rho+=i*.079;
        for (int e : {-12,-3,0,9}) {
            const double k=std::scalbn(1.,e);
            const Solid solid(.00012831);
            const double c=solid.speed_limit(p,Fixed::Wavenumber,k);
            require(c>0,"Unexpected empty VTI interval");
            const double w=std::nextafter(c,0.)*k;
            require(solid.halfspace(p,w,k).z.allFinite(),"Lost adjacent trapped VTI point");
            reject<std::domain_error>([&]{ solid.impedance(p,c*k,k); });
        }
    }
}

static void scale_limits() {
    const auto p=rock(0);
    const Solid zero(0);
    const auto hs=zero.halfspace(p,1,1);
    for (double k : {1.e-50,1.e80}) {
        require(zero.spectrum(p,k,k)==Spectrum::Conjugate,"Rescaled VTI spectrum");
        require((zero.impedance(p,k,k)/k).isApprox(hs.z,1.e-9),"Rescaled VTI impedance");
        require(zero.substeps(p,k,k,1/k,1)>0,"Rescaled VTI finite layer");
        for (Fixed fixed : {Fixed::Wavenumber, Fixed::Frequency})
            require(zero.speed_limit(p,fixed,k)==zero.speed_limit(p,fixed,1),
                    "Scale dependent VTI cutoff");
    }
    require(zero.impedance(rock(1.e-150),1,1).isApprox(hs.z,1.e-9),"Small F limit");
    require(zero.impedance(p,1.e-50,1).isApprox(zero.impedance(p,0,1),1.e-9),
            "Small frequency limit");
    require(Solid(1.e-110).impedance(p,1,1).isApprox(hs.z,1.e-9),"Small gravity limit");
    require(Solid(.00980665).speed_limit(p,Fixed::Frequency,1.e-26)>0,
            "Low frequency trapped sheet");
    require(zero.substeps(p,1.e-50,1.e-50,1.e-300,1)==1,"Thin layer step");
}

static void reference() {
    double worst=0, coupling=0, max_left=0, max_right=0, max_condition=0, max_chart=0;
    for (const auto& v : halfspaces) {
        auto p=rock(v.f);
        p.c11=v.a; p.c33=v.c; p.c44=v.l; p.c66=v.n; p.rho=v.rho;
        const Solid solid(v.g);
        const auto hs=solid.halfspace(p,v.w,v.k);
        Two z, m;
        z << v.z00,v.z01,v.z01,v.z11;
        m << v.m00,v.m01,v.m01,v.m11;
        const double error=(hs.z-z).norm()/z.norm();
        coupling=std::max(coupling,std::abs(hs.z(1,0)/v.z01-1));
        require(error<1.e-9 && ((hs.z-z).cwiseQuotient(z).array().abs()<1.e-9).all(),
                "VTI impedance");
        const Mat tail=cowling::tail_moment(p,hs,v.k,Pair(1,-.5));
        const Mat target=lift(z)*m*lift(z).transpose();
        require(tail.isApprox(target,1.e-9),"VTI tail");
        // Compare each block in its own units. The opposite mixed block
        // is its transpose. Do not let displacement mask a weak stress.
        for (int i : {0,1}) for (int j : {0,1}) {
            Two actual, expected;
            for (int a=0;a<2;++a) for (int b=0;b<2;++b) {
                actual(a,b)=tail(i+2*a,j+2*b);
                expected(a,b)=target(i+2*a,j+2*b);
            }
            require(actual.isApprox(expected,1.e-9),"VTI tail block");
        }
        worst=std::max({worst,error,(tail-target).norm()/target.norm()});
        const auto plane=lift(hs.z);
        // Diagnose cancellation before imposing symmetry. For the graph
        // basis the displacement block after orthonormalization is R^-1.
        Basis q=plane;
        const Two r=orthogonalize(q);
        max_chart=std::max(max_chart,r.norm()*r.inverse().norm());
        const double j=(v.f+v.l)*v.k, gamma=v.rho*v.g*v.k;
        Two lhs,rhs;
        lhs << v.c*hs.sum,-j,j,v.l*hs.sum;
        rhs << v.c*hs.product+v.l*v.k*v.k-v.rho*v.w*v.w,gamma,
               gamma,v.l*hs.product+v.a*v.k*v.k-v.rho*v.w*v.w;
        max_condition=std::max(max_condition,lhs.norm()*lhs.inverse().norm());
        const Two raw=lhs.inverse()*rhs;
        max_left=std::max(max_left,std::abs((v.c*raw(0,1)-v.f*v.k)/v.z01-1));
        max_right=std::max(max_right,std::abs(v.l*(raw(1,0)+v.k)/v.z01-1));
        const Two d=hs.decay(p,v.k);
        Two expected_d;
        expected_d << v.d00,v.d01,v.d10,v.d11;
        require(d.isApprox(expected_d,1.e-9),"VTI decay matrix");
        const auto a=solid.state_generator(p,v.w,v.k);
        // G*Q can cancel near a simultaneous slow-rate cutoff. Test its
        // backward residual independently of the relative D check above.
        require((a*plane-plane*d).norm()<=1.e-9*(a.norm()+d.norm())*plane.norm(),
                "VTI invariant plane");
        auto projector=[](Basis q) {
            orthogonalize(q);
            return Mat(q*q.transpose());
        };
        require((projector(plane)-projector(lift(z))).norm()<1.e-9,"VTI projector");
    }
    std::cout << "Largest relative impedance or tail error " << worst << '\n';
    std::cout << "Largest relative coupling error " << coupling << '\n';
    std::cout << "Maximum Frobenius conditions (displacement, decay solve) "
              << max_chart << " " << max_condition << '\n';
    std::cout << "Maximum raw relative coupling errors (upper, lower) "
              << max_left << " " << max_right << '\n';
}

static void layers() {
    const Solid solid(.25);
    const auto p=rock(0), hs=rock(-3);
    // The two halfspace barriers and a defective positive rate are
    // regular finite layers. Exercise both mesh selection and propagation.
    for (const auto& layer : {rock(2),rock(-2),rock(-3)}) {
        const Solid local(layer.c13==-3 ? 1./128 : 0.);
        const double k=layer.c13==-3 ? 3./256 : 1.;
        const int n=local.substeps(layer,k,k,1.,1);
        const WaveVariables<double> step{k,k,1./n};
        const Basis q=lift(Two::Identity());
        require(minors(local.state(layer,step)*q).isApprox(
                    local.reduced(layer,step)*minors(q),1.e-12),"Finite VTI boundary");
    }
    for (double w : {0.,1.,1.3,2.}) {
        for (double h : {0.,.03,-.03}) {
            const WaveVariables<double> step{w,1.,h};
            const Mat a=solid.state(p,step);
            const auto b=solid.reduced(p,step);
            for (double x : {-1.,0.,1.}) for (double y : {-1.,0.,1.}) {
                Two z;
                z << x,x*y,x*y,y;
                const Basis q=lift(z);
                require(minors(a*q).isApprox(b*minors(q),1.e-12),"VTI exterior square");
            }
        }
    }
    const Layers ls{p};
    const std::vector<double> h{1000};
    const Stack stack(ls,h,hs);
    for (int mesh : {1,2}) {
        double log=0;
        const auto y=solid.propagate_at_k(stack,1,1,mesh,&log);
        const auto trace=solid.trace_at_k(stack,1,1,false,mesh);
        require(y.isApprox(Eigen::Map<const Minors>(thick_reference),1.e-9) &&
                std::abs(log-thick_reference[5])<1.e-9,"Thick VTI compound");
        require(y.isApprox(minors(trace.plane.basis).normalized(),1.e-9),"Thick VTI QR");
    }
    reject<std::runtime_error>([&]{solid.substeps(p,1,1,1.e9,1);});
}

static void isotropic_limit() {
    const double g=.00980665,w=2*M_PI/100,k=w/4.05;
    const CowlingSolid iso(g);
    const Solid vti(g);
    const Layers layers{createIsotropicParameters(3.2,5.8,2.7)};
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    const std::vector<double> h{20};
    const Stack stack(layers,h,hs);
    auto check=[&](const auto& policy) -> Vec {
        const auto trace=policy.trace_at_k(stack,w,k);
        const double t=trace.plane.bed()[1];
        const auto a=cowling::reconstruct(stack,trace,{-1/t},true).total;
        return Vec(a.i1,a.i2,a.i3,a.wr)*std::scalbn(1.,a.exponent);
    };
    const Vec a=check(iso), b=check(vti);
    require(((a-b).cwiseQuotient(a).array().abs()<1.e-9).all(),"VTI isotropic energy");
    using coupled::solid_cowling::solid_count;
    require(solid_count(stack,iso,w,k,1).order==solid_count(stack,vti,w,k,1).order,
            "VTI isotropic count");
}

static void bed_cases() {
    double worst=0, moment_error=0;
    for (const auto& row : beds) {
        Layers layers;
        std::vector<double> heights;
        Material hs{};
        for (int i=0;i<=row.layers;++i) {
            const auto& v=row.stack[i];
            hs.c11=v[0]; hs.c33=v[1]; hs.c13=v[2]; hs.c44=v[3];
            hs.c66=v[4]; hs.rho=v[5];
            if (i<row.layers) {
                layers.push_back(hs);
                heights.push_back(v[6]);
            }
        }
        const Solid solid(row.g);
        const Stack stack(layers,heights,hs);
        for (int mesh : {1,2}) {
            const auto trace=solid.trace_at_k(stack,row.omega,row.k,true,mesh);
            const Vec bed=trace.plane.bed();
            const auto y=solid.propagate_at_k(stack,row.omega,row.k,mesh);
            for (double error : {std::abs(-bed[0]/bed[1]/row.ratio-1),
                                 std::abs(-bed[2]/bed[1]/row.radial-1),
                                 std::abs(-y[I14]/y[I24]/row.ratio-1)}) {
                require(error<1.e-9,"VTI bed response");
                worst=std::max(worst,error);
            }
            const auto m=cowling::reconstruct(stack,trace,{-1/bed[1]},false).total;
            const Vec expected(row.i1,row.i2,row.i3,row.wr);
            const Vec actual=Vec(m.i1,m.i2,m.i3,m.wr)*std::scalbn(1.,m.exponent);
            for (int j=0;j<4;++j) {
                const double diff=std::abs(actual[j]/expected[j]-1);
                require(diff<1.e-9,"VTI pressure-normalized solid moment");
                moment_error=std::max(moment_error,diff);
            }
        }
    }
    std::cout << "Largest relative bed error " << worst << '\n';
    std::cout << "Largest relative solid moment error " << moment_error << '\n';
}

int main() {
    boundaries();
    dense_cutoffs();
    scale_limits();
    reference();
    layers();
    isotropic_limit();
    bed_cases();
}
