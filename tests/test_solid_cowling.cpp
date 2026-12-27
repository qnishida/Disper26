#include "../src/validation/psv/solid/cowling.hpp"

using namespace disper26::psv;
using Minors = CowlingSolid::Minors;

constexpr double g=0.00980665;
const auto crust=createIsotropicParameters(3.2,5.8,2.7);
const auto hs=createIsotropicParameters(4.5,8.,3.3);

static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static Minors minors(const Basis& v) {
    const auto det=[&](int i,int j) {return v(i,0)*v(j,1)-v(j,0)*v(i,1);};
    return Minors(det(0,1),det(0,2),det(0,3),det(1,2),det(1,3));
}

static double load(const CowlingSolid& solid,const Stack& model,double omega,double k) {
    const Minors a=solid.propagate_at_k(model,omega,k);
    const Minors b=minors(solid.subspace_at_k(model,omega,k));
    // Positive QR factors and reduced rescalings must agree in orientation.
    require(a.normalized().isApprox(b.normalized(),1.e-9),"Inconsistent bed subspaces");
    return -a[I14]/a[I24];
}

static Two check_halfspace(const CowlingSolid& solid,const Material& p,double w,double k) {
    const Two z=solid.impedance(p,w,k);
    const Two d=tail_generator(p,z,k);
    const Basis q=lift(z);
    require(d.trace()>0 && d.determinant()>0,"Nondecaying displacement generator");
    require((solid.state_generator(p,w,k)*q).isApprox(q*d,1.e-12),
            "Halfspace is not invariant");
    require(minors(q).isApprox(solid.initial(p,w,k),1.e-12),"Halfspace minors");
    return z;
}

template<class Error=std::invalid_argument,class Operation>
static void reject(Operation operation,const char* reason) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(reason);
}

static void reject_halfspace(const CowlingSolid& solid,const Material& p,double w,double k) {
    reject<std::domain_error>([&]{ solid.impedance(p,w,k); },"Accepted a nondecaying halfspace");
}

static void check_cutoffs() {
    const CowlingSolid elastic(0), solid(g);
    // Both rounding directions for k Vs, including targets with FMA contraction.
    for (double k : {.0001,.0003,.01,.1}) {
        const double w=k*hs.vs();
        check_halfspace(elastic,hs,std::nextafter(w,0.),k);
        reject_halfspace(elastic,hs,w,k);
        reject_halfspace(elastic,hs,std::nextafter(w,2*w),k);
    }
    check_halfspace(elastic,hs,.0004,.0001);
    reject_halfspace(solid,hs,.0004,.0001);

    const auto unit=createIsotropicParameters(1.,2.,1.);
    check_halfspace(CowlingSolid(std::nextafter(2.,0.)),unit,0.,1.);
    reject_halfspace(CowlingSolid(2.),unit,0.,1.);

    // All inputs are exact binary fractions. At w = 3k, (Vs^2-9)(Vp^2-9)
    // is 81, so g = 9k is exactly critical even for a non-power-of-two k.
    const auto p=createIsotropicParameters(3.75,5.,1.);
    const double k=0x1p-10+0x1p-35, gc=9*k;
    reject_halfspace(CowlingSolid(gc),p,3*k,k);
    reject_halfspace(CowlingSolid(std::nextafter(gc,2*gc)),p,3*k,k);
    // Impedances from the independent 75-digit decaying eigenspace.
    Two target;
    target << .008789062845753506,.018676758285291724,
              .018676758285291724,.008789062845753507;
    require(check_halfspace(CowlingSolid(std::nextafter(gc,0.)),p,3*k,k)
                .isApprox(target,1.e-12),"Impedance just below the gravity cutoff");
    target << .040062532072812427,.05451790005866941,
              .05451790005866941,.044008381785643054;
    require(check_halfspace(solid,hs,.003,.00075).isApprox(target,1.e-12),
            "Long-wavelength impedance");
    // Scaling all three inputs scales Z linearly, even if k^4 alone would
    // underflow or overflow. Compare in the original units.
    for (double factor : {0x1p-300,0x1p+270}) {
        const Two z=CowlingSolid(g*factor).impedance(hs,.003*factor,.00075*factor);
        require((z/factor).isApprox(target,1.e-12),"Halfspace scaling");
    }

    // The exact sign switches between these adjacent k values at c = 2.
    const auto bed=createIsotropicParameters(3.,6.,2.75);
    const double lo=.0007752837554022559, hi=std::nextafter(lo,1.);
    reject_halfspace(solid,bed,2*lo,lo);
    check_halfspace(solid,bed,2*hi,hi);
}

static void check_soft_limit() {
    // A stress test for cancellation as L/C tends to zero. The small
    // coupling needs a relative check independent of the diagonal entries.
    const auto p=createIsotropicParameters(.0001,1.,1.9);
    const double k=.1, l=p.c44;
    const Two z=CowlingSolid(0).impedance(p,0.,k);
    const double exact=2*l*l*k/(p.c33+l);
    require(std::abs(z(0,1)/exact-1)<1.e-12,"Static soft halfspace coupling");
    // Nonzero frequency and gravity from the 75-digit reference.
    const CowlingSolid solid(1.e-13);
    const WaveVariables<double> step{1.e-9,k,1.};
    const Two zg=check_halfspace(solid,p,step.omega,k);
    require(std::abs(zg(0,1)/4.7503799358664515e-17-1)<1.e-12,"Soft halfspace coupling");
    require(std::abs(solid.state(p,step)(3,2)/7.625352243954065e-10-1)<1.e-12,
            "Soft state propagator");
    require(std::abs(solid.reduced(p,step)(I24,I13)/4.819737442404536e-22-1)<1.e-12,
            "Soft compound propagator");
}

static void check_short_steps() {
    const CowlingSolid solid(g);
    // Independent 75-digit exp(hG) and its (24,13) minor. Both steps are
    // short in wavelengths but their traction scales differ by six orders.
    const auto check=[&](const Material& p,double w,double k,double h,double a32,double b) {
        const WaveVariables<double> step{w,k,h};
        const Mat a=solid.state(p,step);
        const auto reduced=solid.reduced(p,step);
        require(std::abs(a(3,2)/a32-1)<1.e-12,"Short-step state accuracy");
        require(std::abs(reduced(I24,I13)/b-1)<1.e-12,"Short-step compound accuracy");
        require(solid.state(p,{w,k,0.}).isIdentity(0.),"Zero state increment");
        require(solid.reduced(p,{w,k,0.}).isIdentity(0.),"Zero compound increment");
        // Compare the round trip in the same units for displacement and traction.
        const double stress=p.c44*std::max({k,w/p.vs(),std::sqrt(g*k)/p.vs()});
        const Vec scale(1.,1./stress,1.,1./stress);
        const auto inv=scale.cwiseInverse().eval();
        const Mat f=scale.asDiagonal()*a*inv.asDiagonal();
        const Mat r=scale.asDiagonal()*solid.state(p,{w,k,-h})*inv.asDiagonal();
        require((r*f).isApprox(Mat::Identity(),1.e-12),"Short-step round trip");
        const Minors factors(1.,stress,1.,1.,1./stress);
        const auto undo=factors.cwiseInverse().eval();
        const CowlingSolid::Reduced forward=factors.asDiagonal()*reduced*undo.asDiagonal();
        const CowlingSolid::Reduced back=factors.asDiagonal()*solid.reduced(p,{w,k,-h})
                                         *undo.asDiagonal();
        require((back*forward).isIdentity(1.e-12),"Short-step compound round trip");
    };
    check(crust,2*M_PI/100,200.,.002,6486.412051564376,515890.65683644404);
    const double w=2*M_PI/500;
    check(createIsotropicParameters(.05,1.6,1.9),w,w/.08725,1.,
          .00009465318768638555,-7.203520889323943e-6);
}

static void check_matrices() {
    const double w=2*M_PI/100;
    for (double gravity : {0.,g}) {
        const CowlingSolid solid(gravity);
        // The finite layer permits oscillatory rates and P and SV cutoffs.
        for (double c : {.137,3.2,4.05,5.8,6.}) {
            const double k=w/c;
            const WaveVariables<double> v{w,k,1.};
            const Mat a=solid.state(crust,v);
            const auto b=solid.reduced(crust,v);
            const Mat inverse=solid.state(crust,{w,k,-1.});
            require((inverse*a).isApprox(Mat::Identity(),1.e-12),"Signed increment mismatch");
            // Test the full reduced operator on a spanning set of planes.
            for (double x : {-1.,0.,1.}) for (double y : {-1.,0.,1.}) {
                Two z;
                z << x,x*y,x*y,y;
                const Basis q=lift(z);
                require(minors(a*q).isApprox(b*minors(q),1.e-12),"Incorrect compound matrix");
            }
            if (gravity==0) {
                const Mat original=computeRayleighStatePropagatorRegular(crust,v).real();
                require(a.isApprox(original,1.e-12),"Elastic state limit");
                require(b.isApprox(computeRayleighReducedPropagatorRegular(crust,v),1.e-12),
                        "Elastic reduced limit");
            }
        }
        // Include the static repeated root at zero gravity.
        for (double omega : {0.,1.e-12,w}) {
            const double k=.1;
            const Two z=check_halfspace(solid,hs,omega,k);
            if (gravity==0)
                require(z.isApprox(impedance(hs,k,omega/k),1.e-12),"Elastic impedance limit");
        }
    }
}

static void check_stacks() {
    const CowlingSolid solid(g), elastic(0);
    // Fixed-k unit-pressure solutions from solid_cowling_reference.forced
    // at 75 digits. Use the coupled compliance tolerance for D/P.
    auto check=[&](Material layer,double h,double period,double c,double target) {
        const double w=2*M_PI/period, k=w/c;
        auto water=createIsotropicParameters(0.,1.5,1.03);
        Layers layers{water,layer};
        std::vector<double> heights{3.,h};
        const Stack model(layers,heights,hs);
        const double r=load(solid,model,w,k);
        require(std::abs(r/target-1)<1.e-9,"Independent unit-pressure reference");
        const Vec bed=propagate(model,w,c).bed();
        require(std::abs(-load(elastic,model,w,k)*bed[1]/bed[0]-1)<1.e-9,"Elastic D/P limit");
        layers[0].gravity=g;
        require(load(solid,model,w,k)==r,"Fluid gravity changed the solid propagator");
        layers[1].gravity=g;
        auto half=hs;
        half.gravity=g;
        require(load(solid,Stack(layers,heights,half),w,k)==r,"Implicit material gravity");
        Layers split{layer,layer};
        std::vector<double> halves{h/2,h/2};
        require(std::abs(load(solid,Stack(split,halves,hs),w,k)/r-1)<1.e-9,"Layer split");
    };
    check(crust,20.,100.,4.05,-148.53118801002313);
    check(createIsotropicParameters(.3,2.,1.9),3.,100.,.1365,-2.718539297417498);
    check(createIsotropicParameters(.05,1.6,1.9),3.,500.,.08725,-21.751367359218365);

    // Dissimilar layers test the upward order and the change of stress scale.
    const Layers mixed{createIsotropicParameters(.3,2.,1.9),crust};
    const std::vector<double> h{3.,20.};
    const double w=2*M_PI/100;
    const double ratio=load(solid,Stack(mixed,h,hs),w,w/1.5);
    require(std::abs(ratio/(-.9004222506812652)-1)<1.e-9,"Welded solid interface");

    // A direct exponential over kH = 1000 would overflow. A homogeneous
    // extension of the halfspace must preserve its decaying subspace.
    const Layers layers{hs};
    const std::vector<double> heights{10000.};
    const double k=.1;
    const Minors y=solid.initial(hs,w,k);
    const double r=load(solid,Stack(layers,heights,hs),w,k);
    require(std::abs(-r*y[I24]/y[I14]-1)<1.e-9,"Thick homogeneous extension");
    const Layers water{createIsotropicParameters(0.,1.5,1.03)};
    const double bare=load(solid,Stack({},{},hs),w,k);
    require(bare==load(solid,Stack(water,{3.},hs),w,k),"Ocean over bare halfspace");
}

static void check_invalid_inputs() {
    const CowlingSolid solid(g);
    const double inf=std::numeric_limits<double>::infinity();
    for (double value : {-1.,inf,std::numeric_limits<double>::quiet_NaN()}) {
        reject([&]{ (void)CowlingSolid(value); },"Invalid gravity");
        reject([&]{ solid.state_generator(crust,value,.1); },"Invalid frequency");
        reject([&]{ solid.impedance(hs,.1,value); },"Invalid wavenumber");
    }
    reject([&]{ solid.generator(crust,.1,0.); },"Zero wavenumber");
    reject([&]{ solid.state(crust,{.1,.2,inf}); },"Infinite propagation distance");
    auto vti=crust;
    vti.c11*=1.1;
    reject([&]{ solid.generator(vti,.1,.2); },"Accepted unvalidated anisotropy");
    const auto fluid=createIsotropicParameters(0.,1.5,1.03);
    reject([&]{ solid.initial(fluid,.1,.2); },"Liquid halfspace");
    reject([&]{ solid.propagate_at_k(Stack({crust,fluid},{1.,1.},hs),.1,.2); },
           "Liquid inside the solid stack");
    for (double h : {0.,-1.,1.e7})
        reject<std::runtime_error>([&]{ solid.subspace_at_k(Stack({crust},{h},hs),.1,.2); },
                                   "Invalid layer thickness");
}

int main() {
    check_matrices();
    check_stacks();
    check_cutoffs();
    check_short_steps();
    check_soft_limit();
    check_invalid_inputs();
}
