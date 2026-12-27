#include "../src/psv/solid/cowling_whole_layer.hpp"
#include "../src/validation/psv/solid/cowling.hpp"
#include "../src/validation/psv/solid/vti_cowling.hpp"
#include "../src/validation/psv/coupled/cowling_wave.hpp"
#include "fixtures/vti_cowling_propagation.hpp"
#include "fixtures/vti_cowling_coupled.hpp"

using namespace disper26::psv;
using whole_layer::Minors;
namespace sc=disper26::psv::coupled::solid_cowling;

static void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static Material rock(double f) {
    Material p{};
    p.c11=7; p.c33=4; p.c13=f; p.c44=4; p.c66=1; p.rho=3;
    return p;
}

static void check_equal_diagonal_disc() {
    const double close=whole_layer::roundoff/whole_layer::target;
    double disc;
    for (double c:{4.,9.}) {
        Material p=rock(c-2);
        p.c11=p.c33=c;
        p.c44=p.rho=1;
        require(!whole_layer::equal_diagonal_disc(c,1,p.c13,0,0,1,close,disc),
                "Repeated root requires compensation");
        // A one-ulp perturbation in the stored F determines the sign
        // at the static limit. Exercise both subtraction orders.
        for (double toward:{0.,c}) {
            p.c13=std::nextafter(c-2,toward);
            for (double g:{0.,.00980665}) {
                const double w=g==0 ? 0. : .01;
                const double ref=vti_cowling::Polynomial(p,w,1,g).disc.value();
                require(whole_layer::equal_diagonal_disc(c,1,p.c13,w*w,g,1,close,disc)
                        && std::abs(disc/ref-1)<whole_layer::roundoff,
                        "Lost equal-diagonal discriminant residual");
            }
        }
    }
    require(!whole_layer::equal_diagonal_disc(9,1,0,0,0,1,close,disc),
            "Unsafe residual subtraction");
    require(!whole_layer::equal_diagonal_disc(4,5,1,0,0,1,close,disc),
            "Unsupported shear stiffness should use compensation");
    require(!whole_layer::equal_diagonal_disc(3.75,1.875,std::numeric_limits<double>::denorm_min(),
                                             0,0,0x1p180,close,disc),
            "Subnormal residual product needs compensation");
    require(!whole_layer::equal_diagonal_disc(0x1p300,0x1p299,0x1p-1022,0x1p-774,
                                             0,0x1p-179,close,disc),
            "Underflow would reverse the discriminant sign");
    const double f=std::nextafter(2.,4.);
    require(!whole_layer::equal_diagonal_disc(4,1,f,0,std::sqrt((f-2)*(f+4)),1,close,disc),
            "Cancellation in the factored discriminant needs compensation");
    require(whole_layer::equal_diagonal_disc(4,3,-2,.25,0,1,close,disc) && disc==.0625,
            "Negative coupling in equal-diagonal material");
    // Exterior square of the four-state exponential at 100 decimal digits.
    const Minors ref(.07483995576815555,.09354515047851349,.2993415815985726,
                     .299344387939055,.8980177285432791);
    auto p=createIsotropicParameters(1.,2.,1.);
    for (double l:{std::nextafter(1.,0.),1.,std::nextafter(1.,2.)}) {
        p.c44=l;
        for (double f:{std::nextafter(2.,0.),2.,std::nextafter(2.,4.)}) {
            p.c13=f;
            const auto r=whole_layer::apply(p,.01,2,.0001,10,Minors::Unit(I13));
            require((r.direction-ref).norm()<whole_layer::target &&
                    std::abs(r.log_norm-40.91815609564059)<whole_layer::target,
                    "Low-speed equal-diagonal action");
        }
    }
    // Independent four-state exponentials at 200 decimal digits.
    const auto crust=createIsotropicParameters(1.2,3.4,2.3);
    const auto thick=whole_layer::apply(crust,.01,2,.0001,100,Minors::Unit(I13));
    const Minors expected(.010661459134048328,.0072647967138150735,.08558266027313097,
                          .08558331063883531,.9925646886820578);
    require((thick.direction-expected).norm()<whole_layer::target &&
            std::abs(thick.log_norm-403.5208174678756)<whole_layer::target,
            "Rounded isotropic coupling in a thick layer");
    p.c11=p.c33=2.e80;
    p.c44=p.c66=1.e80;
    p.c13=0;
    const auto large=whole_layer::apply(p,1,1,0,1,Minors::Unit(I13));
    require(large.direction[I24]>0 && std::abs(large.log_norm-367.4489157546669)<whole_layer::target,
            "Finite discriminant after overflowing direct products");
}

static void check_retry_scope() {
    using Failure=whole_layer::Unresolved;
    const auto p=createIsotropicParameters(.001,1.6,1.9);
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    const double w=62.831853071795862,k=628318.53071795858;
    auto unstable=p;
    unstable.c13=unstable.c33;
    bool invalid_material=false;
    try { whole_layer::apply(unstable,w,k,0,.1,Minors::Unit(I13)); }
    catch (const std::invalid_argument&) { invalid_material=true; }
    require(invalid_material,"Invalid stiffness should not request precision");
    bool range=false;
    try { whole_layer::apply(p,w,k,0,.1,Minors::Constant(1.e308)); }
    catch (const Failure&) { throw; }
    catch (const std::runtime_error&) { range=true; }
    require(range,"Overflow should not request a cancellation retry");
    for (double h:{0.,.1}) {
        for (double x:{0.,std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
            bool invalid=false;
            try { whole_layer::apply(p,w,k,0,h,Minors::Constant(x)); }
            catch (const std::invalid_argument&) { invalid=true; }
            require(invalid,"Invalid input should not request precision");
        }
    }
    // Individual layers pass, but the accumulated log lost 3.88e-9
    // against a single 100-digit action of the same total thickness.
    const Layers layers(32,p);
    const std::vector<double> h(32,.1);
    whole_layer::propagate({Layers{p},std::vector<double>{.1},hs},w,k,0);
    bool unresolved=false;
    try { whole_layer::propagate({layers,h,hs},w,k,0); }
    catch (const Failure& e) { unresolved=e.reason==Failure::Reason::cancellation; }
    require(unresolved,"Accumulated precision loss in a soft stack");
}

static void check_initial() {
    const auto iso=createIsotropicParameters(4.5,8.,3.3);
    for (double g:{0.,.00980665}) {
        const auto y=whole_layer::initial(iso,4.,1,g);
        require(y[I13]==1 && y.isApprox(CowlingSolid(g).initial(iso,4.,1),1.e-9) &&
                y.isApprox(VtiCowlingSolid(g).initial(iso,4.,1),1.e-9),
                "Inconsistent isotropic halfspace orientation");
    }
    // The impedance can be finite while its determinant overflows.
    const Two z=vti_cowling::halfspace(iso,0,1.e200,0,false).z;
    require(z.allFinite() && !std::isfinite(z.determinant()),"Expected determinant overflow");
    bool overflow=false;
    try { vti_cowling::initial(iso,0,1.e200,0); }
    catch (const std::runtime_error&) { overflow=true; }
    require(overflow,"Nonfinite halfspace minors");
    // Independently generated with vti_cowling_propagation.impedance at
    // 110 digits, k=1. Each pair straddles a 1/64 screening threshold.
    const struct {
        double a,c,f,l,n,rho,w,g,z11,z12,z22;
    } guards[] = {
        // Impedance determinant
        {4,4,2,1,1,1,0.9304070835941949,0,
         0.46967414760413456,0.7185853458580608,1.134313046790522},
        {4,4,2,1,1,1,0.930407103594195,0,
         0.4696740701564363,0.7185853796670602,1.1343130101284158},
        // Rate product
        {4,4,2,1,1,1,0.9749480440673179,0,
         0.26238685098216713,0.8203765146835565,1.0299734900591713},
        {4,4,2,1,1,1,0.974948064067318,0,
         0.2623867330104198,0.8203765801560988,1.029973426306784},
        // Rate sum
        {7,4,2,4,1,3,0.9893202509643547,0,
         0.36183077723329743,1.9692307415590853,0.7072146863889546},
        {7,4,2,4,1,3,0.9893202709643548,0,
         0.36183043163718587,1.9692307969024558,0.7072140400397052},
        // Second traction
        {7,4,2,4,1,3,0.9383969728990793,0.5,
         1.4501469033560406,2.17516920956133,0.029925350075731216},
        {7,4,2,4,1,3,0.9383969928990794,0.5,
         1.4501466850434008,2.1751691594908813,0.029924809970828855},
        // First traction
        {14,10,-11,1,1,1,0.96303395979046,0.5,
         0.01166416373020044,1.269354760527365,1.8984256410623939},
        {14,10,-11,1,1,1,0.9630339797904601,0.5,
         0.011664012553399874,1.2693546896752739,1.8984255946005597},
        // Coupling
        {8,8,7.78,0.11,0.11,1,0.027359618781351715,0,
         0.21592269316096072,0.0033388601267339783,0.21665100329719225},
        {8,8,7.78,0.11,0.11,1,0.027359638781351718,0,
         0.21592269156147093,0.0033388606465334014,0.21665100276259702},
    };
    for (const auto& row : guards) {
        Material p{};
        p.c11=row.a; p.c33=row.c; p.c13=row.f; p.c44=row.l; p.c66=row.n; p.rho=row.rho;
        const auto y=whole_layer::initial(p,row.w,1,row.g);
        require(std::abs(y[I12]/row.z12-1)<1.e-9 && std::abs(y[I14]/row.z22-1)<1.e-9 &&
                std::abs(y[I23]/row.z11-1)<1.e-9 &&
                std::abs(y[I24]/(row.z11*row.z22-row.z12*row.z12)-1)<1.e-9,
                "Initial state near arithmetic switch");
    }
    for (const auto& v : halfspaces) {
        Material p{};
        p.c11=v.a; p.c33=v.c; p.c13=v.f; p.c44=v.l; p.c66=v.n; p.rho=v.rho;
        const auto y=whole_layer::initial(p,v.w,v.k,v.g);
        const Minors ref(v.z01,1,v.z11,v.z00,v.z00*v.z11-v.z01*v.z01);
        const auto compensated=vti_cowling::initial(p,v.w,v.k,v.g);
        for (const auto& state : {y,compensated})
            require(state[I13]==1 && state.isApprox(ref,1.e-9) &&
                    std::abs(state[I12]-v.z01)<=1.e-9*std::abs(v.z01),
                    "Halfspace impedance");
    }
    for (double f : {-4.,-2.,0.,2.,3.}) {
        for (double g : {0.,.25}) {
            const VtiCowlingSolid solid(g);
            const auto p=rock(f);
            const double limit=solid.speed_limit(p,VtiCowlingSolid::Fixed::Wavenumber,1);
            for (double w : {0.,.5*limit,.95*limit,std::nextafter(limit,0.)})
                require(whole_layer::initial(p,w,1,g).isApprox(solid.initial(p,w,1),1.e-9),
                        "Trapped initial value");
            bool rejected=false;
            try { whole_layer::initial(p,limit,1,g); }
            catch (const std::domain_error&) { rejected=true; }
            require(rejected,"Untrapped initial value");
        }
    }
}

static void finite_layers() {
    double worst=0;
    auto check=[&](Material p,double w,double k,double g) {
        for (double h : {0.,.03,-.03,3.}) {
            const auto ref=VtiCowlingSolid(g).reduced(p,{w,k,h});
            VtiCowlingSolid::Reduced actual;
            for (int i=0;i<5;++i) {
                const auto r=whole_layer::apply(p,w,k,g,h,Minors::Unit(i));
                actual.col(i)=std::exp(r.log_norm)*r.direction;
            }
            const double error=(actual-ref).norm()/ref.norm();
            require(error<1.e-9,"Whole-layer matrix");
            worst=std::max(worst,error);
        }
    };
    for (double f : {-4.,-2.,0.,2.})
        for (double x : {std::nextafter(f,-5.),f,std::nextafter(f,5.)})
            check(rock(x),1,1,0);
    for (double g : {std::nextafter(1./128,0.),1./128,std::nextafter(1./128,1.)})
        check(rock(-3),3./256,3./256,g);
    for (double w : {0.,1.,1.3,2.}) check(rock(0),w,1,.25);
    auto p=rock(0);
    p.c11=2; p.c33=p.c44=p.rho=1;
    check(p,1,1,0);
    p.c11=p.c33=4; p.c13=2;
    for (double g : {0.,1.,2.,3.,2.-1.e-8,2.+1.e-8}) check(p,0,1,g);
    // Straddle the Taylor switch on both sides of the zero rate.
    for (double gap : {.0099,.0101,.1249,.1251}) for (int sign : {-1,1}) {
        const double g=std::sqrt(4+sign*2*gap*gap/9);
        check(p,0,1,g);
        // Negative u near the shear cutoff of rock(0).
        check(rock(0),std::sqrt((4+sign*gap*gap/27)/3),1,0);
    }
    // Binary64 w*w lies at a rounding midpoint. Reference log amplitude
    // from cowling_whole_layer.Layer.apply at 100 decimal digits.
    const double w=1-5*std::ldexp(1.,-27);
    const auto thick=whole_layer::apply(p,w,1,0,1.e5,Minors::Unit(I13));
    require(std::abs(thick.log_norm-86637.460437309126)<1.e-9,"Thick shear cutoff");
    const Minors weak(-1.0004728507946512,-1.0002363881444232,-.8660253500145049,
                      .0002729574939056081,1.0009457015893077);
    bool lost=false;
    try { whole_layer::apply(p,w,1,0,2.e4,weak); }
    catch (const whole_layer::Unresolved& e) {
        lost=e.reason==whole_layer::Unresolved::Reason::cancellation;
    }
    require(lost,"Unresolved intermediate cancellation accepted");
    for (double h : {.499999,.500001}) {
        const auto ref=VtiCowlingSolid(0).reduced(p,{0,1,h});
        const auto r=whole_layer::apply(p,0,1,0,h,Minors::Unit(I13));
        require((std::exp(r.log_norm)*r.direction).isApprox(ref.col(I13),1.e-9),
                "Series boundary");
    }
    auto check_log=[&](double w,double g,double h,double expected) {
        const auto r=whole_layer::apply(p,w,1,g,h,Minors::Unit(I13));
        require(std::abs(r.log_norm-expected)<1.e-9,"Large near-coincident nodes");
    };
    check_log(0,2-3.1e-8,50000,70725.145023848177);
    check_log(0,2+3.1e-8,50000,70716.777841937952);
    check_log(2+24*eps,0,70000,11.15481818289622);
    check_log(0,std::sqrt(4-2*.0101*.0101/9.e4/9.e4),90000,127290.57274758138);
    const auto crust=createIsotropicParameters(3.2,5.8,2.7);
    const double l=crust.c44;
    lost=false;
    try { whole_layer::apply(crust,0,1,0,30,Minors(2*l,1,0,0,-4*l*l)); }
    catch (const whole_layer::Unresolved& e) {
        lost=e.reason==whole_layer::Unresolved::Reason::cancellation;
    }
    require(lost,"Unresolved static null vector accepted");
    require(whole_layer::apply(p,0,1.e-155,0,0,Minors::Unit(I24)).direction==Minors::Unit(I24),
            "Zero thickness identity");
    const auto thin=whole_layer::apply(p,0,1,0,1.e-160,Minors::Unit(I13));
    require(thin.direction.isApprox(Minors::Unit(I13),1.e-9),"Thin layer");
    const auto unit=whole_layer::apply(p,0,1,0,1,Minors::Unit(I13));
    for (double k : {1.e-80,1.e80}) {
        const auto scaled=whole_layer::apply(p,0,k,0,1/k,Minors::Unit(I13));
        Minors y=unit.direction;
        y[I13]/=k;
        y[I24]*=k;
        require(scaled.direction.isApprox(y/y.stableNorm(),1.e-9) &&
                std::abs(scaled.log_norm-unit.log_norm-std::log(k*y.stableNorm()))<1.e-9,
                "Equivalent dimensionless thickness");
    }
    bool unresolved=false;
    try { whole_layer::apply(p,0,1,0,1.e9,Minors::Unit(I13)); }
    catch (const whole_layer::Unresolved& e) {
        unresolved=e.reason==whole_layer::Unresolved::Reason::exponent;
    }
    require(unresolved,"Unresolved phase accepted");
    p=rock(-4);
    p.c11=3; p.c33=8; p.c66=.5; p.rho=2;
    check(p,1,1,0);
    bool rejected=false;
    try {
        whole_layer::apply(p,1,1,0,1000,Minors(4,1,-2,-4,-8));
    } catch (const whole_layer::Unresolved& e) {
        rejected=e.reason==whole_layer::Unresolved::Reason::cancellation;
    }
    require(rejected,"Undetected subdominant input");
    const Layers layers{rock(0)};
    const Material hs=rock(-3);
    const std::vector<double> h{1000};
    const auto r=whole_layer::propagate({layers,h,hs},1,1,.25);
    require((r.direction-Eigen::Map<const Minors>(thick_reference)).norm()<1.e-9 &&
            std::abs(r.log_norm-thick_reference[5])<1.e-9,"Thick whole layer");
    std::cout<<"Maximum relative matrix error "<<worst<<", thick log error "
             <<std::abs(r.log_norm-thick_reference[5])<<'\n';
}

static void coupled_roots() {
    static_assert(std::size(beds)==std::size(modes));
    double direction=0,log_error=0,speed=0,residual=0,ratio=0;
    auto record=[](double& largest,double error,double tolerance,const char* what) {
        require(error<tolerance,what);
        largest=std::max(largest,error);
    };
    for (size_t i=0;i<std::size(beds);++i) {
        const auto& b=beds[i];
        const auto& r=modes[i];
        Layers layers{createIsotropicParameters(0.,1.5,1.03)};
        layers[0].gravity=r.gw;
        std::vector<double> heights{r.depth};
        Material hs{};
        for (int j=0;j<=b.layers;++j) {
            const auto& v=b.stack[j];
            hs.c11=v[0]; hs.c33=v[1]; hs.c13=v[2]; hs.c44=v[3]; hs.c66=v[4]; hs.rho=v[5];
            if (j<b.layers) {
                layers.push_back(hs);
                heights.push_back(v[6]);
            }
        }
        const Stack m(layers,heights,hs);
        if (std::string(r.name)=="bare_horizontal") {
            for (auto [period,x] : std::vector<std::pair<int,double>>{
                    {10,-240.15428691212848},{5,-964.7764570706338}}) {
                const sc::Ocean deep(m,2*M_PI/period);
                const sc::Wave wave(deep,x,true);
                const auto v=whole_layer::propagate(m,deep.w,wave.k,b.g).direction;
                require(std::abs(wave.secular(deep,Vec(v[I14],v[I24],0,0)))<=1.e-12,
                        "Deep gravity coordinate");
            }
            const auto v=whole_layer::propagate(m,b.omega,b.omega/dry_speed,b.g).direction;
            require(std::abs(v[I24])<1.e-12 && std::abs(v[I14])>1.e-12,"Pressure node");
        }
        const auto a=whole_layer::propagate(m,b.omega,b.k,b.g);
        double log=0;
        const auto y=VtiCowlingSolid(b.g).propagate_at_k(m,b.omega,b.k,2,&log);
        record(direction,(a.direction-y).norm(),1.e-9,"Whole-layer direction");
        record(log_error,std::abs(a.log_norm-log),1.e-9,"Whole-layer log norm");
        const double response=-a.direction[I14]/a.direction[I24];
        require(std::isfinite(response),"Invalid bed response");
        record(ratio,std::abs(response/b.ratio-1),1.e-9,"Whole-layer bed response");
        const sc::Ocean ocean(m,b.omega);
        auto value=[&](double c) {
            const sc::Wave wave(ocean,c);
            const auto v=whole_layer::propagate(m,b.omega,wave.k,b.g).direction;
            return wave.secular(ocean,Vec(v[I14],v[I24],0,0));
        };
        double lo=r.lo,hi=r.hi,left=value(lo);
        require(left*value(hi)<0,"Lost local crossing");
        for (int j=0;j<56;++j) {
            const double mid=(lo+hi)/2;
            if (left*value(mid)>0) lo=mid;
            else hi=mid;
        }
        const double root=std::abs(value(lo))<std::abs(value(hi)) ? lo : hi;
        record(speed,std::abs(root/r.c-1),1.e-9,"Whole-layer phase speed");
        record(residual,std::abs(value(root)),1.e-12,"Whole-layer residual");
    }
    std::cout<<"Maximum direction, log, response, phase and residual errors "
             <<direction<<" "<<log_error<<" "<<ratio<<" "<<speed<<" "<<residual<<std::endl;
}

int main() {
    check_equal_diagonal_disc();
    check_retry_scope();
    check_initial();
    finite_layers();
    coupled_roots();
}
