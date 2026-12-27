#include "../src/validation/psv/coupled/solid_cowling.hpp"
#include "../src/disper26.cpp"
#include "fixtures/vti_cowling_propagation.hpp"
#include "fixtures/vti_cowling_coupled.hpp"

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;
constexpr double g=.00980665;
static_assert(!sc::supported_solid<const VtiCowlingSolid>);

static void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void check(double actual,double expected,const char* name) {
    if (!(std::abs(actual-expected)<=1.e-9*std::abs(expected))) {
        std::cerr<<std::setprecision(17)<<name<<" got "<<actual<<", expected "<<expected<<'\n';
        throw std::runtime_error(name);
    }
}

template<class F>
static void reject(sc::Reason reason,F run) {
    try { run(); }
    catch (const sc::Failure& e) {
        if (e.reason==reason) return;
        throw;
    }
    throw std::runtime_error("Unexpected coupled VTI acceptance");
}

static Material rock(const double* p) {
    Material m{};
    m.c11=p[0]; m.c33=p[1]; m.c13=p[2]; m.c44=p[3]; m.c66=p[4]; m.rho=p[5];
    return m;
}

static Material water(double gw) {
    auto p=createIsotropicParameters(0.,1.5,1.03);
    p.gravity=gw;
    return p;
}

static double state(const sc::Field& f,int i,int j) {
    return std::scalbn(f.points.at(i).y[j],f.points[i].exponent);
}

static void elastic(const Stack& m,const CoupledCase& r,const sc::Result& mode) {
    auto value=[&](double c) {
        return coupled::rayleigh_phase_value(m.layers,m.h,m.hs,mode.omega,c);
    };
    double a=r.lo,b=r.hi;
    require(value(a)*value(b)<0,"Elastic bracket");
    for (int n=0;n<55;++n) {
        double mid=a+(b-a)*.5;
        if (value(a)*value(mid)>0) a=mid;
        else b=mid;
    }
    check(mode.c,b,"Elastic speed");
    const auto points=computeRayleighEigenfunctions(m.layers,m.h,m.hs,mode.omega,b,1);
    double u=calculateGroupVelocityFullAD(m.layers,m.h,m.hs,mode.omega,b,WaveType::Rayleigh);
    check(mode.field.group_velocity,u,"Elastic group speed");
    require(points.size()==4 && mode.field.points.size()==5,"Elastic interfaces");
    for (size_t i=0;i<points.size();++i) {
        const auto& p=points[i];
        const int index=i+1==points.size() ? int(mode.field.points.size())-1 : int(i);
        Vec y(p.uz.real(),p.szz.real(),p.ur.real(),p.szr.real());
        const auto& q=mode.field.points.at(index);
        require(q.depth==p.depth && y.isApprox(std::scalbn(1.,q.exponent)*q.y,1.e-9),"Elastic state");
    }
}

static double max_speed=0, max_group=0, max_residual=0;

static void compare(const Stack& m,const sc::Result& mode,const VtiBedCase& b,const CoupledCase& r) {
    const auto& f=mode.field;
    max_speed=std::max(max_speed,std::abs(mode.c/r.c-1));
    max_group=std::max(max_group,std::abs(f.group_velocity/r.u-1));
    max_residual=std::max(max_residual,mode.residual);
    check(mode.c,r.c,"Coupled speed");
    require(mode.residual<=1.e-12 && mode.jump()==(r.u>0 ? 1 : -1),"Signed crossing");
    require(f.response && f.dc_dgs,"Regular response");
    check(f.group_velocity,r.u,"Signed group velocity");
    check(*f.dc_dgs,r.dc,"Gravity sensitivity");
    check(f.response->ratio,r.ratio,"Bed response");
    check(f.response->slope,2*b.omega*b.omega*b.i3/std::pow(r.c,3),"Pressure slope");
    const auto& e=f.total;
    check(e.i2/e.i1,b.omega*b.omega,"Energy balance");
    const sc::Ocean o(m,b.omega);
    const sc::Wave v(o,mode.c);
    const Vec bed(state(f,2,0),state(f,2,1),state(f,2,2),0);
    const auto fluid=sc::WaterField(o,v,bed,{1,0}).energy(o,v,m.layers.front());
    auto moment=[&](double total,double solid,double liquid,double expected,double pressure_unit,double water) {
        check(f.solid.normalized(solid,f.bed_pressure),pressure_unit,"Solid integral");
        check(std::scalbn(total,e.exponent),expected,"Total integral");
        check(std::scalbn(liquid,fluid.exponent),water,"Water integral");
    };
    moment(e.i1,f.solid.i1,fluid.i1,r.i1,b.i1,r.water1);
    moment(e.i2,f.solid.i2,fluid.i2,r.i2,b.i2,r.water2);
    moment(e.i3,f.solid.i3,fluid.i3,r.i3,b.i3,r.water3);
    check(std::scalbn(f.solid.wr,f.solid.exponent),r.wr,"Gravity cross integral");
    check(state(f,0,0),1,"Surface displacement");
    check(state(f,0,1),0,"Surface pressure");
    check(state(f,2,0),r.w,"Bed displacement");
    check(state(f,2,1),r.t,"Bed traction");
    check(state(f,2,2),r.r,"Bed radial displacement");
    require(std::abs(state(f,2,3))<1.e-12 && state(f,1,2)!=state(f,2,2),"Bed slip");
    for (int j : {0,1}) check(state(f,1,j),state(f,2,j),"Water match");
    require(f.points.size()==size_t(3+2*b.layers),"Missing solid interfaces");
    for (int i=3;i<3+2*b.layers;i+=2)
        for (int j=0;j<4;++j) check(state(f,i,j),state(f,i+1,j),"Welded interface");
}

// Independent inventories and static inertia in vti_cowling_inventory.py.
template<class Solver>
static void inventory(const Stack& m,const std::string& name,Solver& solver,
                      const VtiBedCase& b) {
    const sc::Ocean ocean(m,b.omega);
    const VtiCowlingSolid solid(b.g);
    auto off=[&](double c,int seed,int dry,int fluid,int total) {
        const sc::Wave v(ocean,c);
        for (int mesh : {1,2}) {
            auto count=sc::solid_count(m,solid,b.omega,v.k,mesh);
            const Vec bed=solid.trace_at_k(m,b.omega,v.k,false,mesh).plane.bed();
            require(count.seed==seed && count.order==dry,"Off-root dry inertia");
            sc::add_water(count,ocean,v,bed,v.secular(ocean,bed));
            require(count.fluid==fluid && count.order==total,"Off-root ocean count");
        }
    };
    int order=0;
    auto root=[&](double a,double b,double c,int jump) {
        auto r=solver.local(a,b);
        check(r.c,c,"Inventory speed");
        require(r.lower.order==order && r.jump()==jump && r.upper.order==order+jump &&
                r.residual<=1.e-12,"Inventory order");
        order+=jump;
    };
    if (name=="bare_horizontal") {
        off(.08,0,0,-1,0);
        off(4.19,0,0,1,2);
        off(4.3,-1,1,0,2);
        root(.13,.14,.13717408063243458,1);
        root(4.1,4.3,4.185541259343894,1);
    } else if (name=="crust_horizontal") {
        off(.08,0,0,-1,0);
        off(4.1,0,1,0,2);
        off(4.3,-1,1,0,2);
        root(.13,.14,.13716650107770664,1);
        root(3.8,4.25,4.059958531391447,1);
    } else if (name=="lower") {
        off(.01,0,0,-1,0);
        off(.03,0,0,0,1);
        off(.0548,0,0,-1,0);
        off(.06,0,0,0,1);
        reject(sc::Reason::Ambiguous,[&]{solver.local(.01,.08);});
        root(.01,.03,.013213127894393925,1);
        root(.0544,.0548,.05448675844152209,-1);
        root(.0548,.0552,.05511982253981996,1);
        root(4.1,4.3,4.1884639267609565,1);
        // With gravity on both sides, track the external branch from the
        // rigid bed independently of the fluid-only pair above.
        const auto external=Solver(m,b.omega,VtiCowlingSolid(g)).external_gravity();
        check(external.c,.0861949595305811,"Soft-bed external speed");
        require(external.loading==1 && external.forward_order()==0,"Soft-bed external branch");
        const std::vector<double> h{3.,3.};
        Solver fold({m.layers,h,m.hs},2*M_PI/300,VtiCowlingSolid(0));
        reject(sc::Reason::Fold,[&]{fold.external_gravity();});
    }
    if (order) {
        const double end=solid.speed_limit(m.hs,VtiCowlingSolid::Fixed::Frequency,b.omega);
        off(end*(1-std::sqrt(eps)),-1,1,0,order);
    }
}

static void stability() {
    const double p[]={7,4,-3,4,1,3};
    const auto hs=rock(p);
    auto dense=hs;
    dense.rho=4;
    const Layers layers{dense};
    const std::vector<double> h{10};
    for (double gs : {.006,.0068,.008}) {
        for (int mesh : {1,2}) {
            const auto a=sc::solid_count({layers,h,hs},VtiCowlingSolid(gs),0,.01,mesh);
            require(a.seed==-(gs>.007) && a.order==(gs>.0065),"Static density inversion");
        }
    }
}

template<class Solver>
static void boundaries(const Material& hs) {
    const double w=2*M_PI/100;
    const Layers ocean{water(g)};
    const std::vector<double> depth{3};
    const Stack m(ocean,depth,hs);
    const VtiCowlingSolid solid(g);
    const double cutoff=solid.speed_limit(hs,VtiCowlingSolid::Fixed::Frequency,w);
    Solver solver(m,w,solid);
    reject(sc::Reason::Untrapped,[&]{solver.local(cutoff,4.6);});
    reject(sc::Reason::Budget,[&]{Solver(m,w,solid,1).external_gravity();});
    // High-precision roots from test_vti_cowling_reference.py::test_deep_coordinate.
    for (auto [period,x] : std::vector<std::pair<int,double>>{
            {10,-240.15428691212848},{5,-964.7764570706338}}) {
        Solver deep(m,2*M_PI/period,solid);
        auto mode=deep.external_gravity();
        auto local=deep.local(x-1,x+1,sc::Coordinate::LogT);
        for (const auto* r : {&mode,&local}) {
            require(std::abs(r->log_t.value()-x)<=1.e-12 && r->residual<=1.e-12 &&
                    r->forward_order()==0,"Deep VTI root");
            check(r->field.group_velocity,g/(2*r->omega),"Deep velocity");
            if (period==5) require(r->field.solid.i1>0 && r->field.solid.exponent < -1074,
                                   "Underflowed deep solid");
        }
    }
    // The independent dry traction zero coincides with an acoustic
    // half-wavelength. The midpoint is a displacement node.
    const double dry=dry_speed;
    const Layers acoustic{water(0),water(0)};
    const std::vector<double> h(2,node_depth/2);
    Solver node({acoustic,h,hs},w,solid);
    const auto mode=node.local(4.19,4.2);
    check(mode.c,dry,"Pressure node");
    require(!mode.field.response && !mode.field.dc_dgs && std::abs(state(mode.field,1,0))<1.e-12,
            "Incorrect node state");
    const Layers seam{water(w*dry)};
    reject(sc::Reason::Ambiguous,[&]{Solver({seam,depth,hs},w,solid).local(4.19,4.2);});
}

// Use the first-order traction rows to check the derivative used by
// Hermite counting at both ends of a finite step.
static void hermite(const Stack& m,const VtiBedCase& b) {
    if (!b.layers) return;
    const VtiCowlingSolid solid(b.g);
    const auto& p=m.layers.back();
    const auto a=solid.state_generator(p,b.omega,b.k);
    const auto reduced=solid.generator(p,b.omega,b.k);
    const auto initial=solid.initial(m.hs,b.omega,b.k);
    const Basis basis=lift(solid.impedance(m.hs,b.omega,b.k));
    auto endpoint=[&](const Basis& q,double derivative) {
        const Basis dq=a*q;
        const double expected=dq(1,0)*q(3,1)+q(1,0)*dq(3,1)-dq(1,1)*q(3,0)-q(1,1)*dq(3,0);
        check(derivative,expected,"Hermite traction derivative");
    };
    endpoint(basis,reduced.row(I24).dot(initial));
    for (int mesh : {1,2}) {
        double dz=m.h.back()/solid.substeps(p,b.omega,b.k,m.h.back(),mesh);
        const WaveVariables<double> v{b.omega,b.k,dz};
        endpoint(solid.state(p,v)*basis,(reduced*solid.reduced(p,v)).row(I24).dot(initial));
    }
}

static void thick(const Material& hs,const VtiBedCase& b) {
    // Moving a fictitious interface through a homogeneous halfspace
    // preserves its independent unit-pressure quadrature.
    const Layers layers{hs};
    const std::vector<double> h{1000/b.k};
    const Stack m(layers,h,hs);
    for (int mesh : {1,2}) {
        auto trace=VtiCowlingSolid(b.g).trace_at_k(m,b.omega,b.k,true,mesh);
        auto e=cowling::reconstruct(m,trace,{-1/trace.plane.bed()[1]},false).total;
        check(std::scalbn(e.i1,e.exponent),b.i1,"Thick kinetic integral");
        check(std::scalbn(e.i2,e.exponent),b.i2,"Thick potential integral");
        check(std::scalbn(e.i3,e.exponent),b.i3,"Thick flux");
        check(std::scalbn(e.wr,e.exponent),b.wr,"Thick gravity integral");
    }
}

template<class F>
static void invalid(F operation) {
    try {operation();}
    catch (const std::invalid_argument&) {return;}
    throw std::runtime_error("Invalid VTI input accepted");
}

template<class Solver,class IsotropicSolver>
static void reference() {
    static_assert(std::size(beds)==std::size(modes));
    for (size_t i=0;i<std::size(modes);++i) {
        const auto& r=modes[i];
        const auto& b=beds[i];
        check(b.omega/b.k,r.c,"Reference pairing");
        Layers layers{water(r.gw)};
        std::vector<double> h{r.depth};
        for (int j=0;j<b.layers;++j) {
            layers.push_back(rock(b.stack[j]));
            h.push_back(b.stack[j][6]);
        }
        const auto hs=rock(b.stack[b.layers]);
        const Stack m(layers,h,hs);
        Solver solver(m,b.omega,VtiCowlingSolid(b.g));
        inventory(m,r.name,solver,b);
        hermite(m,b);
        if (!b.layers) thick(hs,b);
        if (std::string(r.name)=="bare_horizontal") boundaries<Solver>(hs);
        auto local=solver.local(r.lo,r.hi);
        require(local.origin==sc::Origin::Local && !local.loading,"Local identity");
        compare(m,local,b,r);
        if (std::string(r.name)=="crust_iso") {
            IsotropicSolver isotropic(m,b.omega,CowlingSolid(b.g));
            const auto iso=isotropic.local(r.lo,r.hi);
            check(local.c,iso.c,"Isotropic limit speed");
            check(local.field.group_velocity,iso.field.group_velocity,"Isotropic limit group speed");
            require(local.forward_order()==iso.forward_order(),"Isotropic limit count");
            const auto external=isotropic.external_gravity();
            check(external.c,solver.external_gravity().c,"Isotropic external speed");
            require(external.forward_order()==0 && external.loading==1,"Isotropic external identity");
        }
        if (std::string(r.name)=="stack") {
            // A short-period overtone with an isotropic halfspace. The
            // analytic and QR residual minima differ by several ulps.
            const auto base=createIsotropicParameters(4.5,8.,3.3);
            const Stack stack(layers,h,base);
            const double w=2*M_PI/5;
            const auto mode=Solver(stack,w,VtiCowlingSolid(g)).local(2.025,2.05);
            check(mode.c,2.0442855778216567,"Short-period overtone");
            require(mode.residual<=1.e-12 && mode.forward_order()==5,"Overtone crossing");
            if constexpr (std::is_same_v<Solver,sc::WholeLayerVtiSolver>) {
                const sc::Ocean ocean(stack,w);
                const sc::Wave wave(ocean,mode.c);
                const auto y=whole_layer::propagate(stack,w,wave.k,g).direction;
                require(std::abs(wave.secular(ocean,Vec(y[I14],y[I24],0,0)))<=1.e-12,
                        "Analytic overtone residual");
            }
        }
        if (!r.gw) invalid([&]{solver.external_gravity();});
        if (!b.g && !r.gw) elastic(m,r,local);
        if (r.gw && b.g && r.c<r.gw/b.omega) {
            auto loaded=solver.external_gravity();
            require(loaded.origin==sc::Origin::ExternalGravity && loaded.loading==1 &&
                    loaded.forward_order()==0,"External identity");
            compare(m,loaded,b,r);
        }
    }
}

static void precision_hold() {
    // Artificial VTI layer with Vs = 1 m/s. Cancellation in the whole-layer
    // action must stop both searches even when a QR solution is available.
    auto soft=createIsotropicParameters(.001,1.6,1.9);
    soft.c11*=1.08;
    soft.c13*=.96;
    soft.c66*=1.06;
    const Layers layers{water(.013823),soft};
    const std::vector<double> h{.0119764,1.};
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    sc::WholeLayerVtiSolver solver({layers,h,hs},2*M_PI/5,VtiCowlingSolid(.00285));
    reject(sc::Reason::Precision,[&]{solver.local(.0099999,.0100001);});
    reject(sc::Reason::Precision,[&]{solver.external_gravity();});
}

static void conjugate() {
    const double p[]={7,4,0,4,1,3};
    const auto hs=rock(p);
    const double w=2*M_PI/100;
    const Layers ocean{water(g)};
    const std::vector<double> h{3};
    const Stack m(ocean,h,hs);
    invalid([&]{sc::Solver(m,w,CowlingSolid(0));});
    // The rigid-bed gravity wave is faster than this soft solid's cutoff.
    auto soft=hs;
    soft.c11*=.01; soft.c33*=.01; soft.c44*=.01; soft.c66*=.01;
    reject(sc::Reason::Untrapped,[&]{
        sc::VtiSolver({ocean,h,soft},w,VtiCowlingSolid(0)).external_gravity();
    });
    for (auto bad : {0,1,2}) {
        auto layer=hs;
        if (bad==0) layer.c13=5;
        if (bad==1) layer.gravity=g;
        if (bad==2) layer.c11=std::numeric_limits<double>::infinity();
        const Layers ls{ocean[0],layer};
        const std::vector<double> heights{3,1};
        invalid([&]{sc::VtiSolver({ocean,h,layer},w,VtiCowlingSolid(0));});
        invalid([&]{sc::VtiSolver({ls,heights,hs},w,VtiCowlingSolid(0));});
    }
    const Layers buried{ocean[0],hs,ocean[0]};
    const std::vector<double> depths{3,1,1};
    invalid([&]{sc::VtiSolver({buried,depths,hs},w,VtiCowlingSolid(0));});
    for (const auto& r : oblique) {
        const VtiCowlingSolid solid(r.gs);
        sc::VtiSolver solver(m,w,solid);
        // Here the discriminant divided by k^4 is
        // (768+576*(gs/w)^2)*c^2 - 1008.
        const double end=solid.speed_limit(hs,VtiCowlingSolid::Fixed::Frequency,w);
        check(end,std::sqrt(1008/(768+576*std::pow(r.gs/w,2))),"Oblique cutoff");
        reject(sc::Reason::Untrapped,[&]{solver.local(end,1.15);});
        reject(sc::Reason::Untrapped,[&]{solver.local(end*.99,1.15);});
        const auto mode=solver.local(.8,end*(1-std::sqrt(eps)));
        require(solid.spectrum(hs,w,w/mode.c)==vti_cowling::Spectrum::Conjugate &&
                mode.forward_order()==1 && mode.residual<=1.e-12,"Conjugate mode");
        check(mode.c,r.c,"Conjugate speed");
        check(mode.field.group_velocity,r.u,"Conjugate group speed");
        check(mode.field.dc_dgs.value(),r.dc,"Conjugate gravity derivative");
        const auto& e=mode.field.total;
        check(std::scalbn(e.i1,e.exponent),r.i1,"Conjugate kinetic integral");
        check(std::scalbn(e.i2,e.exponent),r.i2,"Conjugate potential integral");
        check(std::scalbn(e.i3,e.exponent),r.i3,"Conjugate flux");
        check(std::scalbn(e.wr,e.exponent),r.wr,"Conjugate cross integral");
    }
}

int main() {
    conjugate();
    reference<sc::VtiSolver,sc::Solver>();
    reference<sc::WholeLayerVtiSolver,sc::WholeLayerSolver>();
    precision_hold();
    stability();
    std::cout<<"Maximum regular relative speed error "<<max_speed<<'\n'
             <<"Maximum regular relative group velocity error "<<max_group<<'\n'
             <<"Maximum normalized residual "<<max_residual<<'\n';
}
