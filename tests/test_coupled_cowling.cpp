#include "../src/validation/psv/coupled/solid_cowling.hpp"
#include "fixtures/solid_cowling_modes.hpp"

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;

constexpr double g=.00980665;
const auto hs=createIsotropicParameters(4.5,8.,3.3);

static Material water(double gw) {
    auto fluid=createIsotropicParameters(0.,1.5,1.03);
    fluid.gravity=gw;
    return fluid;
}

static void require(bool value,const char* reason) {
    if (!value) throw std::runtime_error(reason);
}

static void check(double value,double target,const char* name,double tol=1.e-9) {
    if (!(std::abs(value-target)<=tol*std::abs(target))) {
        std::cerr<<std::setprecision(17)<<name<<" got "<<value<<", expected "<<target<<'\n';
        throw std::runtime_error(name);
    }
}

template<class Mode>
static void check_field(const sc::Field& f,const Mode& r,int layers=1) {
    require(f.response && f.dc_dgs,"Missing regular observables");
    const auto p=f.bed_pressure;
    check(f.response->ratio,r.ratio,"D/P");
    check(f.response->slope,r.slope,"Load slope");
    check(f.response->eta,-2*M_PI/(r.period*r.c)*r.ratio,"Normalized compliance");
    check(f.group_velocity,r.u,"Signed group velocity");
    check(*f.dc_dgs,r.dc,"Integrated gravity sensitivity");
    check(f.total.normalized(f.total.i1,p),r.i1,"I1");
    check(f.total.normalized(f.total.i2,p),r.i2,"I2");
    check(f.total.normalized(f.total.i3,p),r.i3,"I3");
    check(f.solid.normalized(f.solid.wr,p),r.wr,"Solid cross moment");
    check(f.tail.normalized(f.tail.wr,p),r.tail,"Halfspace cross moment");
    check(f.total.i2/f.total.i1,std::pow(2*M_PI/r.period,2),"Stationary energy");
    require(f.points.size()==size_t(3+2*layers),"Missing interface states");
    auto state=[&](int i,int j) {
        return std::scalbn(f.points[i].y[j],f.points[i].exponent);
    };
    check(state(0,0),1.,"Surface normalization");
    check(state(0,1),0.,"Surface traction");
    for (int j : {0,1}) check(state(1,j),state(2,j),"Bed condition");
    require(std::abs(state(2,3))<1.e-12,"Free shear at the bed");
    for (int i=3;i<3+2*layers;i+=2) {
        require(f.points[i].depth==f.points[i+1].depth,"Inconsistent interface depths");
        for (int j=0;j<4;++j) check(state(i,j),state(i+1,j),"Welded interface");
    }
}

static void check_heterogeneous_stack() {
    Layers layers{water(g)};
    std::vector<double> h{3.};
    for (const auto& [vs,vp,rho,height] : heterogeneous_layers) {
        layers.push_back(createIsotropicParameters(vs,vp,rho));
        h.push_back(height);
    }
    for (const auto& r : stack_modes) {
        sc::Solver solver({layers,h,hs},2*M_PI/r.period,CowlingSolid(r.gs));
        const auto local=solver.local(.136,.137);
        const auto external=solver.external_gravity();
        for (const auto* mode : {&local,&external}) {
            check(mode->c,r.c,"Heterogeneous stack velocity");
            require(mode->forward_order()==0 && mode->residual<=1.e-12 &&
                    mode->evaluations<=4096,"Heterogeneous stack root");
            check_field(mode->field,r,3);
        }
    }
}

static void check_reference(const ReferenceMode& r) {
    const Layers layers{water(r.gw),createIsotropicParameters(r.vs,r.vp,r.rho)};
    const std::vector<double> h{r.water,r.height};
    const Stack m(layers,h,hs);
    const CowlingSolid solid(r.gs);
    const sc::Ocean o(m,2*M_PI/r.period);
    const sc::Wave v(o,r.c);
    double p=0;
    for (int n : {1,2}) {
        const auto trace=solid.trace_at_k(m,o.w,v.k,true,n);
        if (n==1) p=cowling::pressure(trace.plane);
        const double residual=v.secular(o,trace.plane.bed());
        require(std::abs(residual)<1.e-12,"Reference secular residual");
        check_field(sc::field(m,o,v,trace,p),r);
    }
    sc::Solver solver(m,o.w,solid);
    auto mode=solver.local(.999*r.c,1.001*r.c);
    check(mode.c,r.c,"Local phase velocity");
    check_field(mode.field,r);
    const int order=r.gw>0 && r.c>o.critical ? 1 : 0;
    require(mode.lower.order==order+(r.u<0) && mode.upper.order==order+(r.u>0),
            "Signed off-root counts");
    require(bool(mode.forward_order())==(r.u>0),"Descending order");
    if (r.gw>0 && r.c<o.critical && (r.period==100 || r.c>.07)) {
        const auto external=solver.external_gravity();
        require(external.origin==sc::Origin::ExternalGravity && external.loading==1. &&
                external.evaluations>0 && external.evaluations<=4096,"Loading diagnostics");
        check(external.c,r.c,"Loaded phase velocity");
        check_field(external.field,r);
    }
}

template<class Operation>
static void reject(sc::Reason reason,Operation run) {
    try {
        run();
    } catch (const sc::Failure& e) {
        if (e.reason!=reason) throw;
        return;
    }
    throw std::runtime_error("Expected Cowling solve failure");
}

static void check_counts() {
    const Layers layers{water(g),createIsotropicParameters(.05,1.6,1.9)};
    const std::vector<double> h{1.,3.};
    const Stack m(layers,h,hs);
    const double w=2*M_PI/500;
    for (double gs : {0.,g/100}) {
        sc::Solver solver(m,w,CowlingSolid(gs));
        // The three roots have a net count jump of one.
        reject(sc::Reason::Ambiguous,[&] {solver.local(.01,.08);});
    }
    sc::Solver solver(m,w,CowlingSolid(g));
    reject(sc::Reason::Untrapped,[&]{solver.local(4.48,4.49);});
    sc::Solver limited(m,w,CowlingSolid(g),1);
    reject(sc::Reason::Budget,[&]{limited.local(.087,.088);});
    // The interval straddles the double root at the frequency maximum.
    sc::Solver fold(m,2*M_PI/466.644090166577,CowlingSolid(0));
    reject(sc::Reason::Ambiguous,[&]{fold.local(.054,.056);});
    // At a dry halfspace zero, a thin cover selects the interior
    // limit. The crossing and the halfspace seed must change together.
    const double omega=2*M_PI/100;
    const Layers bare{water(g)};
    const std::vector<double> ocean{3.};
    for (int j : {-3,0,3}) {
        const double k=omega/(4.15131671431268+j*0x1p-50);
        const auto count=sc::solid_count({bare,ocean,hs},CowlingSolid(g),omega,k,1);
        require(count.order==0,"Bare dry zero must use the lower count");
    }
    for (const auto& [vs,vp,expected] : std::vector<std::array<double,3>>{
            {3.2,5.8,1.},{5.5,9.5,0.}}) {
        const Layers cover{createIsotropicParameters(vs,vp,3.3)};
        const std::vector<double> thickness{.01};
        for (double side : {1.-1.e-8,1.,1.+1.e-8}) {
            const double k=omega/(4.15131671431268*side);
            const auto count=sc::solid_count({cover,thickness,hs},CowlingSolid(g),omega,k,1);
            require(count.order==expected,"Unbalanced initial boundary crossing");
        }
        // Common binary scaling preserves the halfspace zero. At low k,
        // a roundoff-sized Y24/dY24 can exceed the depth deduplication band.
        const double scale=0x1p-20;
        for (int j=-5;j<=5;++j) {
            const double k=scale*omega/(4.15131671431268+j*0x1p-50);
            for (int mesh : {1,2}) {
                const auto count=sc::solid_count({cover,thickness,hs},CowlingSolid(g*scale),
                                                 omega*scale,k,mesh);
                require(count.order==expected,"Repeated halfspace boundary crossing at low k");
            }
        }
    }
}

static void check_pressure_node() {
    // Match the dry halfspace root and the first acoustic half-wavelength.
    // B21 and the bed pressure both vanish at this regular coupled root.
    const Layers layers{water(0)};
    const std::vector<double> h{80.434340099127};
    const Stack m(layers,h,hs);
    sc::Solver solver(m,2*M_PI/100,CowlingSolid(g));
    const auto mode=solver.local(4.15,4.16);
    check(mode.c,4.15131671431268,"Pressure node velocity");
    require(!mode.field.response && !mode.field.dc_dgs &&
            mode.field.group_velocity>0,"Invalid pressure response");
    require(mode.jump()==1,"Pressure node count");
    // Tune the dry halfspace speed to the compressible rigid-bed root.
    // The external loading path has no unique starting state here.
    const auto soft=createIsotropicParameters(.14871637116710032,.26438465985262277,3.3);
    const Layers ocean{water(g)};
    const std::vector<double> depths{3.};
    sc::Solver coincident({ocean,depths,soft},2*M_PI/100,CowlingSolid(0));
    reject(sc::Reason::PressureNode,[&] {coincident.external_gravity();});
    // The dry pole is exactly at the speed used to split the bracket.
    // The logarithmic endpoint has no resolved pressure orientation.
    const double dry=4.15131671431268, w=2*M_PI/100;
    const Layers critical{water(dry*w)};
    sc::Solver seam({critical,depths,hs},w,CowlingSolid(g));
    reject(sc::Reason::Ambiguous,[&]{seam.local(4.15,4.16);});
}

static void check_loading() {
    const Layers layers{water(g),createIsotropicParameters(.05,1.6,1.9)};
    for (const auto& [solid,water_depth,period,gs] : std::vector<std::array<double,4>>{
         {3.12,1.,500.,0.},{3.,3.,300.,0.},{5.,3.,500.,0.},{5.,6.,500.,0.},{3.,3.,300.,g/100}}) {
        const std::vector<double> h{water_depth,solid};
        sc::Solver solver({layers,h,hs},2*M_PI/period,CowlingSolid(gs));
        try {
            solver.external_gravity();
            throw std::runtime_error("Loading jumped past a fold");
        } catch (const sc::Failure& e) {
            if (e.reason!=sc::Reason::Fold) throw;
            if (gs>0) {
                // The independent maximum should lie within the first
                // unresolved load step above the last accepted point.
                const double remaining=.820340384002333-e.loading;
                require(remaining>=0 && remaining<=std::ldexp(1.,-12),"Wrong loading fold");
            }
        }
    }
    const std::vector<double> h{1.,3.116};
    sc::Solver solver({layers,h,hs},2*M_PI/500,CowlingSolid(0));
    const auto near=solver.external_gravity();
    check(near.c,.0579290371415758,"Loaded root near a fold");
    // The first bed can skip two poles without a change of orientation.
    // The second has a large transition in x between adjacent loads.
    for (const auto& [vs,height,period,gs,expected] : std::vector<std::array<double,5>>{
         {.05,5.2,35.,0.,.0543358336426186},{.05,5.2,35.,g/100,.0543401537720676},
         {.035,.4,20.,0.,.0292320382953763},{.035,.4,20.,g/100,.0292959258042815}}) {
        const Layers stack{water(g),createIsotropicParameters(vs,1.6,1.7)};
        const std::vector<double> thickness{3.,height};
        sc::Solver loaded({stack,thickness,hs},2*M_PI/period,CowlingSolid(gs));
        const auto root=loaded.external_gravity();
        check(root.c,expected,"Dry pole interval");
        require(root.forward_order()==(vs==.05 ? 2 : 0),"Wrong dry interval");
    }
}

static void check_deep() {
    const Layers layers{water(g)};
    const std::vector<double> h{3.};
    const Stack m(layers,h,hs);
    const double w=2*M_PI/5;
    for (double gs : {0.,g}) {
        sc::Solver solver(m,w,CowlingSolid(gs));
        const auto mode=solver.external_gravity();
        require(mode.c==g/w && mode.log_t && std::exp(*mode.log_t)==0,"Deep-water coordinate");
        check(*mode.log_t,-964.776457051411,"Deep log_t",1.e-12);
        require(mode.lower.order==0 && mode.jump()==1,"Deep signed count");
        const auto local=solver.local(-965.,-964.,sc::Coordinate::LogT);
        check(local.log_t.value(),*mode.log_t,"Deep local solve",1.e-12);
        const auto crossing=solver.local(.007,.0085);
        check(crossing.log_t.value(),*mode.log_t,"Deep critical crossing",1.e-12);
        check(mode.field.group_velocity,g/(2*w),"Deep-water group velocity");
        require(mode.field.solid.i1>0 && mode.field.solid.exponent < -1074,
                "Lost the solid deep-water integral");
    }
}

static void check_splits() {
    const auto layer=createIsotropicParameters(3.2,5.8,2.7);
    const Layers split{water(g),water(g),layer,layer,layer};
    const std::vector<double> h{1.,2.,.001,10.,9.999};
    const double w=2*M_PI/100;
    sc::Solver solver({split,h,hs},w,CowlingSolid(g));
    const auto mode=solver.external_gravity();
    const auto& r=reference_modes[8];
    check(mode.c,r.c,"Split external velocity");
    check(mode.field.group_velocity,r.u,"Split group velocity");
    check(mode.field.dc_dgs.value(),r.dc,"Split gravity derivative");
    require(mode.forward_order()==0 && mode.field.points.size()==11,"Split interfaces");
    // Add a homogeneous extension with kH=1000 to a loaded halfspace.
    const Layers bare{water(g)}, long_stack{water(g),hs};
    const std::vector<double> ocean{3.};
    const auto base=sc::Solver({bare,ocean,hs},w,CowlingSolid(g)).external_gravity();
    for (double height : {1.e-8,1000*base.c/w}) {
        const std::vector<double> heights{3.,height};
        const auto extended=sc::Solver({long_stack,heights,hs},w,CowlingSolid(g)).local(
            base.c*.999,base.c*1.001);
        check(extended.c,base.c,"Homogeneous extension velocity");
        check(extended.field.response.value().ratio,base.field.response.value().ratio,"Extension D/P");
        check(extended.field.dc_dgs.value(),base.field.dc_dgs.value(),"Complete gravity integral");
        if (height>1) require(extended.field.tail.i1>0 && extended.field.tail.exponent<-1074,
                              "Lost the scaled tail of a thick stack");
    }
}

static void check_water_regimes() {
    const Layers layers{water(g),createIsotropicParameters(3.2,5.8,2.7)};
    const std::vector<double> h{3.,20.};
    const Stack m(layers,h,hs);
    sc::Solver solver(m,2*M_PI/10,CowlingSolid(g));
    const auto mode=solver.local(2.79,2.81);
    check(mode.c,2.80075824023846,"Oscillatory water");
    check(mode.field.group_velocity,2.09923022372201,"Oscillatory group velocity");
    const double w=2*M_PI/100;
    const Layers bare{water(g)};
    const std::vector<double> thin{1.e-4};
    const auto shallow=sc::Solver({bare,thin,hs},w,CowlingSolid(g)).external_gravity();
    check(shallow.c,.000990277733454047,"Shallow phase velocity");
    check(shallow.field.group_velocity,.000990265307846647,"Shallow group velocity");
    // At c=g/omega the traction equation decouples. With regular bed
    // pressure there is no additional crossing on either side.
    const sc::Ocean critical(m,w);
    // A supercritical wave can still be evanescent in the water.
    const sc::Ocean slow(m,g/2);
    const sc::Wave fast(slow,2.2);
    const double nu=std::sqrt(fast.n2);
    require(fast.t<0 && fast.n2>0 && fast.row22_scale>std::abs(fast.row[1]),
            "Lost the uncancelled scale above the critical speed");
    check(fast.row[1],nu/std::tanh(nu*slow.h)-fast.a,"Supercritical water traction");
    for (double gs : {0.,g}) {
        const auto solid=CowlingSolid(gs);
        for (double factor : {.99999,1.,1.00001}) {
            const sc::Wave v(critical,critical.critical*factor);
            auto count=sc::solid_count(m,solid,w,v.k,1);
            const auto bed=solid.trace_at_k(m,w,v.k,false).plane.bed();
            sc::add_water(count,critical,v,bed,v.secular(critical,bed));
            require(count.order==1 && count.fluid==0,"Spurious critical-speed crossing");
        }
    }
    // At acoustic cutoff the two vertical shapes are constant and linear.
    const Layers fluid{water(0)};
    const std::vector<double> depths{3.};
    const sc::Ocean o({fluid,depths,hs},1.5);
    for (double c : {std::nextafter(1.5,0.),1.5,std::nextafter(1.5,2.)}) {
        const sc::Wave v(o,c);
        const Vec bed(1,o.rw2*o.h,0,0);
        const sc::WaterField trace(o,v,bed,{1.});
        const auto e=trace.energy(o,v,fluid.front());
        check(e.i1,o.h*fluid.front().rho*(1+o.h*o.h/3),"Water cutoff inertia");
        check(e.i2,e.i3,"Water cutoff potential");
    }
}

static void check_off_root_load() {
    // Derivatives from direct fixed-frequency differencing by mp.diff at
    // 75 digits. The signed solid contribution need not be positive.
    for (const auto& [vs,vp,rho,height,period,c,slope] : std::vector<std::array<double,7>>{
            {3.2,5.8,2.7,20.,100.,4.05,30551.4979426281},
            {.3,2.,1.9,3.,100.,.13652,-6.19649115049324},
            {.05,1.6,1.9,3.,500.,.083,-211.324060624391}}) {
        const Layers layers{createIsotropicParameters(vs,vp,rho)};
        const std::vector<double> h{height};
        const Stack m(layers,h,hs);
        const double w=2*M_PI/period;
        const auto trace=CowlingSolid(g).trace_at_k(m,w,w/c);
        const auto field=cowling::reconstruct(m,trace,{1.},false);
        check(cowling::slope(field.total,w,c,{-trace.plane.bed()[1]}),slope,"Off-root slope");
    }
}

template<class Operation>
static void invalid(Operation run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Accepted unsupported Cowling input");
}

static void check_invalid() {
    const double w=2*M_PI/100;
    const auto layer=createIsotropicParameters(3.2,5.8,2.7);
    auto trial=[&](Layers layers,std::vector<double> h) {
        sc::Solver solver({layers,h,hs},w,CowlingSolid(g));
        solver.external_gravity();
    };
    const Layers acoustic{water(0)};
    const std::vector<double> depth{3.};
    const Stack m(acoustic,depth,hs);
    sc::Solver solver(m,w,CowlingSolid(0));
    for (double bad : {-1.,std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity()})
        invalid([&]{CowlingSolid{bad};});
    invalid([&]{CowlingSolid(g).substeps(layer,w,-.01,1.,1);});
    for (double freq : {0x1p-600,0x1p600}) {
        sc::Solver extreme(m,freq,CowlingSolid(g));
        reject(sc::Reason::Numerical,[&]{extreme.local(1.,1.1);});
    }
    invalid([&]{solver.local(1.,1.);});
    invalid([&]{solver.local(.1,std::numeric_limits<double>::infinity());});
    invalid([&]{solver.local(-1.,1.,sc::Coordinate::LogT);});
    for (int limit : {0,4097})
        invalid([&]{sc::Solver(m,w,CowlingSolid(g),limit);});
    invalid([&]{trial({layer},{3.});});
    invalid([&]{trial({water(0)},{3.});});
    invalid([&]{trial({water(-g)},{3.});});
    invalid([&]{trial({water(g),water(0)},{1.,2.});});
    invalid([&]{trial({water(g),layer,water(g)},{1.,1.,1.});});
    invalid([&]{trial({water(g)},{0.});});
    auto f=water(g);
    f.gravity_surface_scale=1.;
    invalid([&]{trial({f},{3.});});
    auto p=layer;
    p.c11*=1.1;
    invalid([&]{trial({water(g),p},{3.,20.});});
    p=layer;
    p.gravity=g;
    invalid([&]{trial({water(g),p},{3.,20.});});
    p=layer;
    p.c13=std::numeric_limits<double>::quiet_NaN();
    invalid([&]{trial({water(g),p},{3.,20.});});
}

static void check_narrow_fold() {
    const Layers layers{water(g),createIsotropicParameters(.05,1.6,1.9)};
    const std::vector<double> h{2.5,3.};
    sc::Solver solver({layers,h,hs},2*M_PI/300,CowlingSolid(.11*g));
    try {
        solver.external_gravity();
        throw std::runtime_error("Skipped the narrow pair of loading turns");
    } catch (const sc::Failure& e) {
        const double gap=.943771432488378-e.loading;
        require(e.reason==sc::Reason::Fold && gap>=0 && gap<=std::ldexp(1.,-12),
                "Did not stop at the first loading maximum");
    }
    const auto local=solver.local(.026,.027);
    check(local.c,.026120459243055,"Disconnected local root");
    require(local.origin==sc::Origin::Local && !local.loading,"Misidentified disconnected root");
}

static void check_fold_before_pole() {
    // This path turns back towards zero load and reaches a dry pole
    // before the next target. The fold is the first obstruction.
    const Layers layers{water(g),createIsotropicParameters(.05,1.6,1.9)};
    const std::vector<double> h{3.,3.575};
    sc::Solver solver({layers,h,hs},2*M_PI/100,CowlingSolid(g));
    try {
        solver.external_gravity();
        throw std::runtime_error("Crossed a dry pole after a loading maximum");
    } catch (const sc::Failure& e) {
        const double gap=.007469613295618795-e.loading;
        require(e.reason==sc::Reason::Fold && gap>=0 && gap<=std::ldexp(1.,-12),
                "Did not resolve the loading maximum before the pole");
    }
}

static void check_reverse_loading() {
    const Layers layers{water(g)};
    const std::vector<double> h{3.};
    const auto soft=createIsotropicParameters(.145,.145*8/4.5,3.3);
    const auto root=sc::Solver({layers,h,soft},2*M_PI/100,CowlingSolid(0)).external_gravity();
    check(root.c,.14384549566693655,"Increasing-speed loading");
    require(root.field.response && root.field.response->ratio>0,"Wrong loading direction");
}

static void check_close_pair() {
    const Layers layers{water(g),createIsotropicParameters(.05,1.6,1.9)};
    const std::vector<double> h{1.,3.};
    sc::Solver solver({layers,h,hs},2*M_PI/466.65,CowlingSolid(0));
    reject(sc::Reason::Ambiguous,[&]{solver.local(.01,.08);});
    for (const auto& [lo,hi,c,jump] : std::vector<std::array<double,4>>{
         {.01,.03,.0132131163621474,1},{.05,.0548,.0545638941319905,-1},
         {.0548,.06,.0550419826147889,1}}) {
        const auto result=solver.local(lo,hi);
        check(result.c,c,"Root beside a frequency maximum");
        require(result.jump()==jump && bool(result.forward_order())==(jump>0),
                "Wrong signed jump near the close pair");
    }
}

static void check_split_node() {
    const Layers bare{water(0)}, split{water(0),hs};
    const std::vector<double> water_depth{80.434340099127};
    const double w=2*M_PI/100;
    const auto base=sc::Solver({bare,water_depth,hs},w,CowlingSolid(g)).local(4.15,4.16);
    for (double height : {1.,300.}) {
        const std::vector<double> h{water_depth[0],height};
        const auto root=sc::Solver({split,h,hs},w,CowlingSolid(g)).local(4.15,4.16);
        check(root.c,base.c,"Pressure node after splitting the halfspace");
        check(root.field.group_velocity,base.field.group_velocity,"Split node group speed");
        require(root.lower.order==base.lower.order && root.upper.order==base.upper.order &&
                !root.field.response && !root.field.dc_dgs,"Split node response or order");
        for (int i : {0,1,2}) {
            const auto& a=base.field.points[i];
            const auto& b=root.field.points[i];
            require(a.depth==b.depth && a.y.isApprox(b.y*std::scalbn(1.,b.exponent-a.exponent),1.e-9),
                    "Split pressure node state");
        }
    }
}

static void check_dry_scan_point() {
    // The centre of the local scan is a dry pole, but the ocean moves
    // the coupled root. Splitting the bed must not change the solution.
    const Layers bare{water(0)}, split{water(0),hs};
    const double w=2*M_PI/100, dry=4.15131671431268;
    for (double height : {80.43,80.44}) {
        const std::vector<double> water_depth{height}, h{height,1.};
        const auto base=sc::Solver({bare,water_depth,hs},w,CowlingSolid(g)).local(dry-.005,dry+.005);
        const auto mode=sc::Solver({split,h,hs},w,CowlingSolid(g)).local(dry-.005,dry+.005);
        check(mode.c,base.c,"Split bed with a dry pole in the scan");
        require(mode.forward_order()==base.forward_order(),"Order across a dry pole");
    }
}

static void check_water_counts() {
    const Layers layers{water(g)};
    const std::vector<double> h{30.};
    const Stack m(layers,h,hs);
    const sc::Ocean o(m,2*M_PI/10);
    const sc::Wave v(o,2.8);
    // The solid parity determines the one-sided limit even for zero stress.
    for (int parity : {0,1}) for (double u : {-1.,1.}) {
        for (double stress : {0.,-0.,std::numeric_limits<double>::denorm_min(),1.e-20}) {
            sc::Count count;
            count.order=parity;
            const Vec bed(u,parity ? -stress : stress,0,0);
            sc::add_water(count,o,v,bed,v.secular(o,bed));
            const int expected=3+int((u>0)==(parity==0));
            require(count.fluid==expected && count.order==parity+expected+1,
                    "Inconsistent one-sided count at zero bed stress");
        }
    }
    sc::Solver solver(m,o.w,CowlingSolid(g));
    int order=1;
    for (double c : {1.5068111773135808,1.6122694715488406,1.910647910508215,3.01136641065903}) {
        const auto mode=solver.local(.999*c,1.001*c);
        check(mode.c,c,"Acoustic overtone");
        require(mode.forward_order()==order && mode.upper.order==order+1,
                "Nonconsecutive acoustic overtones");
        ++order;
    }
}

static void check_critical_bracket() {
    const Layers layers{water(g)};
    const std::vector<double> h{3.};
    const Stack m(layers,h,hs);
    for (double gs : {0.,g}) {
        for (double period : {10.,20.,50.,100.,300.}) {
            const double w=2*M_PI/period;
            sc::Solver solver(m,w,CowlingSolid(gs));
            const auto external=solver.external_gravity();
            require(external.log_t && external.residual<=1.e-12 && external.forward_order()==0,
                    "Lost standard ocean mode");
            if (period==10.) {
                const double target=gs==0 ? -240.15428683522446 : -240.15428683523176;
                for (auto result : {external,solver.local(.014,.017),solver.local(.014,g/w),
                                    solver.local(-241.,-240.,sc::Coordinate::LogT)}) {
                    require(result.log_t && std::abs(*result.log_t-target)<=1.e-12 &&
                            result.residual<=1.e-12,"Unresolved 10 s coordinate");
                    check(result.field.group_velocity,g/(2*w),"10 s group velocity");
                    const auto& bed=result.field.points.at(2);
                    check(std::scalbn(bed.y[0],bed.exponent),
                          gs==0 ? -1.94957342176e-58 : -1.94957083333e-58,"Deep bed displacement");
                }
                reject(sc::Reason::Ambiguous,[&]{solver.local(g/w,.017);});
            }
        }
    }
}

static void check_diagnostics() {
    const Layers layers{water(g)};
    const std::vector<double> h{3.}, huge{1.e12};
    const double w=2*M_PI/10;
    sc::Solver excessive({layers,huge,hs},w,CowlingSolid(g));
    reject(sc::Reason::Numerical,[&]{excessive.local(2.79,2.81);});
    sc::Solver limited({layers,h,hs},w,CowlingSolid(g),2);
    reject(sc::Reason::Budget,[&]{limited.external_gravity();});
    reject(sc::Reason::Budget,[&]{limited.local(.014,.017);});
    // At very short periods even adjacent log coordinates may be too far apart.
    sc::Solver short_period({layers,h,hs},2*M_PI/.1,CowlingSolid(g));
    try {
        const auto root=short_period.external_gravity();
        require(root.residual<=1.e-12,"Invalid short-period residual");
    } catch (const sc::Failure& e) {
        require(e.reason==sc::Reason::Numerical && e.evaluations>0 && e.loading>=0 && e.loading<=1,
                "Wrong diagnosis of coordinate exhaustion");
    }
}

static void check_scaled_zero() {
    const sc::Integrals tiny{1,2,-3,4,-1200};
    for (bool reverse : {false,true}) {
        sc::Integrals a=reverse ? sc::Integrals{} : tiny;
        a.add(reverse ? tiny : sc::Integrals{});
        require(a.exponent==tiny.exponent && a.i1==1 && a.i2==2 && a.i3==-3 && a.wr==4,
                "Adding zero erased scaled solid energy");
    }
    sc::Integrals moment{0,3,0,0};
    moment.add({1,2,0,0});
    require(moment.i2==5,"Discarded a nonempty integral");
}

static void check_scaled_states() {
    const Layers layers{water(g)};
    const std::vector<double> h{3.};
    const Stack m(layers,h,hs);
    const sc::Ocean o(m,2*M_PI/100);
    const sc::Wave v(o,.14);
    const Vec bed(1.,.001,0,0);
    const auto trace=CowlingSolid(g).trace_at_k(m,o.w,v.k);
    const auto solid=cowling::reconstruct(m,trace,{1.},false).total;
    const auto water_energy=sc::WaterField(o,v,bed,{1.}).energy(o,v,layers[0]);
    for (int p : {-600,600}) {
        // Only the arbitrary normalization changes. Squaring the raw
        // coefficient can exceed the range of binary64 in either direction.
        const double scale=std::scalbn(1.,p);
        const sc::Integrals energy{1,2,3,4,2*p};
        check(energy.normalized(energy.i1,{scale}),1.,"Pressure normalization");
        const auto wave=sc::WaterField(o,v,bed*scale,{1.,-p}).energy(o,v,layers[0]);
        check(std::scalbn(wave.i1,wave.exponent-water_energy.exponent),water_energy.i1,
              "Water inertia after rescaling");
        const auto point=sc::water_point(o,v,layers[0],o.h,0,bed*scale,{1.,-p});
        check(std::scalbn(point.y[0],point.exponent),bed[0],"Rescaled water endpoint");
        const auto body=cowling::reconstruct(m,trace,{scale,-p},false).total;
        check(std::scalbn(body.i1,body.exponent-solid.exponent),solid.i1,
              "Halfspace inertia after rescaling");
    }
}

// Unit-traction bed states from the direct 170/520-digit water matrices.
// E/t is tiny here. In the surface equation the two growing terms cancel.
static void check_localized_bed() {
    const Layers layers{water(g)};
    const std::vector<double> h{3.};
    const Stack m(layers,h,hs);
    for (const auto& [period,x,ratio,pressure] : std::vector<std::array<double,4>>{
         {10.,-80.,-49.49542769911428,2.568412892014025e15},
         {5.,-800.,-49.4994472031012,1.167681332438026e-140}}) {
        const sc::Ocean o(m,2*M_PI/period);
        const sc::Wave v(o,x,true);
        const Vec bed(ratio,-1.,0.,0.);
        require(std::abs(v.secular(o,bed))<=1.e-12,"Localized water residual");
        const auto scale=sc::water_normalization(o,v,bed,-1.);
        check(std::scalbn(scale.value,scale.exponent),pressure,"Localized bed pressure");
    }
}

static void check_water_series() {
    const Layers layers{water(0)};
    const std::vector<double> h{3.};
    const sc::Ocean o({layers,h,hs},1.5);
    // Integrals of the endpoint basis and sin(qd)/(qh) evaluated at 75 digits.
    for (const auto& [x,square,mixed] : std::vector<std::array<double,3>>{
         {.002999,.3333329336004692,.16666631690045866},
         {.003001,.3333329330671372,.16666631643379332},
         {-.009999,.33332666806339967,0.},{-.010001,.3333266653967838,0.}}) {
        const sc::Wave v(o,1.5/std::sqrt(1+x*std::abs(x)/(o.h*o.h)));
        const sc::WaterField f(o,v,Vec(1.,0.,0.,0.),{1.});
        check(f.gram(1,1)/o.h,square,"Water square at series crossover");
        if (mixed) check(f.gram(0,1)/o.h,mixed,"Water cross term at series crossover");
    }
}

static void check_tail_cutoff() {
    const auto material=createIsotropicParameters(3.75,5.,1.);
    // Exact rational signs and reference products for adjacent binary64
    // gravities are checked independently in test_rational_cutoff.
    for (const auto& [vs,vp,rho,k,g0,product] : std::vector<std::array<double,6>>{
         {3.75,5.,1.,.00123456789,.011111111009999997,6.4301153618649095e-15},
         {3.75,5.,1.,.003456789,.031111101,6.057025685992757e-14},
         {3.2,5.8,2.7,.00123456789,.0068241124001720615,5.397363187370715e-15}}) {
        const auto bed=createIsotropicParameters(vs,vp,rho);
        const double gc=std::nextafter(g0,1.);
        for (double factor : {0x1p-300,1.,0x1p+270}) {
            const auto tail=CowlingSolid(g0*factor).halfspace(bed,3*k*factor,k*factor);
            check(tail.product/factor/factor,product,"Near-cutoff decay product",1.e-12);
            require(tail.sum>0 && std::isfinite(tail.sum),"Invalid decay sum");
            try {
                CowlingSolid(gc*factor).halfspace(bed,3*k*factor,k*factor);
                throw std::runtime_error("Accepted a nondecaying halfspace");
            } catch (const std::domain_error&) {}
            if (factor==1.) {
                const Mat moment=cowling::tail_moment(bed,tail,k,Pair(1.,.5));
                require(moment.allFinite() && moment(0,0)>0,"Invalid near-cutoff moment");
            }
        }
    }
    // Compare against modal products from a direct 75-digit eigensolve,
    // on either side of the original sqrt(eps) compensation switch.
    for (const auto& [w,k,gs,product,ww] : std::vector<std::array<double,5>>{
         {.006188654745654536,.002523715335476118,.031199098790140153,
          5.151715729685949e-10,267062.97150823232},
         {.014321802925303452,.003851935118476055,.006287178184549805,
          1.5687766605852208e-10,2416559.0101043222}}) {
        const auto tail=CowlingSolid(gs).halfspace(material,w,k);
        check(tail.product,product,"Decay product at compensation switch");
        const Mat moment=cowling::tail_moment(material,tail,k,Pair(1.,.5));
        check(moment(0,0),ww,"Halfspace inertia at compensation switch");
    }
    const auto z=CowlingSolid(g).impedance(hs,.003,.00075);
    for (double factor : {0x1p-600,0x1p+600}) {
        // An impedance-only caller does not need the physical decay product.
        const auto unscaled=CowlingSolid(g*factor).impedance(hs,.003*factor,.00075*factor);
        require((unscaled/factor).isApprox(z,1.e-12),"Lost finite impedance");
        bool rejected=false;
        try { CowlingSolid(g*factor).halfspace(hs,.003*factor,.00075*factor); }
        catch (const std::runtime_error&) { rejected=true; }
        require(rejected,"Unrepresentable physical decay product");
    }
}

int main() {
    check_heterogeneous_stack();
    check_localized_bed();
    check_water_series();
    check_tail_cutoff();
    check_narrow_fold();
    check_fold_before_pole();
    check_reverse_loading();
    check_close_pair();
    check_split_node();
    check_dry_scan_point();
    check_water_counts();
    check_critical_bracket();
    check_diagnostics();
    check_scaled_zero();
    check_scaled_states();
    for (const auto& r : reference_modes) check_reference(r);
    check_counts();
    check_pressure_node();
    check_loading();
    check_deep();
    check_splits();
    check_water_regimes();
    check_off_root_load();
    check_invalid();
}
