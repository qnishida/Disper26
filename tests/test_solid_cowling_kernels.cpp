#include "../src/compliance/kernels.hpp"
#include "../src/validation/compliance/solid_cowling.hpp"
#include "fixtures/solid_cowling_kernels.hpp"
#include <iostream>

using namespace disper26::psv;
namespace ck=disper26::compliance::solid_cowling;
namespace detail4=ck::detail;

constexpr double g=.00980665;
const auto hs=createIsotropicParameters(4.5,8.,3.3);
const auto sediment=createIsotropicParameters(.3,2.,1.9);

static void require(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static void close(double actual,double expected,const char* what,double tol=1.e-9) {
    if (!(std::abs(actual-expected)<=tol*std::abs(expected))) {
        std::cerr<<std::setprecision(17)<<what<<" got "<<actual<<", expected "<<expected<<'\n';
        throw std::runtime_error(what);
    }
}

struct Capture {
    Mat finite=Mat::Zero(), tail=Mat::Zero();
    std::vector<Vec> y;
    void point(const detail4::Location&,const Material&,Vec value,int exponent,std::optional<ck::Scaled>) {
        y.push_back(value*std::scalbn(1.,exponent));
    }
    void unavailable(const detail4::Location&) { throw std::runtime_error("Missing state"); }
    void moment(int layer,const Material&,const Mat& m,int power,const cowling::Integrals&,std::optional<ck::Scaled>) {
        (layer<0 ? tail : finite)+=m*std::scalbn(1.,power);
    }
};

static void check_moments() {
    const Layers l{sediment};
    const std::vector<double> h{3.};
    const Stack m(l,h,hs);
    const double w=2*M_PI/100, k=w/.137;
    const auto points=detail4::locations(m,{.4,4.5});
    // Direct upward exponential, 40/80 point quadrature and exact modal
    // products at 75 digits for a unit bed pressure. Upper triangles use
    // t-2 L k r as their second variable.
    const Vec states[]={Vec(-2.3187351799562967,-.9948859838939583,-2.139609602186199,-.06171810336823928),
                        Vec(-.008438331002547105,-.45415664662134314,-.004159894705801215,-.3180866254331076)};
    const double moments[][10]={
        {6.292819913428785,2.21680937879943,7.402572755733691,.39161083676966335,
         1.1781737527092797,3.3029741043246306,.35943561388469936,10.73032362299127,
         .8432650660042663,.1486439330771648},
        {.00028297671319889235,.00689395242230361,.00013488784971738577,.010452212157627603,
         .17116032023267566,.003217252273128028,.251431395632812,6.577829623222814e-5,
         .005051227535501648,.38927790091736314}};
    for (int mesh : {1,2}) {
        const auto t=CowlingSolid(g).trace_at_k(m,w,k,true,mesh);
        Capture capture;
        detail4::Visitor<Capture> visitor{m,points,w,t,capture};
        detail4::Visitor<Capture>* empty=nullptr;
        cowling::reconstruct(m,t,{1.},false,empty);
        cowling::reconstruct(m,t,{-1/t.plane.bed()[1]},false,&visitor);
        require(capture.y.size()==2,"Missing solid sample");
        for (int j : {0,1}) {
            const auto& mat=j ? capture.tail : capture.finite;
            int index=0;
            for (int a=0;a<4;++a) {
                close(capture.y[j][a],states[j][a],"Solid state");
                for (int b=a;b<4;++b)
                    close(mat(a,b),moments[j][index++],"Solid strain moment");
            }
        }
    }
}

namespace sc=disper26::psv::coupled::solid_cowling;
using ck::Scaled;
using ck::Status;

static const auto crust=createIsotropicParameters(3.2,5.8,2.7);
static const auto soft=createIsotropicParameters(.05,1.6,1.9);

static Material water(double gw) {
    auto f=createIsotropicParameters(0.,1.5,1.03);
    f.gravity=gw;
    return f;
}

static void setup(const MaterialReference& r,Layers& l,std::vector<double>& h) {
    l={water(r.gw)};
    h={r.model==3 ? 1. : 3.};
    auto add=[&](Material p,double height) {
        l.push_back(p);
        h.push_back(height);
    };
    if (r.model==2) add(createIsotropicParameters(1.2,2.8,2.2),1.);
    if (r.model==1 || r.model==2) add(sediment,3.);
    if (r.model==0 || r.model==2) add(crust,20.);
    if (r.model==3) add(soft,3.);
}

static double relative(Scaled value,Scaled ref) {
    return magnitude((value-ref)/ref).project().value;
}

static Scaled ready(const ck::Estimate& e) {
    if (!e.ready()) {
        std::cerr<<"Unavailable estimate "<<int(e.status)<<" (mesh error "
                 <<e.mesh_error.project().value<<", root error "<<e.root_error.project().value<<")\n";
        throw std::runtime_error("Missing kernel");
    }
    return e.value;
}

static void check_refs() {
    ck::Result fixed,mode;
    int max_trials=0;
    double worst[5]={};
    for (const auto& r : material_refs) {
        const double w=2*M_PI/r.period;
        if (!r.layer) {
            Layers l;
            std::vector<double> h;
            setup(r,l,h);
            const Stack m(l,h,hs);
            const CowlingSolid solid(r.gs);
            fixed=ck::forced(m,w,w/r.c,solid);
            const bool local=r.model==0 || r.model==3;
            mode=local ? ck::local(m,w,solid,.999*r.c,1.001*r.c) :
                         ck::external_gravity(m,w,solid);
            require(fixed.diagnostics.status==Status::Ready && mode.diagnostics.status==Status::Ready,
                    "Common kernel failure");
            require(fixed.layers.size()==h.size() && mode.layers.size()==h.size(),"Layer count");
            require(!fixed.mode && fixed.ratio && mode.ratio,"Missing bed response");
            require(mode.mode->origin==(local ? sc::Origin::Local : sc::Origin::ExternalGravity),
                    "Wrong branch origin");
            close(mode.mode->c,r.c,"Phase velocity");
            if (r.model!=0) close(*mode.mode->log_t,r.x,"Log coordinate");
            if (r.model==3) require(mode.mode->jump()==(r.c<.0548 ? -1 : 1),"Signed crossing");
            require(mode.diagnostics.evaluations==mode.mode->evaluations+2,"Root trial accounting");
            max_trials=std::max(max_trials,mode.diagnostics.evaluations);
            // A common solid density factor at fixed speeds scales
            // impedance by that factor, including the gravity term.
            Scaled sum;
            for (const auto& row : fixed.layers)
                sum=sum+ready(row.ratio[2])*row.material[2];
            require(relative(sum,Scaled(0)-*fixed.ratio)<=1.e-9,"Density sum");
        }
        const auto& f=fixed.layers[r.layer];
        const auto& a=mode.layers[r.layer];
        require(f.layer==a.layer && a.layer==(r.layer+1==int(mode.layers.size()) ? -1 : r.layer+1),
                "Layer indexing");
        const auto logs=mode.logarithmic(a);
        for (int j=0;j<3;++j) {
            const ck::Estimate* e[]={&f.ratio[j],&a.c[j],&a.ratio[j],&a.eta[j],&a.x[j]};
            for (int n=0;n<5;++n) {
                const auto target=r.columns[j][n];
                if (n==4 && !r.model) {
                    require(e[n]->status==Status::NotApplicable,"Unexpected log coordinate");
                    continue;
                }
                const auto err=relative(ready(*e[n]),{target.fraction,target.power});
                if (!(err<=1.e-9)) {
                    std::cerr<<"model "<<r.model<<" T "<<r.period<<" gs "<<r.gs<<" layer "
                             <<r.layer<<" parameter "<<j<<" output "<<n<<" error "<<err<<'\n';
                    throw std::runtime_error("High precision material reference");
                }
                worst[n]=std::max(worst[n],err);
            }
            require(relative(ready(logs.eta[j]),ready(logs.ratio[j])-ready(logs.c[j]))<=1.e-9,
                    "Log compliance identity");
            if (r.period==5) {
                require(a.c[j].value.project().range==ck::Range::Underflow &&
                        a.c[j].value.fraction!=0 && ready(a.x[j]).project().range==ck::Range::Finite,
                        "Lost scaled sensitivity at 5 s");
            }
        }
    }
    std::cout<<"Largest trial count "<<max_trials<<", errors H/c/R/eta/x";
    for (double e : worst) std::cout<<" "<<e;
    std::cout<<std::endl;
}

static void check_legacy() {
    namespace legacy=disper26::compliance;
    double worst=0;
    for (const auto& r : material_refs) {
        if (r.layer || r.gs || r.model==3 || (!r.model && r.gw) || r.period==5) continue;
        Layers l;
        std::vector<double> h;
        setup(r,l,h);
        const Stack m(l,h,hs);
        const double w=2*M_PI/r.period;
        std::vector<double> depths{0.,.4};
        double top=0;
        for (size_t i=1;i<h.size();++i) {
            top+=h[i];
            depths.push_back(top);
        }
        depths.push_back(top+1.5);
        const auto current=r.gw ? ck::external_gravity(m,w,CowlingSolid(0),depths) :
            ck::local(m,w,CowlingSolid(0),4.,4.1,depths);
        const auto branch=r.gw ? legacy::Branch::ExternalGravity : legacy::Branch::Rayleigh;
        const auto old=legacy::compute(m,w,branch,r.gw ? std::nullopt : std::optional<double>(r.c),depths);
        require(current.points.size()==old.depth.size(),"Legacy depth count");
        for (size_t i=0;i<current.points.size();++i)
            require(current.points[i].depth==old.depth[i] && current.points[i].layer==old.index[i],
                    "Legacy one-sided locations");
        auto compare=[&](const std::vector<ck::Row>& rows,const legacy::KernelSet& original) {
            for (int j=0;j<3;++j) {
                auto column=[&](ck::Column ck::Row::*key,const Eigen::MatrixXd& matrix) {
                    require(!rows.empty() && int(rows.size())==matrix.rows(),"Legacy column size");
                    require(matrix.col(j).allFinite(),"Nonfinite legacy column");
                    const double scale=matrix.col(j).cwiseAbs().maxCoeff();
                    require(scale>0,"Empty legacy column");
                    for (size_t i=0;i<rows.size();++i) {
                        const double x=ready((rows[i].*key)[j]).project().value;
                        const double error=std::abs(x-matrix(i,j))/scale;
                        require(error<=1.e-9,"Zero solid gravity limit");
                        worst=std::max(worst,error);
                    }
                };
                column(&ck::Row::ratio,original.ratio);
                column(&ck::Row::eta,original.eta);
                column(&ck::Row::c,original.c);
                if (r.gw) column(&ck::Row::x,original.x);
            }
        };
        compare(current.points,old.points);
        compare(current.layers,old.layers);
    }
    std::cout<<"Legacy column error "<<worst<<std::endl;
}

static void check_nodes() {
    const double w=2*M_PI/100;
    const auto pole=ck::local({{water(0)},{80.434340099127},hs},w,CowlingSolid(g),4.15,4.16,{0.});
    require(pole.mode && !pole.mode->field.response && !pole.ratio && pole.layers.size()==1,
            "Missing pressure-node mode");
    for (int j=0;j<3;++j) {
        const auto& row=pole.layers[0];
        require(row.c[j].ready() && row.ratio[j].status==Status::PressureNode &&
                row.eta[j].status==Status::PressureNode,"Pressure node incorrectly normalized");
    }
    // Differentiating the homogeneous traction equation at 90 digits.
    const auto& dc=pole.layers[0].c;
    close(ready(dc[0]).project().value,.7947928532541817,"Pressure-node Vs derivative");
    close(ready(dc[1]).project().value,.06753819151020972,"Pressure-node Vp derivative");
    require(std::abs(ready(dc[2]).project().value)<1.e-9*pole.mode->c/hs.rho,
            "Pressure-node density derivative");
    // A traction antinode in the fluid at a solid displacement zero.
    const double c=4.14161290719643, h=2.5/std::sqrt(1/2.25-1/(c*c));
    const auto zero=ck::local({{water(0),crust},{h,20.},hs},2*M_PI/10,
                              CowlingSolid(0),4.14,4.145);
    require(zero.ratio && !zero.displacement_resolved,"Displacement node");
    // The sign of R is resolved but its relative discrepancy exceeds
    // the kernel tolerance. Only the log normalization loses accuracy.
    const auto near=ck::local({{water(0),crust},{h+1.e-10,20.},hs},2*M_PI/10,
                              CowlingSolid(0),4.14,4.145);
    const auto& raw=near.layers.at(0);
    const auto converted=near.logarithmic(raw);
    require(near.displacement_resolved && raw.ratio[0].ready() && raw.eta[0].ready() &&
            converted.c[0].ready() && !converted.ratio[0].ready() && !converted.eta[0].ready(),
            "Ill-conditioned logarithmic normalization");
    for (const auto& row : zero.layers) {
        const auto log=zero.logarithmic(row);
        require(row.ratio[0].ready() && row.eta[0].ready() && log.c[0].ready() &&
                log.ratio[0].status==Status::DisplacementNode &&
                log.eta[0].status==Status::DisplacementNode,"Unavailable logarithmic amplitude");
    }
}

static void check_depths() {
    const Layers l{water(g),sediment,crust};
    const std::vector<double> h{3.,.1,.2};
    const double w=2*M_PI/100, k=w/.137;
    const auto split=ck::forced({l,h,hs},w,k,CowlingSolid(g),{0.,.1,.3,.4});
    const int indices[]={1,1,2,2,-1,-1};
    require(split.points.size()==6,"Missing one-sided values");
    for (int i=0;i<6;++i) require(split.points[i].layer==indices[i],"One-sided layer");
    require(split.points[3].depth==.3 && split.points[4].depth==.3,"Snapped label");
    require(relative(ready(split.points[2].ratio[1]),ready(split.points[1].ratio[1]))>.01,
            "Material jump");
    for (double t : {99.,100.,101.}) {
        const double omega=2*M_PI/t;
        const Layers fluids{water(g),sediment};
        const std::vector<double> height{3.,3.};
        const Stack m(fluids,height,hs);
        const CowlingSolid solid(g);
        // Composite Simpson on actual physical depths, independent of
        // the QR subdivisions and Taylor series for the layer integrals.
        const int n=512;
        std::vector<double> depths;
        for (int i=0;i<=n;++i) depths.push_back(3.*i/n);
        const auto a=ck::external_gravity(m,omega,solid,depths);
        require(a.points.size()==n+2 && a.points.back().layer==-1,"Layer endpoints");
        const auto b=ck::external_gravity({{water(g),sediment,sediment},{3.,1.,2.},hs},
                                           omega,solid,{.75,3.,4.5});
        close(a.mode->c,b.mode->c,"Identical split");
        const auto thin=ck::external_gravity({{water(g),sediment,sediment,sediment},
                                              {3.,1.5-5.e-5,1.e-4,1.5-5.e-5},hs},omega,solid);
        for (auto key : {&ck::Row::ratio,&ck::Row::eta,&ck::Row::c,&ck::Row::x}) {
            for (int j=0;j<3;++j) {
                auto get=[&](const ck::Row& row) { return ready((row.*key)[j]); };
                const auto integral=get(a.layers[0]);
                Scaled sum;
                for (int i=0;i<=n;++i)
                    sum=sum+get(a.points[i])*(i==0 || i==n ? 1 : (i%2 ? 4 : 2));
                require(relative(sum/n,integral)<=1.e-9,"Continuous to layer integral");
                require(relative(get(b.layers[0])+get(b.layers[1]),integral)<=1.e-9,
                        "Sum of split kernels");
                require(relative(get(b.layers[2]),get(a.layers[1]))<=1.e-9,"Split halfspace");
                require(relative(get(thin.layers[1])/1.e-4,get(a.points[n/2]))<=1.e-6,
                        "Thin layer to point limit");
            }
        }
    }
}

static void check_fast_decay() {
    const double w=2*M_PI/10, k=w/4;
    // 90-digit modal products from test_fast_decay_reference. The
    // physical SV state can overwhelm the P contribution to dilatation.
    const double refs[][5]={
        {0.,350,3.1445409807278628e-43,2.7530663481953574e-43,8.80477568855965e-43},
        {0.,600,9.077007415188255e-73,7.946979800940677e-73,2.54157966787337e-72},
        {0.,1000,4.9494777953757466e-120,4.333300422255927e-120,1.3858633750005384e-119},
        {1.e-15,600,1.6300633946006877e-69,1.5159990396838235e-69,9.64615336608912e-69},
        {g,600,1.4954337295694256e-43,1.3928031648267986e-43,8.997808380865662e-43}};
    for (const auto& [gs,d,point,layer,tail] : refs) {
        const CowlingSolid solid(gs);
        const auto bare=ck::forced({{},{},hs},w,k,solid,{d});
        const auto split=ck::forced({{hs,hs},{d,1.},hs},w,k,solid,{d});
        auto vp=[](const ck::Row& r) { return ready(r.ratio[1]).project().value; };
        close(vp(bare.points.at(0)),point,"Deep Vp point");
        for (const auto& p : split.points) close(vp(p),point,"Deep Vp interface");
        close(vp(split.layers.at(1)),layer,"Deep Vp finite interval");
        close(vp(split.layers.at(2)),tail,"Deep Vp tail");
    }
    // A linear strain crossing zero in the middle of a normalized slab.
    Slab slab{};
    slab.scale=slab.height=1.;
    slab.a.setZero();
    slab.a(1,0)=1.e-10;
    const auto moment=detail4::strain_moment(slab,Vec(1.,-5.e-11,0.,0.),0.);
    close(moment(1,1),1.e-20/12,"Small strain through a node");
}

static void check_scaled() {
    require(Scaled(.5,-1073).project().range==ck::Range::Subnormal,
            "Subnormal projection must indicate reduced precision");
    const int largest=std::numeric_limits<int>::max()/2;
    require(Scaled(-.75,largest)<Scaled(.75,largest) &&
            Scaled(-.75,largest)<Scaled(-.75,largest-1) &&
            Scaled()<Scaled(.75,-largest),"Scaled comparison at exponent limits");
    const Scaled small(.5,-2000), large(-.5,2000);
    require(small.project().range==ck::Range::Underflow &&
            large.project().range==ck::Range::Overflow &&
            (small*large).project().value==-.25 &&
            (Scaled()+small).fraction==.5 && (large+Scaled()).fraction==-.5,
            "Lossy projection or addition of zero");
    const double w=.1, k=1.;
    const CowlingSolid solid(g);
    const auto bare=ck::forced({{},{},hs},w,k,solid,{0.,1000.});
    const auto remote=ck::forced({{},{},hs},w,k,solid,{1.e6,5.e7});
    require(relative(ready(remote.points.at(0).ratio[1]),{.8015521476944686,-2884467})<=1.e-9 &&
            remote.points.at(1).ratio[1].status==Status::Numerical &&
            remote.layers.at(0).ratio[1].ready(),"Shared tail attenuation uncertainty");
    const auto extension=ck::forced({{hs},{1000.},hs},w,k,solid,{0.,1000.});
    require(bare.points.size()==2 && extension.points.size()==3,"Deep halfspace sampling");
    // Unit pressure: 90-digit modal products evaluated at kH=1000 and
    // integrated from H to infinity. All six values underflow as doubles.
    const Scaled point[]={{.8651568643284414,-2871},{.940301590716938,-2893},{.5898785420664086,-2871}};
    const Scaled tail[]={{.8661708003040557,-2872},{.9406035195830134,-2894},{.5905698604855375,-2872}};
    const auto slow=ck::forced({{},{},hs},1.e-10,k,CowlingSolid(0),{3.});
    const Scaled repeated[]={{.600501480893961,-11},{.8229869769380662,-17},{.8500394048909343,-12}};
    for (int j=0;j<3;++j) {
        require(relative(ready(bare.points.back().ratio[j]),point[j])<=1.e-9,"Scaled point");
        require(relative(ready(extension.points.back().ratio[j]),point[j])<=1.e-9,"Deep QR point");
        require(relative(ready(extension.layers.back().ratio[j]),tail[j])<=1.e-9,"Deep QR tail");
        require(relative(ready(extension.layers.front().ratio[j]),ready(bare.layers[0].ratio[j]))<=1.e-9,
                "Identical thick extension");
        require(relative(ready(slow.points[0].ratio[j]),repeated[j])<=1.e-9,"Repeated rate");
    }
    const Layers l{sediment};
    const std::vector<double> h{3.};
    const Stack m(l,h,hs);
    const auto trace=solid.trace_at_k(m,w,k);
    const auto points=detail4::locations(m,{.4});
    const auto normal=ck::forced(m,w,k,solid,{.4});
    for (int power : {-600,600}) {
        detail4::Accumulator sums{w,k,g,{},{},{}};
        detail4::Visitor<detail4::Accumulator> visitor{m,points,w,trace,sums};
        cowling::reconstruct(m,trace,{-1/trace.plane.bed()[1],power},false,&visitor);
        for (int j=0;j<3;++j) {
            const auto factor=Scaled(1.,-2*power);
            require(relative(sums.points[0].value()[j].value*factor,ready(normal.points[0].ratio[j]))<=1.e-9,
                    "Point rescaling");
            for (int i : {0,1})
                require(relative(sums.layers[i][j].value*factor,ready(normal.layers[i].ratio[j]))<=1.e-9,
                        "Layer rescaling");
        }
    }
    const auto deep=ck::local({{water(g)},{3.},hs},2*M_PI/5,solid,-965.,-964.,
                              {0.},sc::Coordinate::LogT);
    require(deep.mode->origin==sc::Origin::Local && deep.mode->log_t && deep.layers.size()==1 &&
            ready(deep.layers[0].c[0]).project().range==ck::Range::Underflow,"Deep log bracket");
}

template<class Operation>
static void fails(Operation run,sc::Reason reason) {
    try { run(); }
    catch (const sc::Failure& e) {
        require(e.reason==reason && e.evaluations<=4096,"Unexpected failure");
        return;
    }
    throw std::runtime_error("Missing branch failure");
}

static void check_failures() {
    const double w=2*M_PI/100;
    const CowlingSolid solid(g);
    const Layers l{water(g)};
    const std::vector<double> h{3.};
    const Stack m(l,h,hs);
    const auto mode=ck::external_gravity(m,w,solid);
    // Isolate a pressure failure at one uncertainty probe from a
    // well-resolved phase derivative, without perturbing a solver root.
    const sc::Ocean ocean(m,w);
    const sc::Wave wave(ocean,*mode.mode->log_t,true);
    const auto f=detail4::sample(m,{},solid,w,wave.k,2,&ocean,&wave);
    auto neighbor=f;
    neighbor.pressure=0.;
    ck::Result uncertain;
    uncertain.mode=mode.mode;
    uncertain.k=wave.k;
    detail4::assemble(uncertain,m,{},f,f,neighbor,f,&wave,&wave,&wave);
    const auto& row=uncertain.layers.at(0);
    require(row.c[0].ready() && row.x[0].ready() &&
            row.ratio[0].status==Status::UncertainRoot && row.eta[0].status==Status::UncertainRoot,
            "Pressure uncertainty leaked into phase derivatives");
    const auto sampled=ck::external_gravity(m,w,solid,{.5,1.e12});
    require(sampled.diagnostics.status==Status::Ready && sampled.points.size()==2 &&
            sampled.points[0].ratio[1].ready() && sampled.points[1].ratio[1].status==Status::Numerical &&
            relative(ready(sampled.layers[0].c[1]),ready(mode.layers[0].c[1]))<=1.e-9,
            "Isolate a sample beyond the exponent range");
    const auto exact=ck::external_gravity(m,w,solid,{},mode.mode->evaluations+2);
    require(exact.diagnostics.status==Status::Ready && exact.layers.at(0).c[0].ready() &&
            exact.diagnostics.evaluations==mode.mode->evaluations+2,"Exact kernel budget");
    const auto limited=ck::external_gravity(m,w,solid,{},mode.mode->evaluations+1);
    require(limited.diagnostics.status==Status::Budget && limited.layers.empty() && limited.mode &&
            limited.mode->c==mode.mode->c && limited.diagnostics.evaluations==mode.mode->evaluations,
            "Kernel budget must preserve the accepted mode");
    fails([&]{ck::external_gravity(m,w,solid,{},1);},sc::Reason::Budget);
    fails([&]{ck::external_gravity({{water(g),soft},{2.5,3.},hs},2*M_PI/300,CowlingSolid(.11*g));},
          sc::Reason::Fold);
    fails([&]{ck::local({{water(g),soft},{1.,3.},hs},2*M_PI/466.644090166577,
                         CowlingSolid(0),.054,.056);},sc::Reason::Ambiguous);
    const auto bed=createIsotropicParameters(3.75,5.,1.);
    const double k=0x1p-10+0x1p-35, gc=9*k;
    const auto inside=ck::forced({{},{},bed},3*k,k,CowlingSolid(std::nextafter(gc,0.)));
    require(inside.diagnostics.status==Status::Ready && inside.layers[0].ratio[0].ready(),
            "Lost trapped side of cutoff");
    for (double gs : {gc,std::nextafter(gc,2*gc)})
        require(ck::forced({{},{},bed},3*k,k,CowlingSolid(gs)).diagnostics.status==Status::Untrapped,
                "Untrapped kernel");
    auto invalid=[](auto run) {
        try { run(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Missing input error");
    };
    invalid([&]{ck::forced(m,w,0.,solid);});
    invalid([&]{ck::forced(m,w,.1,solid,{-1.});});
    invalid([&]{ck::external_gravity(m,w,solid,{1.,1.},1);});
    invalid([&]{ck::local(m,w,solid,4.,4.1,{NAN});});
    invalid([&]{ck::forced({{crust},{-1.},hs},w,.1,solid);});
    auto vti=crust;
    vti.c66*=.9;
    invalid([&]{ck::forced({{},{},vti},w,.1,solid);});
    invalid([&]{ck::external_gravity({{water(g),water(0)},{1.,2.},hs},w,solid);});
    invalid([&]{ck::forced({{water(g),water(0)},{1.,2.},hs},w,.1,solid);});
    // Separate cancellation, mesh and root diagnostics; a poorly
    // determined derivative must never be returned as a physical zero.
    const detail4::Sum unit{1.,1.}, off{1.001,1.};
    require(detail4::estimate(unit,off,unit,unit).status==Status::Mesh,"Missing mesh diagnostic");
    require(detail4::estimate(unit,unit,off,unit).status==Status::UncertainRoot,"Missing root diagnostic");
    auto a=detail4::sample(m,{},solid,w,.1,1);
    a.water_flux=Scaled(0)-a.solid_flux;
    ck::Diagnostics d;
    require(detail4::check_flux(d,a,a,a,a)==Status::Degenerate,"Flux cancellation");
}

int main() {
    check_moments();
    check_refs();
    check_legacy();
    check_nodes();
    check_depths();
    check_scaled();
    check_fast_decay();
    check_failures();
}
