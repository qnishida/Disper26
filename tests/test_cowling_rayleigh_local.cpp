#include "../src/cowling_rayleigh.hpp"
#include "../src/psv/coupled/cowling_external_local.hpp"
#include "../src/validation/psv/solid/vti_cowling.hpp"
#include "fixtures/vti_cowling_propagation.hpp"
#include "fixtures/vti_cowling_coupled.hpp"
#include <cassert>

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;
using Issue=sc::MatchIssue;

constexpr double g=.00980665;
const auto hs=createIsotropicParameters(4.5,8.,3.3);

static Material water(double gravity=g) {
    auto p=createIsotropicParameters(0.,1.5,1.03);
    p.gravity=gravity;
    return p;
}

static Material horizontal(double vs,double vp,double rho) {
    auto p=createIsotropicParameters(vs,vp,rho);
    p.c11*=1.08; p.c13*=.96; p.c66*=1.06;
    return p;
}

static void check(const sc::RayleighCandidate& result,double c,double u) {
    assert(std::abs(result.c-c)<=1.e-9*std::abs(c));
    assert(std::abs(result.group_velocity-u)<=1.e-9*std::abs(u));
    assert(result.residual<=1.e-12 && result.evaluations>0);
}

template<class F>
static void hold(Issue issue,F run) {
    try { run(); }
    catch (const sc::RayleighFailure& e) {
        if (e.issue==issue) return;
        throw;
    }
    throw std::runtime_error("Unexpected local Rayleigh acceptance");
}

static void refinement() {
    using sc::rayleigh_local::Sample;
    auto speed=[](const Sample& s){ return s.c; };
    int calls=0;
    auto quadratic=[&](double x) {
        assert(x>1 && x<2);
        ++calls;
        return Sample{x,1.e-15*(x*x-2)};
    };
    // Both endpoint residuals already pass the tolerance. Resolve the
    // coordinate anyway, with fewer trials than binary64 bisection.
    const auto pair=sc::refine_bracket(Sample{1,-1.e-15},Sample{2,2.e-15},speed,quadratic);
    assert(pair.first.f<=0 && pair.second.f>=0);
    assert(std::nextafter(pair.first.c,2.)>=pair.second.c);
    assert(calls>0 && calls<std::numeric_limits<double>::digits-1);
    calls=0;
    sc::refine_bracket(pair.first,pair.second,speed,quadratic);
    assert(calls==0);
    // A midpoint zero resolves both ends in one evaluation.
    const auto exact=sc::refine_bracket(Sample{1,-1},Sample{2,1},speed,
        [&](double x) { ++calls; return Sample{x,x-1.5}; });
    assert(calls==1 && exact.first.c==1.5 && exact.second.c==1.5);

    // A secant step rounding back to the better endpoint used to walk
    // the plateau one ulp at a time. Exercise both endpoint orders.
    auto resolve=[&](auto f) {
        auto value=[&](double x) { return Sample{x,f(x)}; };
        calls=0;
        const auto p=sc::refine_bracket(value(1),value(2),speed,[&](double x) {
            ++calls;
            return value(x);
        },80);
        assert(calls<=80 && std::nextafter(p.first.c,2.)>=p.second.c);
        assert(p.first.f*p.second.f<=0);
    };
    resolve([](double x){ return std::min(1.e-30,x-1.25); });
    resolve([](double x){ return std::min(1.e-30,1.75-x); });
    resolve([](double x){ return std::exp(-100*(x-1))-1.e-17; });

    const double inf=std::numeric_limits<double>::infinity();
    calls=0;
    try {
        sc::refine_bracket(Sample{-inf,-1},Sample{2,1},speed,quadratic);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(calls==0);
    try {
        sc::refine_bracket(Sample{1,-1},Sample{2,1},speed,
            [inf](double x){ return Sample{x,inf}; });
        assert(false);
    } catch (const std::domain_error&) {}
}

static void isolation() {
    using namespace sc::rayleigh_local;
    Scan s;
    for (int i=0;i<=2*panels;++i) s[i]={1.+i,double(i-panels)};
    auto scan=[&] { return isolate(s,-1,17); };
    const auto bracket=scan();
    assert(bracket.first.c==8 && bracket.second.c==10);
    hold(Issue::Ambiguous,[&]{ isolate(s,1,17); });
    s[7].f=0;
    hold(Issue::Ambiguous,scan); // adjacent zeros
    s[7].f=1;
    hold(Issue::Ambiguous,scan); // tangency at the middle point
    s[7].f=-1;
    s[12].f=-1;
    hold(Issue::Ambiguous,scan); // competing crossings
    for (auto& p:s) p.f=-1;
    hold(Issue::Lost,scan);
    s.front().f=-1.e-13;
    hold(Issue::Ambiguous,scan);
    s.front().f=-1;
    s.back().f=0;
    hold(Issue::Ambiguous,scan);

    // A resolved negative slope d(omega)/dk is allowed on this path.
    const Scalar p(1.,Eigen::Vector2d(2,1)),q(-1.,Eigen::Vector2d(0,0));
    assert(tangent(p,q,4.,1.,0)==-2.);
    hold(Issue::Precision,[&]{ tangent(p,q,4.,-1.,0); });
    hold(Issue::Precision,[&]{ tangent(p,Scalar(0.),4.,1.,0); });
    const Scalar cancel(-1.,Eigen::Vector2d(-2,0));
    hold(Issue::Precision,[&]{ tangent(p,cancel,4.,1.,0); });
    // An exact zero in F does not imply a resolved derivative ratio.
    const Scalar large(1.,Eigen::Vector2d(100,100));
    for (const auto& partials:{Eigen::Vector2d(-90,-99.9999),Eigen::Vector2d(-99.9999,-90),
                               Eigen::Vector2d(-99.992,-99.992)}) {
        hold(Issue::Precision,[&]{ tangent(large,Scalar(-1.,partials),4.,1.,0); });
    }
}

static void crust() {
    for (int i:{0,1,2,3,4,10,11,12}) {
        const auto& b=beds[i];
        const auto& r=modes[i];
        const auto& row=b.stack[0];
        Material p{};
        p.c11=row[0]; p.c33=row[1]; p.c13=row[2];
        p.c44=row[3]; p.c66=row[4]; p.rho=row[5];
        const Layers layers{water(r.gw),p};
        const std::vector<double> h{r.depth,row[6]};
        const auto result=sc::rayleigh_candidate({layers,h,hs},b.omega,sc::SolidGravity(b.g),0);
        check(result,r.c,r.u);
        const auto& ref=result.reference;
        assert(ref.mode==0 && ref.omega==b.omega && !ref.lower && !ref.upper);
        assert(layers[0].gravity==r.gw);
        if (i==1 || i>=10) assert(std::abs(ref.c-modes[10].c)<=1.e-9*ref.c);
    }
}

// Overtone and boundary references use solve() and derivatives() in
// tests/python/vti_cowling_reference.py at 100 digits with binary64 inputs.
// The ordinary labels stay fixed even when water gravity adds a slow root.
static void overtones() {
    Layers layers{water(),horizontal(1.2,2.8,2.2),horizontal(.3,2.,1.9),horizontal(3.2,5.8,2.7)};
    const std::vector<double> h{3,1,3,20};
    for (double gravity:{0.,g}) {
        layers[0].gravity=gravity;
        auto solve=[&](int period,int n) {
            const auto r=sc::rayleigh_candidate({layers,h,hs},2*M_PI/period,sc::SolidGravity(gravity),n);
            const auto& ref=r.reference;
            assert(ref.mode==n && ref.lower && ref.upper && *ref.lower<ref.c && ref.c<*ref.upper);
            if (gravity==0) assert(std::abs(r.c-ref.c)<=1.e-9*ref.c);
            return r;
        };
        const auto a=solve(1,28),b=solve(1,29),c=solve(5,4);
        hold(Issue::Precision,[&]{ solve(1,36); });
        assert(*a.reference.upper==b.reference.c && *b.reference.lower==a.reference.c);
        assert(a.c<std::sqrt(a.reference.c*b.reference.c) && b.c>std::sqrt(a.reference.c*b.reference.c));
        if (gravity==0) {
            check(a,3.2155517928047021,3.1260046462038784);
            check(b,3.2615217190367927,2.8999976393157714);
            check(c,2.0467575392687799,.96292615712575663);
        } else {
            check(a,3.2155512632978430,3.1259849138039669);
            check(b,3.2615188544983123,2.8998616136845885);
            check(c,2.0442855778216568,.96237928377112180);
        }
    }
}

// A backward wave on a strongly anisotropic solid. The ordinary count
// need not increase here. Check the signed derivative at an independently
// supplied root in [1.267,1.272] km/s without assigning it a mode number.
static void backward_wave() {
    auto bed=createIsotropicParameters(1.,2.,2.);
    bed.c13=6.5817930687617334;
    const Layers layers{water(),bed};
    const std::vector<double> h{1.,10.};
    const Stack m(layers,h,hs);
    const auto o=sc::checked_ocean(m,M_PI,sc::SolidSymmetry::VTI);
    const double c=1.2698756479306294,u=-.10455912269667861;
    using namespace sc::rayleigh_local;
    const double left=sample_at(m,o,g,c*(1-1.e-9)).f;
    auto root=sample_at(m,o,g,c);
    assert(std::abs(root.f)<=1.e-12);
    assert(opposite(left,sample_at(m,o,g,c*(1+1.e-9)).f));
    const double actual=group(m,o,g,root,left,0);
    assert(std::abs(actual-u)<=1.e-9*std::abs(u));
    root.displacement=-root.displacement;
    root.traction=-root.traction;
    hold(Issue::Precision,[&]{ group(m,o,g,root,left,0); });

    // Solve F = dF/dc = 0 for speed and solid thickness at fixed omega.
    // At the rounded fold neither orientation supplies a resolved U.
    const std::vector<double> folded{1.,9.950074338588662};
    const Stack fold(layers,folded,hs);
    const auto water_column=sc::checked_ocean(fold,M_PI,sc::SolidSymmetry::VTI);
    const auto at_fold=sample_at(fold,water_column,g,1.1300560661042881);
    for (double sign:{-1.,1.})
        hold(Issue::Precision,[&] { group(fold,water_column,g,at_fold,sign,0); });
}

// With unloaded solids we can check both local speeds against the public
// phase ordering. This example does not define an offset for other stacks.
static void ocean_orders() {
    const double w=2*M_PI/100;
    const auto crust=createIsotropicParameters(3.2,5.8,2.7);
    const Layers layers{water(),crust},ordinary{water(0),crust};
    const std::vector<double> h{3.,20.};
    const Stack m(layers,h,hs);
    const sc::SolidGravity unloaded(0.);
    const auto ray=sc::rayleigh_candidate(m,w,unloaded,0);
    const auto ext=sc::external_candidate(m,w,unloaded);
    if (!(ray.reference.mode==0 &&
          coupled::coupled_mode_index({ordinary,h,hs},w,ray.reference.c)==0 &&
          coupled::coupled_mode_index(m,w,ext.c)==0 &&
          coupled::coupled_mode_index(m,w,ray.c)==1))
        throw std::runtime_error("Ordinary Rayleigh reference and ocean phase order confused");

    // The local searches require a surface ocean even at zero solid gravity.
    for (bool external:{false,true}) {
        try {
            if (external) sc::external_candidate({{crust},{20.},hs},w,unloaded);
            else sc::rayleigh_candidate({{crust},{20.},hs},w,unloaded,0);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("Dry input accepted by a local ocean search");
    }
}

static void inputs() {
    Layers layers{water(),water(),horizontal(3.2,5.8,2.7)};
    const std::vector<double> h{1,2,20};
    const sc::SolidGravity solid(g);
    auto solve=[&](double w,int mode) {
        return sc::rayleigh_candidate({layers,h,hs},w,solid,mode);
    };
    const double w=beds[1].omega;
    check(solve(w,0),modes[1].c,modes[1].u);
    auto invalid=[&](double omega,int n) {
        try { solve(omega,n); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Invalid Rayleigh input accepted");
    };
    invalid(0,0);
    invalid(w,-1);
    invalid(w,std::numeric_limits<int>::max()-1);
    layers[1].gravity=0;
    invalid(w,0);
    layers[1].gravity=g;
    layers[2].gravity=g;
    invalid(w,0);

    // Stable VTI with an oblique cutoff below the ordinary search cap.
    Material oblique{};
    oblique.c11=3; oblique.c33=8; oblique.c13=-4;
    oblique.c44=4; oblique.c66=.5; oblique.rho=2;
    assert(!sc::rayleigh_local::trapped_window(oblique,w,g,.9995*oblique.vs()));
    hold(Issue::Count,[&] {
        sc::rayleigh_candidate({{water()},{3},oblique},2*M_PI/100,solid,0);
    });
}

static void trapping_window() {
    using sc::rayleigh_local::trapped_window;
    const sc::SolidGravity solid(g);
    const double w=2*M_PI/200,cap=.9995*hs.vs();
    assert(trapped_window(hs,w,0,cap));
    assert(trapped_window(hs,2*M_PI/100,g,cap));
    assert(!trapped_window(hs,2*M_PI/150,g,cap));
    assert(!trapped_window(hs,w,g,cap));
    for (const auto& bed:{hs,horizontal(4.5,8.,3.3)}) {
        const double limit=VtiCowlingSolid(g).speed_limit(bed,VtiCowlingSolid::Fixed::Frequency,w);
        assert(trapped_window(bed,w,g,limit*(1-2*whole_layer::target)));
        assert(!trapped_window(bed,w,g,limit*(1-.5*whole_layer::target)));
    }
    // A narrower window still fits at 200 s. Reference from the
    // independent determinant and derivatives at 100 digits.
    const Layers layers{water(),createIsotropicParameters(.08,1.6,1.7)};
    check(sc::rayleigh_candidate({layers,{3,3},hs},w,solid,0),
          4.129224145317745,4.09530444100226);

    // Synthetic reference below the limit, but with an untrapped fast edge.
    const std::vector<double> h{3,3};
    const Stack m(layers,h,hs);
    const auto o=sc::checked_ocean(m,w,sc::SolidSymmetry::VTI);
    // The first window is below the ordinary cap, the second is clipped.
    for (double c:{4.426,4.48}) hold(Issue::Untrapped,[&] {
        sc::rayleigh_local::match(m,o,solid,{w,0,c,{},{}});
    });
}

static void boundaries() {
    const sc::SolidGravity solid(g);
    const auto half=horizontal(4.5,8.,3.3);
    const Layers ocean{water()};
    // At the water propagation threshold the entire S derivative has
    // a removable singularity. Check the threshold and both sides.
    auto column=[&](double h) { return sc::rayleigh_candidate({ocean,{h},hs},2*M_PI,solid,0); };
    check(column(8.295315599246871),1.5000008138689276,1.4982075437895381);
    check(column(8.295323894570766),1.500000812007877,1.498207546719253);
    check(column(8.29533218989466),1.500000810146833,1.498207549648959);
    // Pressure and displacement nodes. A ratio test would lose a regular root.
    check(sc::rayleigh_candidate({ocean,{80.37524699209686},half},.06283185307179587,solid,1),
          4.1943224945668815,3.9766178772681224);
    const Layers crust{water(),horizontal(3.2,5.8,2.7)};
    check(sc::rayleigh_candidate({crust,{4.010271011213703,20},hs},2*M_PI/10,solid,1),
          4.2065813630899297,2.4022430346977177);
    hold(Issue::Missing,[&] {
        sc::rayleigh_candidate({ocean,{42.3851271424627},half},.06283185307179587,solid,1);
    });
    hold(Issue::Untrapped,[&] {
        sc::rayleigh_candidate({crust,{3,20},hs},2*M_PI/100,sc::SolidGravity(1),0);
    });
    const Layers soft{water(),createIsotropicParameters(.08,1.6,1.7)};
    auto bed=[&](int period) {
        return sc::rayleigh_candidate({soft,{3,3},hs},2*M_PI/period,solid,0);
    };
    check(bed(10),.07174956133521936,.07095666248574639);
    check(sc::rayleigh_candidate({soft,{30,3},hs},2*M_PI/10,solid,0),
          .07174956133521936,.07095666248574639);
    hold(Issue::Lost,[&]{ bed(35); });
    hold(Issue::Ambiguous,[&]{ bed(100); });
    const Layers slower{water(),createIsotropicParameters(.05,1.6,1.7)};
    auto slow=[&](int n) {
        return sc::rayleigh_candidate({slower,{3,5.2},hs},2*M_PI/35,solid,n);
    };
    hold(Issue::Count,[&]{ slow(0); });
    hold(Issue::Neighbor,[&]{ slow(1); });
}

int main() {
    refinement();
    isolation();
    inputs();
    ocean_orders();
    trapping_window();
    crust();
    overtones();
    backward_wave();
    boundaries();
}
