#include "../src/psv/coupled/cowling_external_local.hpp"
#include "../src/validation/psv/coupled/solid_cowling.hpp"
#include "fixtures/solid_cowling_modes.hpp"
#include "fixtures/vti_cowling_propagation.hpp"
#include "fixtures/vti_cowling_coupled.hpp"
#include <iomanip>
#include <iostream>
#include <string_view>

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;

constexpr double g=.00980665;
const auto hs=createIsotropicParameters(4.5,8.,3.3);

static Material water() {
    auto p=createIsotropicParameters(0.,1.5,1.03);
    p.gravity=g;
    return p;
}

static Material rock(const double* row) {
    Material p{};
    p.c11=row[0]; p.c33=row[1]; p.c13=row[2];
    p.c44=row[3]; p.c66=row[4]; p.rho=row[5];
    return p;
}

template<class F>
static void reject(sc::Reason expected,F run,std::string_view detail={}) {
    try { run(); }
    catch (const sc::Failure& e) {
        if (e.reason==expected && (detail.empty() || e.what()==detail)) return;
        throw;
    }
    throw std::runtime_error("Unexpected external-wave acceptance");
}

// A platform can either resolve these coordinates or report loss of precision.
// References use 100 digits for the same binary64 inputs.
static void coordinate_or_hold(const Stack& m,double w,double x) {
    try {
        const auto r=sc::external_candidate(m,w,sc::SolidGravity(g));
        if (!(std::abs(r.log_t-x)<=1.e-12))
            throw std::runtime_error("Accepted an inaccurate external-wave coordinate");
    } catch (const sc::Failure& e) {
        if (e.reason!=sc::Reason::Precision) throw;
    }
}

static void check(double v,double ref,const char* message) {
    if (!(std::abs(v-ref)<=1.e-9*std::abs(ref))) {
        std::cerr<<std::setprecision(17)<<message<<" got "<<v<<", expected "<<ref<<'\n';
        throw std::runtime_error(message);
    }
}

template<class Reference>
static void compare(const sc::ExternalCandidate& r,const Reference& ref) {
    check(r.c,ref.c,"External phase velocity");
    check(r.group_velocity,ref.u,"External group velocity");
    check(r.ratio,ref.ratio,"Signed displacement / pressure");
    if (!(r.residual<=coupled::brent_residual && r.evaluations>0))
        throw std::runtime_error("Unresolved local external wave");
}

static void references() {
    for (const auto& r : reference_modes) {
        if ((r.gs!=g && r.gs!=0) || r.c>=r.gw*r.period/(2*M_PI)) continue;
        const Layers layers{water(),createIsotropicParameters(r.vs,r.vp,r.rho)};
        const std::vector<double> h{r.water,r.height};
        auto run=[&]{return sc::external_candidate({layers,h,hs},2*M_PI/r.period,sc::SolidGravity(r.gs));};
        if (r.gs==0 && r.period==500) {
            // This fluid-only control has three reference modes outside the local interval.
            reject(sc::Reason::Ambiguous,run,"No isolated external-wave root inside the search interval");
        } else {
            compare(run(),r);
        }
    }
    static_assert(std::size(beds)==std::size(modes));
    for (size_t i=0;i<std::size(beds);++i) {
        const auto& b=beds[i];
        const auto& r=modes[i];
        Layers layers{water()};
        std::vector<double> h{r.depth};
        for (int j=0;j<b.layers;++j) {
            layers.push_back(rock(b.stack[j]));
            h.push_back(b.stack[j][6]);
        }
        const auto half=rock(b.stack[b.layers]);
        const Stack m(layers,h,half);
        // Independent unit-pressure integrals check both AD components,
        // including the negative-flux and near-fold reference solutions.
        const auto a=whole_layer::ad::response(m,b.omega,b.k,b.g);
        check(a.value(),b.ratio,"Differentiated response");
        check(a.derivatives()[0],-2*b.omega*b.omega*b.i1,"Frequency partial");
        check(a.derivatives()[1],2*b.k*b.k*b.i3,"Wavenumber partial");
        if (b.g && r.gw && r.c<r.gw/b.omega)
            compare(sc::external_candidate(m,b.omega,sc::SolidGravity(b.g)),r);
        if (r.u<0) {
            const sc::Ocean o(m,b.omega);
            const sc::Wave wave(o,std::log(o.coordinate(r.c)),true);
            reject(sc::Reason::Ambiguous,[&]{sc::external_local::group(o,wave,a,1);},
                   "Expected positive external-wave group velocity");
            // Turning on solid gravity at this frequency moves the regular
            // external root about 13% in log speed from the rigid seed.
            const auto local=sc::external_candidate(m,b.omega,sc::SolidGravity(g));
            const auto ref=sc::VtiSolver(m,b.omega,VtiCowlingSolid(g)).external_gravity();
            check(local.c,ref.c,"Soft sediment with full gravity");
            check(local.group_velocity,ref.field.group_velocity,"Soft sediment group velocity");
            check(local.ratio,ref.field.response.value().ratio,"Soft sediment response");
        }
    }
}

static void differentiated_beds() {
    // A negative v with repeated coefficient doubling. The 75-digit
    // reference differentiates vti_cowling_reference.forced at fixed k and w.
    const auto soft=createIsotropicParameters(.002,1.6,1.9);
    const auto a=whole_layer::ad::response({{soft},{.529},hs},2*M_PI/10,40.25,g);
    check(a.value(),-89.7802372194622,"Soft bed response");
    check(a.derivatives()[0],-857933.1494370246,"Soft bed frequency partial");
    check(a.derivatives()[1],13742.869158863588,"Soft bed wavenumber partial");

    // A compensated value at a cutoff is insufficient to certify an AD tangent.
    for (int index : {5,9,13}) {
        const auto& b=halfspaces[index];
        const double row[]={b.a,b.c,b.f,b.l,b.n,b.rho};
        try { whole_layer::ad::response({{},{},rock(row)},b.w,b.k,b.g); }
        catch (const whole_layer::Unresolved& e) {
            if (e.reason==whole_layer::Unresolved::Reason::cancellation) continue;
            throw;
        }
        throw std::runtime_error("Ill-conditioned halfspace derivative accepted");
    }
}

static void thick_crust() {
    // crust_horizontal at 30 s in 500 m of water, kH about 91.
    // vti_cowling_reference.solve(log_t=True), derivatives and forced_moments
    // agree at 75 and 100 digits after rounding to the precision shown.
    const auto& bed=beds[1];
    const Layers layers{water(),rock(bed.stack[0])};
    const std::vector<double> h{.5,bed.stack[0][6]};
    const auto half=rock(bed.stack[1]);
    const Stack m(layers,h,half);
    const double w=2*M_PI/30;
    const auto r=sc::external_candidate(m,w,sc::SolidGravity(g));
    check(r.c,.045859462766898076,"Thick crust phase velocity");
    check(r.group_velocity,.025108310827810402,"Thick crust group velocity");
    check(r.ratio,-.005605147690614302,"Thick crust response");
    const auto a=whole_layer::ad::response(m,w,w/r.c,g);
    check(a.derivatives()[0],-1.6612715697493878e-6,"Thick crust frequency partial");
    check(a.derivatives()[1],.0056066837046910645,"Thick crust wavenumber partial");
}

static void log_refinement() {
    using sc::external_local::Sample;
    const Sample lo{-1000,3.e-15,1,2},hi{-998,-1.e-15,3,4};
    auto coordinate=[](const Sample& s) { return s.x; };
    int calls=0;
    auto sample=[&](double x) {
        ++calls;
        return Sample{x,1.e-15,5,6};
    };
    // Both residuals are small and exp(x) vanishes throughout. The first
    // secant step must preserve the signed bracket and its bed samples.
    const auto p=sc::refine_bracket(lo,hi,coordinate,sample,1);
    if (calls!=1 || p.first.x!=-998.5 || p.first.pressure!=5 ||
        p.second.x!=hi.x || p.second.displacement!=hi.displacement)
        throw std::runtime_error("Lost budgeted log bracket");
    // An exact zero at a panel edge needs no further evaluation.
    const Sample zero{-999,0,7,8};
    const auto z=sc::refine_bracket(lo,zero,coordinate,sample,80);
    if (calls!=1 || z.first.x!=zero.x || z.second.x!=zero.x)
        throw std::runtime_error("Lost sampled log zero");

    // A flat crossing can exhaust 80 trials without sufficient bisection.
    auto flat=[](double x) {
        const double y=x+.0769;
        return Sample{x,y*y*y+1.e-30*y,1,2};
    };
    const auto q=sc::refine_bracket(flat(-.08),flat(-.07),coordinate,flat,80);
    if (!(q.first.x<=-.0769 && q.second.x>=-.0769 &&
          q.second.x-q.first.x<=4*std::numeric_limits<double>::epsilon()))
        throw std::runtime_error("Unresolved flat log crossing");
}

static void deep_water() {
    const double row[]={228.096,211.2,74.44799999999998,66.825,70.8345,3.3};
    const auto half=rock(row);
    const Layers layers{water()};
    const std::vector<double> h{3};
    const Stack m(layers,h,half);
    for (double period : {5.,10.}) {
        const double w=2*M_PI/period;
        const auto r=sc::external_candidate(m,w,sc::SolidGravity(g));
        const auto ref=sc::VtiSolver(m,w,VtiCowlingSolid(g)).external_gravity();
        if (!(r.c==g/w && std::abs(r.log_t-ref.log_t.value())<=1.e-12 &&
              r.residual<=coupled::brent_residual && (period!=5 || std::exp(r.log_t)==0)))
            throw std::runtime_error("Lost deep-water log coordinate");
        check(r.group_velocity,r.c/2,"Deep-water group velocity");
        check(r.ratio,ref.field.response.value().ratio,"Deep-water seabed response");
    }
    // At 1.5 s, a single log-coordinate ulp exceeds 1e-12. Only the
    // nearest binary64 value to the independent root meets the tolerance.
    coordinate_or_hold(m,2*M_PI/1.5,-10733.755701448072);
    reject(sc::Reason::Precision,[&]{sc::external_candidate(m,2*M_PI/.1,sc::SolidGravity(g));});
}

static void limits() {
    // The water-column compliance at 100 s is much larger than this
    // stiff-bed response. Check the relative error of the response itself.
    const double ratio=-.02357515886137488;
    if (sc::external_local::resolved_response(ratio,ratio*(1+1.e-7)) ||
        sc::external_local::resolved_response(0.,0.))
        throw std::runtime_error("Unresolved bed response accepted");
    using sc::external_local::new_crossing;
    if (!new_crossing(1,1,0) || new_crossing(1,0,-1) ||
        !new_crossing(1,0,1) || !new_crossing(-1,0,-1) || !new_crossing(-1,0,0))
        throw std::runtime_error("Lost crossing beside a sampled zero");
    const double w=2*M_PI/100;
    const sc::Ocean o({{water()},{3.},hs},w);
    const double x=sc::external_local::rigid(o);
    const sc::Wave wave(o,x,true);
    // Place the dry Rayleigh root of a Poisson solid at the rigid seed.
    const double vs=wave.c/std::sqrt(2.-2./std::sqrt(3.));
    reject(sc::Reason::PressureNode,[&]{
        const auto p=createIsotropicParameters(vs,std::sqrt(3.)*vs,2.);
        sc::external_candidate({{water()},{3.},p},w,sc::SolidGravity(0));
    });
    // Choose dR/dlog(k) to cancel the fluid tangent to eleven digits.
    const sc::LoadTerms z(o,coupled::GravityPoint(o,x),x);
    const double s=.5*wave.t/(1+wave.t);
    const whole_layer::ad::Scalar flat(ratio,Eigen::Vector2d(-1,(1-1.e-11)*z.derivative/(z.rw2*s)));
    reject(sc::Reason::Ambiguous,[&]{sc::external_local::group(o,wave,flat,1);},
           "Unresolved external-wave tangent");
    auto soft=createIsotropicParameters(.05,1.6,1.7);
    auto hold=[&](double t,double h,std::string_view detail) {
        reject(sc::Reason::Ambiguous,[&]{
            sc::external_candidate({{water(),soft},{3.,h},hs},2*M_PI/t,sc::SolidGravity(g));
        },detail);
    };
    // Positive group velocity at both 54.627 and 51.177 m/s. A pressure
    // sign change separates them. Do not return either as a unique root.
    hold(35,5.2,"Pressure changes sign near the external wave");
    coordinate_or_hold({{water(),soft},{3.,5.2},hs},.21028063277040113,-8.912961952913605);
    soft=createIsotropicParameters(.05,1.6,1.9);
    hold(100,3.575,"Pressure changes sign near the external wave");
    hold(100,3.,"No isolated external-wave root inside the search interval");
    coordinate_or_hold({{water(),soft},{3.,3.6310000000000002},hs},2*M_PI/100,-2.092619458267764);
    reject(sc::Reason::Untrapped,[&]{
        sc::external_candidate({{water()},{3.},soft},2*M_PI/100,sc::SolidGravity(g));
    });
    // An analytic cancellation at Vs=1 m/s must not trigger a QR retry.
    auto ocean=water();
    ocean.gravity=.013823;
    soft=createIsotropicParameters(.001,1.6,1.9);
    soft.c11*=1.08; soft.c13*=.96; soft.c66*=1.06;
    reject(sc::Reason::Precision,[&]{
        sc::external_candidate({{ocean,soft},{.0119764,1.},hs},2*M_PI/5,sc::SolidGravity(.00285));
    });
    ocean.gravity=0;
    try { sc::external_candidate({{ocean},{3.},hs},2*M_PI/100,sc::SolidGravity(g)); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Missing fluid gravity accepted");
}

int main() {
    log_refinement();
    references();
    differentiated_beds();
    thick_crust();
    deep_water();
    limits();
}
