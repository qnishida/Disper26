#include "../src/psv/coupled/cowling_common.hpp"
#include "../src/psv/solid/cowling_halfspace.hpp"
#include "../src/psv/solid/halfspace_moment.hpp"
#include <stdexcept>
#include <type_traits>

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;
using sc::SolidSymmetry;

static_assert(!std::is_convertible_v<double,sc::SolidGravity>);
static_assert(std::is_copy_assignable_v<sc::SolidGravity>);

static void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F>
static void invalid(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid Cowling input accepted");
}

static void check_coordinate(const fluid::Ocean& o,bool underflow) {
    const double x=coupled::incompressible_seed(o);
    const coupled::GravityPoint p(o,x);
    const sc::Wave wave(o,x,true);
    const sc::LoadTerms load(o,p,x);
    require(wave.c==p.c && wave.log_t==x && (wave.t==0)==underflow,"Fluid coordinate mismatch");
    if (underflow)
        require(p.c==o.critical && std::exp(p.loge)==0,"Expected deep-water underflow");
    const double slope=p.fluid_slope(o,x);
    require(std::abs(load.derivative/load.rw2-slope)<=1.e-9*std::abs(slope),"Load derivative mismatch");

    // D/P from the external-wave equation must cancel the bed traction
    // in the independently formed water row, including when exp(x) is zero.
    const double ratio=(load.e-load.a)/load.rw2;
    require(std::abs(load.residual(1.,ratio))<=1.e-12,"Nonzero load residual");
    require(std::abs(wave.secular(o,Vec(ratio,-1.,0.,0.)))<=1.e-12,"Nonzero bed traction");
}

static void check_partial_load(const fluid::Ocean& o) {
    // At t=1 the unscaled fluid term is nu*coth(nu*h) - g/c^2.
    // Evaluate the normalized residual independently at 85 digits for
    // T=100 s, h=3 km, half loading and D/P=-2 km/GPa.
    const sc::LoadTerms load(o,coupled::GravityPoint(o,0.),0.);
    require(std::abs(load.residual(.5,-2.)+.69306123325609526)<=1.e-12,
            "Incorrect partial-load residual");

    // Stress the scaled sum separately. The unscaled denominator overflows.
    auto large=load;
    large.e=0.;
    large.a=.75*std::numeric_limits<double>::max();
    large.rw2=.5*std::numeric_limits<double>::max();
    require(std::abs(large.residual(.5,-2.)+.2)<=1.e-12,"Incorrect scaled residual");
}

static void check_halfspace(const Material& p,double w,double g) {
    // The two rate calculations must agree in the isotropic limit.
    const double k=w/4.;
    const auto iso=isotropic_cowling::halfspace(p,w,k,g,true);
    vti_cowling::check_wave(p,w,k);
    const auto vti=vti_cowling::halfspace(p,w,k,g,true);
    require(iso.z.isApprox(vti.z,1.e-12),"Halfspace impedance mismatch");
    Pair u(8.,-4.);
    int power=0;
    cowling::rescale(u,power);
    require(power==3 && u==Pair(1.,-.5),"Incorrect displacement scaling");
    const Mat m=cowling::tail_moment(p,iso,k,u);
    require(m.isApprox(cowling::tail_moment(p,vti,k,u),1.e-12),"Halfspace moment mismatch");
}

int main() {
    constexpr double g=.00980665;
    const double w=2*M_PI/100.;
    auto water=createIsotropicParameters(0.,1.5,1.03);
    auto hs=createIsotropicParameters(4.5,8.,3.3);
    check_halfspace(hs,w,0.);
    check_halfspace(hs,w,g);
    for (double bad : {-g,std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        invalid([&] { (void)sc::SolidGravity(bad); });
        invalid([&] { isotropic_cowling::halfspace(hs,w,w/4.,bad,true); });
        invalid([&] { vti_cowling::halfspace(hs,w,w/4.,bad,true); });
    }
    const auto unloaded=sc::checked_ocean({{water},{3.},hs},w,SolidSymmetry::Isotropic);
    require(unloaded.g==0 && !sc::Wave(unloaded,4.).log_t,"Unexpected fluid gravity");
    invalid([&] { sc::Wave(unloaded,-1.,true); });
    invalid([&] { coupled::GravityPoint(unloaded,0.); });
    invalid([&] { coupled::incompressible_seed(unloaded); });
    water.gravity=g;
    const auto ocean=sc::checked_ocean({{water},{3.},hs},w,SolidSymmetry::Isotropic);
    check_coordinate(ocean,false);
    check_partial_load(ocean);
    hs.c11*=1.08;
    check_coordinate(sc::checked_ocean({{water,water},{1.,2.},hs},2*M_PI/5.,SolidSymmetry::VTI),true);
    invalid([&] { sc::checked_ocean({{water},{3.},hs},w,SolidSymmetry::Isotropic); });
    invalid([&] { sc::checked_ocean({{},{},hs},w,SolidSymmetry::VTI); });
    auto other=water;
    other.gravity=0;
    invalid([&] { sc::checked_ocean({{water,other},{1.,2.},hs},w,SolidSymmetry::VTI); });
    hs.gravity=g;
    invalid([&] { sc::checked_ocean({{water},{3.},hs},w,SolidSymmetry::VTI); });
    require(sc::SolidGravity(0.).value()==0. && sc::SolidGravity(g).value()==g,"Solid gravity changed");
}
