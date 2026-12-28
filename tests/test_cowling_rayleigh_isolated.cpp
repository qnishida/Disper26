#include "../src/psv/coupled/cowling_rayleigh_local.hpp"

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;

int main() {
    constexpr double g=.00980665;
    const double w=2*M_PI/100;
    auto water=createIsotropicParameters(0.,1.5,1.03);
    water.gravity=g;
    auto crust=createIsotropicParameters(3.2,5.8,2.7);
    crust.c11*=1.08; crust.c13*=.96; crust.c66*=1.06;
    const Layers layers{water,crust};
    const std::vector<double> h{3.,20.};
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    const Stack m(layers,h,hs);
    const auto o=sc::checked_ocean(m,w,sc::SolidSymmetry::VTI);

    // Supply the verified ordinary root. Loaded values are the independent
    // crust_horizontal reference in fixtures/vti_cowling_coupled.hpp.
    const sc::RayleighReference ref{w,0,4.0638293743242881,{},{}};
    const auto r=sc::rayleigh_local::match(m,o,sc::SolidGravity(g),ref);
    constexpr double c=4.059958531391447,u=3.990722961436686;
    if (!(r.reference.mode==0 && r.reference.c==ref.c &&
          std::abs(r.c-c)<=1.e-9*c && std::abs(r.group_velocity-u)<=1.e-9*u &&
          r.residual<=coupled::brent_residual && r.evaluations>0))
        throw std::runtime_error("Incorrect isolated Rayleigh match");

    // Use the same crust with a traction-free surface and its own ordinary root.
    const Layers land{crust};
    const std::vector<double> depth{20.};
    const Stack dry(land,depth,hs);
    const sc::rayleigh_local::DrySurface surface(dry,w);
    const sc::RayleighReference unloaded{w,0,4.072802929445358,{},{}};
    const auto d=sc::rayleigh_local::match(dry,surface,sc::SolidGravity(g),unloaded);
    if (!(std::abs(d.c-4.068867622113546)<=1.e-9*d.c &&
          std::abs(d.group_velocity-4.008516945058268)<=1.e-9*d.group_velocity &&
          d.residual<=coupled::brent_residual))
        throw std::runtime_error("Incorrect isolated free-surface match");

    auto invalid=[&](const sc::RayleighReference& bad) {
        try { sc::rayleigh_local::match(m,o,sc::SolidGravity(g),bad); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Invalid Rayleigh reference accepted");
    };
    const double nan=std::numeric_limits<double>::quiet_NaN();
    invalid({2*w,0,ref.c,{},{}});
    invalid({w,-1,ref.c,{},{}});
    for (double bad:{0.,-1.,nan,std::numeric_limits<double>::infinity()}) {
        invalid({w,0,bad,{},{}});
        invalid({w,1,ref.c,bad,{}});
        invalid({w,0,ref.c,{},bad});
    }

    try {
        sc::rayleigh_local::match(m,o,sc::SolidGravity(1.),ref);
    } catch (const sc::RayleighFailure& e) {
        if (e.issue==sc::MatchIssue::Untrapped) return 0;
        throw;
    }
    throw std::runtime_error("Untrapped Rayleigh window accepted");
}
