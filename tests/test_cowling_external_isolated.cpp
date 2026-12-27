#include "../src/psv/coupled/cowling_external_local.hpp"
#include <string_view>

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;

int main() {
    constexpr double g=.00980665;
    const double w=2*M_PI/100;
    auto water=createIsotropicParameters(0.,1.5,1.03);
    water.gravity=g;
    auto hs=createIsotropicParameters(4.5,8.,3.3);
    hs.c11*=1.08; hs.c13*=.96; hs.c66*=1.06;
    const sc::SolidGravity solid(g);

    // Independent bare_horizontal reference in fixtures/vti_cowling_coupled.hpp.
    const auto r=sc::external_candidate({{water},{3.},hs},w,solid);
    constexpr double c=.13717408063243458,u=.09299413836611932,ratio=-.02357515886137487;
    if (!(std::abs(r.c-c)<=1.e-9*c && std::abs(r.group_velocity-u)<=1.e-9*u &&
          std::abs(r.ratio-ratio)<=1.e-9*std::abs(ratio) &&
          r.residual<=coupled::brent_residual && r.evaluations>0))
        throw std::runtime_error("Incorrect isolated external candidate");

    // A change of pressure sign near the seed prevents a unique match.
    const auto soft=createIsotropicParameters(.05,1.6,1.9);
    try {
        sc::external_candidate({{water,soft},{3.,3.575},hs},w,solid);
    } catch (const sc::Failure& e) {
        if (e.reason==sc::Reason::Ambiguous &&
            std::string_view(e.what())=="Pressure changes sign near the external wave") return 0;
        throw;
    }
    throw std::runtime_error("Ambiguous external crossing accepted");
}
