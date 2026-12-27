#include "../src/cowling_rayleigh.hpp"
#include <cmath>
#include <stdexcept>

using namespace disper26::psv;
namespace sc=disper26::psv::coupled::solid_cowling;

int main() {
    // The ordinary reference must unload every water layer in a private copy.
    constexpr double g=.00980665;
    const double w=2*M_PI/100;
    auto water=createIsotropicParameters(0.,1.5,1.03);
    const auto crust=createIsotropicParameters(3.2,5.8,2.7);
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    water.gravity=0.;
    const Layers ordinary{water,water,crust};
    water.gravity=g;
    const Layers loaded{water,water,crust};
    const std::vector<double> h{1.,2.,20.};
    const Stack m(loaded,h,hs),reference(ordinary,h,hs);
    const sc::SolidGravity no_solid_gravity(0.);
    const auto ray=sc::rayleigh_candidate(m,w,no_solid_gravity,0);
    if (!(ray.reference.mode==0 && !ray.reference.lower && !ray.reference.upper &&
          coupled::coupled_mode_index(reference,w,ray.reference.c)==0 &&
          coupled::coupled_mode_index(m,w,ray.c)==1))
        throw std::runtime_error("Incorrect ordinary reference for a loaded water column");

    // At 5 s the first overtone has two neighbors on the ordinary stack.
    // The loaded phase order below is specific to this model and period.
    const double omega=2*M_PI/5;
    const auto overtone=sc::rayleigh_candidate(m,omega,no_solid_gravity,1);
    const auto& ref=overtone.reference;
    if (!(ref.mode==1 && ref.lower && ref.upper &&
          coupled::coupled_mode_index(reference,omega,*ref.lower)==0 &&
          coupled::coupled_mode_index(reference,omega,ref.c)==1 &&
          coupled::coupled_mode_index(reference,omega,*ref.upper)==2 &&
          coupled::coupled_mode_index(m,omega,overtone.c)==2))
        throw std::runtime_error("Incorrect ordinary neighbors for the Rayleigh overtone");
    if (loaded[0].gravity!=g || loaded[1].gravity!=g)
        throw std::runtime_error("Rayleigh lookup modified the caller's water column");
}
