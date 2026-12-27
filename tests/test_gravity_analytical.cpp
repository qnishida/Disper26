#include "../src/gravity/analytical.hpp"
#include <limits>

using namespace disper26::psv;
namespace kg=disper26::gravity;
constexpr double g=.00980665;

// Apply the existing relative phase target to the shift itself. Near
// zero use 1e-12 km/s, below one micrometre per second.
static void check(double x,double expected) {
    if (!(std::abs(x-expected)<=1.e-12+1.e-9*std::abs(expected)))
        throw std::runtime_error("Incorrect analytical gravity shift");
}

int main() {
    auto water=createIsotropicParameters(0.,1.5,1.03);
    auto crust=createIsotropicParameters(3.2,5.8,2.7);
    crust.c11*=1.08;
    crust.c13*=.96;
    crust.c66*=1.06;
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    const double w=2*M_PI/100,c=4.063829374324294,u=3.9939321397342;
    // Independent 85-digit determinant derivatives for gravity in the
    // fluid, finite solids and halfspace separately, multiplied by g.
    const auto v=kg::phase_sensitivity({{water,crust},{3.,20.},hs},w,c,u);
    check(g*v.fluid,-.000016184350203555957);
    check(g*v.solid_layers,-.008314138140924681);
    check(g*v.halfspace,.005471679803546515);
    check(g*v.layers.at(0),g*v.fluid);
    check(g*v.layers.at(1),g*v.solid_layers);
    const auto split=kg::phase_sensitivity(
        {{water,water,crust,crust,hs},{1.,2.,8.,12.,100.},hs},w,c,u);
    check(g*split.fluid,g*v.fluid);
    check(g*split.total(),g*v.total());
    check(g*(split.layers.at(0)+split.layers.at(1)),g*v.fluid);
    check(g*(split.layers.at(2)+split.layers.at(3)),g*v.solid_layers);
    check(g*(split.layers.at(4)+split.halfspace),g*v.halfspace);

    // The fluid and solid terms have opposite signs in this slow mode.
    const auto mud=createIsotropicParameters(.08,1.6,1.7);
    const auto slow=kg::phase_sensitivity({{water,mud},{3.,3.},hs},
        2*M_PI/10,.0709320945770901,.07093209449672354);
    check(g*slow.fluid,-.001306764101570208);
    check(g*slow.solid_layers,.002139317113324671);
    check(g*slow.halfspace,0);
    // Many short integration intervals belong to the same 3 km solid layer.
    if (slow.layers.size()!=2) throw std::runtime_error("Exposed virtual layers");
    check(g*slow.layers[1],g*slow.solid_layers);

    // A uniform dry halfspace must be invariant under translating the
    // boundary between an identical finite layer and the tail.
    auto anisotropic=hs;
    anisotropic.c11*=1.08;
    anisotropic.c13*=.96;
    anisotropic.c66*=1.06;
    // The homogeneous ordinary halfspace is nondispersive (U = c).
    // Use the independent 85-digit traction determinant and its derivative.
    constexpr double root=4.194347173061898;
    const auto bare=kg::phase_sensitivity({{},{},anisotropic},w,root,root);
    const auto deeper=kg::phase_sensitivity({{anisotropic},{70.},anisotropic},w,root,root);
    check(g*bare.halfspace,.00092173937381945707);
    check(g*bare.halfspace,g*deeper.total());
    check(bare.solid_layers,0);
    check(bare.fluid,0);
    if (!bare.layers.empty()) throw std::runtime_error("Spurious finite layer");

    // Independent 85-digit determinant derivatives, with no finite solid.
    const auto ocean=kg::phase_sensitivity({{water},{3.},anisotropic},w,
        4.185503201652454,4.176533119848101);
    check(g*ocean.fluid,-.000015027314851248914);
    check(ocean.solid_layers,0);
    check(g*ocean.halfspace,.0009815653392876081);

    // Test the quadratic scaling without squaring extreme moments in a norm.
    for (const auto& p : {hs,anisotropic}) {
        const Pair y(1.,.5);
        const double k=w/4;
        const auto base=kg::halfspace_moment(p,w,k,y);
        for (double a : {1.e80,1.e-80}) {
            const auto scaled=kg::halfspace_moment(p,w,k,a*y);
            for (int i=0;i<base.size();++i) check(scaled(i)/a/a,base(i));
        }
        try {
            kg::halfspace_moment(p,w,w/5,Pair::Zero());
            throw std::logic_error("Accepted an untrapped halfspace");
        } catch (const std::domain_error&) {}
    }
    auto unstable=anisotropic;
    unstable.c66=unstable.c11;
    try {
        kg::phase_sensitivity({{},{},unstable},w,root,root);
        throw std::logic_error("Accepted an unstable VTI halfspace");
    } catch (const std::invalid_argument&) {}

    // The product of frequency, group speed and inertia would overflow.
    const auto large=kg::normalize_sensitivity({1.e307,0,0},1.e308,40,.5);
    check(large.fluid,.005);

    try {
        kg::phase_sensitivity({{water,crust},{3.,20.},hs},w,c,u*.9);
        throw std::logic_error("Accepted inconsistent group velocity");
    } catch (const std::runtime_error&) {}
    // Invalid computed quantities must propagate as numerical failures.
    const double nan=std::numeric_limits<double>::quiet_NaN();
    for (double invalid : {0.,nan,std::numeric_limits<double>::infinity()}) {
        try {
            kg::phase_sensitivity({{water,crust},{3.,20.},hs},w,c,invalid);
            throw std::logic_error("Accepted invalid reference group velocity");
        } catch (const std::runtime_error&) {}
    }
    try {
        kg::halfspace_moment(hs,w,w/c,Pair(nan,1.));
        throw std::logic_error("Accepted nonfinite halfspace displacement");
    } catch (const std::runtime_error&) {}
    try {
        kg::phase_sensitivity({{},{},hs},std::numeric_limits<double>::max(),.5,u);
        throw std::logic_error("Accepted overflowing Rayleigh wavenumber");
    } catch (const std::runtime_error&) {}
    // Stack construction checks the lengths before the integral reads them.
    try {
        kg::phase_sensitivity({{water,crust},{3.},hs},w,c,u);
        throw std::logic_error("Accepted a layer without a thickness");
    } catch (const std::invalid_argument&) {}
    water.gravity=g;
    try {
        kg::phase_sensitivity({{water,crust},{3.,20.},hs},w,c,u);
        throw std::logic_error("Accepted loaded reference");
    } catch (const std::invalid_argument&) {}
}
