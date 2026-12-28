#pragma once

// Internal adapter. Keep the ordinary dispersion interface out of the
// whole-layer propagator and the local determinant search.
#include "dispersion_interface.hpp"
#include "psv/coupled/cowling_rayleigh_local.hpp"

namespace disper26::psv::coupled::solid_cowling {

namespace rayleigh_local {

inline RayleighReference reference(const Stack& m,double omega,int mode) {
    if (mode<0 || mode>=std::numeric_limits<int>::max()-1)
        throw std::invalid_argument("Invalid ordinary Rayleigh mode");
    // The ordinary search may probe all the way to its shear-speed cap.
    // At zero gravity test that cap with k=1, including oblique VTI cutoffs.
    if (!vti_cowling::Polynomial(m.hs,ordinary_cap(m),1,0).trapped())
        throw RayleighFailure(MatchIssue::Count,"Ordinary cap outside the trapped VTI sheet",0);
    VelocityGridRefinement grid{m.layers,m.h,m.hs};
    for (int i=0;i<m.first;++i) grid.layers[i].gravity=0;
    const Stack ordinary(grid.layers,grid.thicknesses,grid.halfspace);
    auto root=[&](int n) -> std::optional<double> {
        try {
            // Start near the upper end so the existing count search can
            // reach both ends of its velocity range even for a soft bed.
            const double c=find_dispersion_root_by_mode_order(
                grid,omega,WaveType::Rayleigh,n,brent_residual,.9*m.hs.vs(),{});
            if (coupled_mode_index(ordinary,omega,c)==n) return c;
        } catch (const ModeOrderRootNotFound&) {
            // Only the upper neighbor may be absent below the ordinary cap.
            if (n>mode) return std::nullopt;
            if (n==mode)
                throw RayleighFailure(MatchIssue::Missing,"No ordinary Rayleigh reference",0);
        } catch (const std::runtime_error&) {
            // A failed count or polish does not prove absence.
        }
        if (n==mode)
            throw RayleighFailure(MatchIssue::Count,"Unverified ordinary Rayleigh mode",0);
        throw RayleighFailure(MatchIssue::Neighbor,"Unverified ordinary Rayleigh neighbor",0);
    };
    RayleighReference ref{omega,mode,root(mode).value(),{},{}};
    if (mode>0) ref.lower=root(mode-1);
    ref.upper=root(mode+1);
    return ref;
}

} // namespace rayleigh_local

// Mode numbers always refer to the corresponding gravity-free
// stack. Never add a first-order correction to this direct calculation.
inline RayleighCandidate rayleigh_candidate(const Stack& m,double omega,
                                            SolidGravity solid,int mode) {
    if (m.first==0) {
        const rayleigh_local::DrySurface surface(m,omega);
        return rayleigh_local::match(m,surface,solid,rayleigh_local::reference(m,omega,mode));
    }
    const Ocean o=checked_ocean(m,omega,SolidSymmetry::VTI);
    return rayleigh_local::match(m,o,solid,rayleigh_local::reference(m,omega,mode));
}

} // namespace disper26::psv::coupled::solid_cowling
