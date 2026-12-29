#pragma once

#include "model.hpp"
#include "../api_backend.hpp"

namespace disper26::api::detail {

inline void ensure_mode_verified(const ModeSolution& s) {
    const auto& a=Access::solution(s);
    if(!std::isfinite(a.c)) throw Error("missing_solution","Cannot compute from a missing dispersion solution");
    if(a.velocity_only())
        throw Error("bed_residual_exceeded",
            "Only velocities and mode count are available after a bed residual warning");
    if(a.diagnostics.mode_verified) return;
    auto& cache=*a.trace_cache;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if(cache.mode_verified) return;
    std::vector<double> prefix;
    for(size_t level=0;level<a.roots.size();++level) {
        const auto refined=mesh(a.solver,static_cast<int>(level));
        const double stored=a.roots[level];
        const double checked=find_dispersion_root_by_mode_order(refined,2*M_PI/a.period,
            parseWaveType(a.wave),a.mode,a.options.root_tolerance,stored,prefix);
        const double tolerance=std::max(8*a.options.root_tolerance,
            64*std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(stored)));
        if(!std::isfinite(checked) || std::abs(checked-stored)>tolerance)
            throw Error("mode_mismatch","Tracked root does not match the requested mode; saved solution was not changed");
        prefix.push_back(stored);
    }
    cache.mode_verified=true;
}

} // namespace disper26::api::detail
