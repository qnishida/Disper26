#pragma once

#include "model.hpp"
#include "../dispersion_tracking.hpp"

namespace disper26::api::detail {

// A weakly coupled mode can have an accurate velocity even when rounding
// that velocity to double precludes satisfying the bed traction equation.
// This path is entered only from a failed, counted Rayleigh search.
inline bool can_check_bed_interval(const SolutionData& d, const VelocityGridRefinement& mesh) {
    if (!is_layer_cake_kind(d.model.data().kind) || d.wave != "Rayleigh" ||
        verification_policy(d.options) == "none" || mesh.halfspace.gravity != 0. ||
        isLiquidLayer(mesh.halfspace)) return false;
    const int ocean = psv::fluid::acoustic_ocean(mesh.layers);
    return ocean > 0 && std::all_of(mesh.layers.begin()+ocean, mesh.layers.end(),
        [](const auto& p) { return !isLiquidLayer(p) && p.gravity == 0.; });
}

struct BedInterval {
    double lo, hi, residual;
};

template<class Secular, class Count>
std::optional<BedInterval> refine_bed_interval(const ModeOrderResidualFailure& initial,
        int mode, double cap, double tolerance, Secular secular, Count count) {
    double lo = initial.lo, hi = initial.hi, f_lo = initial.f_lo;
    if (!(0. < lo && lo < hi && hi <= cap) ||
        !std::isfinite(f_lo) || !std::isfinite(initial.f_hi) ||
        f_lo == 0. || initial.f_hi == 0. ||
        std::signbit(f_lo) == std::signbit(initial.f_hi)) return std::nullopt;

    // Preserve both the sign bracket and the original counts m, m+1.
    // Their transitions can differ by a few ulps. Never pursue just one
    // transition past the last joint interval.
    const auto lower_sign = [&](double f) {
        return std::signbit(f) == std::signbit(initial.f_lo);
    };
    const double target = std::min(tolerance, psv::fluid::acoustic_root_tolerance);
    for (int i=0; i<64; ++i) {
        const double mid = lo + .5*(hi-lo);
        if (!(lo < mid && mid < hi)) break;
        const double f = secular(mid);
        if (!std::isfinite(f)) return std::nullopt;
        const int n = count(mid);
        if (n != mode && n != mode+1) return std::nullopt;
        if (f == 0. || lower_sign(f) != (n == mode)) {
            if (hi-lo <= target) break;
            // The midpoint can land in the rounding neighbourhood before
            // the endpoints are close. Recheck both sides together, with
            // half the width budget reserved for endpoint rounding.
            lo = mid - .25*target;
            hi = mid + .25*target;
            if (!(lo < mid && mid < hi)) return std::nullopt;
            f_lo = secular(lo);
            const double f_hi = secular(hi);
            if (!std::isfinite(f_lo) || !std::isfinite(f_hi) || f_lo == 0. || f_hi == 0. ||
                !lower_sign(f_lo) || lower_sign(f_hi)) return std::nullopt;
            break;
        }
        if (n == mode) {
            lo = mid;
            f_lo = f;
        } else hi = mid;
    }
    if (!(hi-lo <= target && hi < cap)) return std::nullopt;

    // Probe one decade beyond the mode counter's endpoint window,
    // staying inside the original isolated bracket on both sides.
    constexpr double pad = 10.*psv::fluid::acoustic_root_tolerance;
    const double a = std::max(initial.lo, lo-pad);
    const double b = std::min(initial.hi, hi+pad);
    const double fa = secular(a), fb = secular(b);
    if (!(a < lo && hi < b) || !std::isfinite(fa) || !std::isfinite(fb) ||
        fa == 0. || fb == 0. || !lower_sign(fa) || lower_sign(fb) ||
        count(a) != mode || count(b) != mode+1 ||
        count(lo) != mode || count(hi) != mode+1) return std::nullopt;
    return BedInterval{lo, hi, std::abs(f_lo)};
}

// Agreement across the bracket is a stability check, not an error bound.
inline bool stable_bed_group(double u, double other) {
    constexpr double floor = 64.*std::numeric_limits<double>::epsilon(); // km/s
    return std::isfinite(u) && std::isfinite(other) &&
        std::abs(u-other) <= floor + 1.e-9*std::max(std::abs(u), std::abs(other));
}

inline ModeSolution check_bed_interval(SolutionData d, const VelocityGridRefinement& mesh,
                                       const ModeOrderResidualFailure& initial) {
    if (d.options.strict) throw Error("not_converged", initial.what());
    const double w = 2*M_PI/d.period;
    constexpr auto wave = WaveType::Rayleigh;
    auto& diag = d.diagnostics;
    auto secular = [&](double c) {
        return calculateDispersionPhaseValueDouble(mesh.layers, mesh.thicknesses,
                                                   mesh.halfspace, w, c, wave);
    };
    auto count = [&](double c) {
        ++diag.mode_count_evaluations;
        const auto info = calculateBranModeCountRayleighSolid(
            mesh.layers, mesh.thicknesses, mesh.halfspace, w, c);
        return info.nan_or_radiative || info.unsupported_liquid ? -1 : info.n_integer;
    };
    const auto interval = refine_bed_interval(initial, d.mode, tracking_speed_cap(mesh,wave),
                                              d.options.root_tolerance, secular, count);
    if (!interval)
        return missing_solution(std::move(d), "bed_interval_unverified",
            "Could not isolate the requested mode after the bed residual check failed");

    d.c = interval->lo;
    d.roots = {d.c};
    d.bed_residual_ppm = interval->residual;
    d.root_bracket_width = interval->hi - interval->lo;
    diag.status = "warning";
    diag.mode_verified = true;
    diag.level_mode_verified = {true};
    diag.predictors = {"mode_order"};
    ++diag.fallback_count;
    diag.fallback_reasons.push_back("bed_residual_exceeded");
    diag.messages.push_back("The bed residual check failed. Mode order was verified, "
                            "but velocity accuracy is uncertain and wavefields are unavailable");
    diag.convergence = "not_converged";
    diag.convergence_by_quantity["phase_velocity"] = diag.convergence;
    if (diag.availability.at("group_velocity") == "computed") {
        auto group = [&](double c) {
            return calculateGroupVelocityFullAD(mesh.layers, mesh.thicknesses,
                                                mesh.halfspace, w, c, wave);
        };
        const double u = group(d.c);
        if (stable_bed_group(u, group(interval->hi))) d.u = u;
        else {
            d.u = missing_value;
            diag.availability["group_velocity"] = "missing";
            diag.messages.push_back("Group velocity was unstable across the velocity interval");
        }
    }
    if (diag.availability.at("hv_ratio") == "computed") {
        d.hv = missing_value;
        diag.availability["hv_ratio"] = "missing";
    }
    for (const auto* name : {"group_velocity", "hv_ratio"}) {
        const auto& state = diag.availability.at(name);
        diag.convergence_by_quantity[name] = state == "computed" ? "not_evaluated" : state;
    }
    return Access::solution(std::move(d));
}

} // namespace disper26::api::detail
