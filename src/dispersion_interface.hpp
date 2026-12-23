#pragma once

// Python-independent adapters shared by language bindings.
#include "disper26.cpp"
#include "romberg_engine.hpp"
#include "velocity_grid.hpp"
#include <optional>
#include <sstream>
#include <utility>

inline int calculateAdModeCount(
    const std::vector<PhysicalParameters<double>>& layers,
    const std::vector<double>& thicknesses,
    const PhysicalParameters<double>& halfSpaceParams,
    double omega,
    double phaseVelocity,
    WaveType type
) {
    BranModeCountResult info;
    if (type == WaveType::Love) {
        info = calculateBranModeCountLoveSolid(
            layers, thicknesses, halfSpaceParams, omega, phaseVelocity);
    } else {
        info = calculateBranModeCountRayleighSolid(
            layers, thicknesses, halfSpaceParams, omega, phaseVelocity);
    }
    if (info.unsupported_liquid) {
        throw std::runtime_error("calculate_total_mode_count currently does not support liquid Love models or unsupported liquid transitions.");
    }
    if (info.nan_or_radiative) {
        throw std::runtime_error("calculate_total_mode_count encountered a radiative or invalid halfspace state.");
    }
    return info.n_integer;
}

// Keep explicitly requested AD operations separate from forward evaluation.
inline double forward_group_velocity(const std::vector<PhysicalParameters<double>>& layers,
        const std::vector<double>& thicknesses,const PhysicalParameters<double>& hs,
        double omega,double c,WaveType type) {
    using namespace disper26::cowling;
    if (type==WaveType::Rayleigh && gravity_range(layers,hs,omega,c))
        return gravity_energy({layers,thicknesses,hs},omega,c).groupVelocity_Energy;
    return calculateGroupVelocityFullAD(layers,thicknesses,hs,omega,c,type);
}

inline double dispersion_velocity_floor(const VelocityGridRefinement& mesh,
        WaveType type,double omega,double ordinary_floor,
        double prediction=std::numeric_limits<double>::infinity()) {
    using namespace disper26::cowling;
    if (type!=WaveType::Rayleigh || !cowling_ocean(mesh.layers,mesh.halfspace))
        return ordinary_floor;
    const Stack m(mesh.layers,mesh.thicknesses,mesh.halfspace);
    // The provisional floor can exceed a valid slow sediment mode.
    // Keep the local window open around a supplied root or prediction.
    return std::min({ordinary_floor,Ocean(m,omega).lower(m),0.5*prediction});
}

// Certify a single coupled mode using independent off-root evaluations.
// Shrink the interval near neighbouring modes and the trapped-wave cap.
inline std::optional<int> coupled_mode_index(const disper26::psv::Stack& m,
                                             double w,double c) {
    auto count=[&](double v) {
        return calculateAdModeCount(m.layers,m.h,m.hs,w,v,WaveType::Rayleigh);
    };
    auto secular=[&](double v) {
        return calculateDispersionPhaseValueDouble(m.layers,m.h,m.hs,w,v,WaveType::Rayleigh);
    };
    for (double dc=std::min(1.e-5*c,.5*(m.hs.vs()-c));
         dc>64*std::numeric_limits<double>::epsilon()*c;dc*=.5) {
        const int lo=count(c-dc), hi=count(c+dc);
        const double a=secular(c-dc), b=secular(c+dc);
        if (lo>=0 && hi==lo+1 && std::isfinite(a) && std::isfinite(b) &&
            std::signbit(a)!=std::signbit(b)) return lo;
    }
    return std::nullopt;
}

// Distinguish a proven absence below the trapped-wave cap from numerical
// failures. Existing low-level callers still receive a runtime_error.
struct ModeOrderRootNotFound : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template<class Function>
inline std::optional<double> polish_count_bracket_root(
    Function&& dispersion, double lo, double hi, double f_lo, double f_hi,
    double tolerance, double& best_residual, bool polish_to_ulp = false
) {
    if (!std::isfinite(f_lo) || !std::isfinite(f_hi) ||
        !(f_lo == 0.0 || f_hi == 0.0 || std::signbit(f_lo) != std::signbit(f_hi)))
        return std::nullopt;
    const double two_ulp = 2.0 * std::numeric_limits<double>::epsilon()
        * std::max({1.0, std::abs(lo), std::abs(hi)});
    const double four_ulp = 2.0 * two_ulp;
    const double tolerance_floor = polish_to_ulp ? four_ulp : two_ulp;
    double brent_tolerance = polish_to_ulp
        ? tolerance_floor
        : std::max(four_ulp, std::min(tolerance, 1.0e-8));
    for (int attempt = 0; attempt < 10; ++attempt) {
        auto refined = brents_method_with_values(
            dispersion, lo, hi, f_lo, f_hi, brent_tolerance, 100);
        double residual = std::abs(refined.function_value);
        if (std::isfinite(refined.root) && refined.root >= lo && refined.root <= hi &&
            std::isfinite(residual)) {
            best_residual = std::min(best_residual, residual);
            if (!polish_to_ulp && residual > kAdaptiveResidualLimit &&
                brent_tolerance <= four_ulp && f_lo != 0.0 &&
                refined.function_value != 0.0) {
                // On a steep evanescent cap where overflow rescaling clamps
                // |f| to 1 outside a few-ULP window, inspect the adjacent ULPs
                // across the sign change at the machine-precision floor.
                const double dir =
                    (std::signbit(refined.function_value) == std::signbit(f_lo))
                        ? hi : lo;
                double probe = refined.root;
                for (int u = 0; u < 6; ++u) {
                    const double nxt = std::nextafter(probe, dir);
                    if (nxt == probe || nxt < lo || nxt > hi) break;
                    probe = nxt;
                    const double f_probe = dispersion(probe);
                    if (!std::isfinite(f_probe)) break;
                    const double r_probe = std::abs(f_probe);
                    best_residual = std::min(best_residual, r_probe);
                    if (r_probe < residual) {
                        refined.root = probe;
                        refined.function_value = f_probe;
                        residual = r_probe;
                    }
                    if (r_probe <= kAdaptiveResidualLimit &&
                        (f_probe == 0.0 || std::signbit(f_probe) == std::signbit(f_lo))) {
                        break;
                    }
                }
            }
            if (residual <= kAdaptiveResidualLimit) {
                const double root = refined.root;
                if (!polish_to_ulp &&
                    refined.function_value != 0.0 && f_lo != 0.0 &&
                    std::signbit(refined.function_value) != std::signbit(f_lo)) {
                    // For Love roots (!polish_to_ulp), landing even 0.5-1 ULP on
                    // the upper-velocity (branch + 1) side of the secular zero
                    // pushes an exiting crossing in a thick evanescent cap past
                    // the free surface during an independent saved-root recount.
                    // Step or tighten within [lo, root] to the lower-velocity
                    // 1-ULP sign-change endpoint whenever it also satisfies the
                    // secular residual limit.
                    const double prev1 = std::nextafter(root, lo);
                    if (prev1 >= lo && prev1 < root) {
                        const double f_prev1 = dispersion(prev1);
                        if (std::isfinite(f_prev1)) {
                            if (f_prev1 == 0.0 ||
                                std::signbit(f_prev1) == std::signbit(f_lo)) {
                                if (std::abs(f_prev1) <= kAdaptiveResidualLimit) {
                                    best_residual = std::min(best_residual, std::abs(f_prev1));
                                    return prev1;
                                }
                                return root;
                            }
                            double sub_lo = std::max(lo, root - 2.0 * brent_tolerance);
                            double f_sub_lo = (sub_lo == lo) ? f_lo : dispersion(sub_lo);
                            double sub_hi = prev1;
                            double f_sub_hi = f_prev1;
                            if (!std::isfinite(f_sub_lo) ||
                                (f_sub_lo != 0.0 &&
                                 std::signbit(f_sub_lo) != std::signbit(f_lo))) {
                                if (std::isfinite(f_sub_lo)) {
                                    sub_hi = sub_lo;
                                    f_sub_hi = f_sub_lo;
                                }
                                sub_lo = lo;
                                f_sub_lo = f_lo;
                            }
                            const auto tight = brents_method_with_values(
                                dispersion, sub_lo, sub_hi, f_sub_lo, f_sub_hi, two_ulp, 100);
                            if (std::isfinite(tight.root) &&
                                tight.root >= sub_lo && tight.root <= sub_hi &&
                                std::isfinite(tight.function_value)) {
                                double cand_lo = tight.root;
                                double f_cand_lo = tight.function_value;
                                for (int u = 0; u < 6 && f_cand_lo != 0.0 &&
                                     std::signbit(f_cand_lo) != std::signbit(f_lo); ++u) {
                                    const double nxt = std::nextafter(cand_lo, sub_lo);
                                    if (!(nxt >= sub_lo && nxt < cand_lo)) break;
                                    const double f_nxt = dispersion(nxt);
                                    if (!std::isfinite(f_nxt)) break;
                                    cand_lo = nxt;
                                    f_cand_lo = f_nxt;
                                }
                                if ((f_cand_lo == 0.0 ||
                                     std::signbit(f_cand_lo) == std::signbit(f_lo)) &&
                                    std::abs(f_cand_lo) <= kAdaptiveResidualLimit) {
                                    best_residual = std::min(best_residual, std::abs(f_cand_lo));
                                    return cand_lo;
                                }
                                if (std::abs(tight.function_value) <= kAdaptiveResidualLimit) {
                                    best_residual = std::min(best_residual, std::abs(tight.function_value));
                                    return tight.root;
                                }
                            }
                        }
                    }
                }
                return root;
            }
        }
        if (brent_tolerance <= tolerance_floor) break;
        const double next = std::max(tolerance_floor, 0.1 * brent_tolerance);
        if (!(next < brent_tolerance)) break;
        brent_tolerance = next;
    }
    return std::nullopt;
}

// --- GRID Mode Romberg Acceleration Wrapper ---
// Thin adapter: builds the shared root/U/HV callbacks for a refiner producing
// VelocityGridRefinement meshes and runs the single Romberg core loop.
inline double find_dispersion_root_by_mode_order(
    const VelocityGridRefinement& grid,
    double omega,
    WaveType type,
    int branch,
    double tolerance,
    double c_guess,
    const std::vector<double>& root_history,
    int* mode_count_evaluations = nullptr
) {
    if (branch < 0) {
        throw std::invalid_argument("branch must be nonnegative");
    }

    auto shear_speed = [type](const PhysicalParameters<double>& parameter) {
        const double modulus =
            type == WaveType::Love ? parameter.c66 : parameter.c44;
        if (!(parameter.rho > 0.0) || modulus < 0.0
            || (type == WaveType::Love && !(modulus > 0.0))) {
            throw std::runtime_error(
                "branch-indexed Romberg root search encountered an unsupported "
                "density or shear modulus");
        }
        return std::sqrt(modulus / parameter.rho);
    };
    double minimum_speed = shear_speed(grid.halfspace);
    for (const auto& layer : grid.layers) {
        minimum_speed = std::min(minimum_speed, shear_speed(layer));
    }
    const double c_min = dispersion_velocity_floor(
        grid,type,omega,std::max(0.05, 0.7 * minimum_speed));
    const double c_max = 0.9995 * shear_speed(grid.halfspace);
    if (!(c_max > c_min)) {
        throw std::runtime_error(
            "branch-indexed Romberg root search has an empty velocity window");
    }

    auto count = [&](double phase_velocity) {
        if (mode_count_evaluations) ++*mode_count_evaluations;
        return calculateAdModeCount(
            grid.layers, grid.thicknesses, grid.halfspace,
            omega, phase_velocity, type);
    };
    const double anchor = std::clamp(c_guess, c_min, c_max);
    double lo = anchor;
    double hi = anchor;
    int count_lo = count(anchor);
    int count_hi = count_lo;
    double half_width = std::max(1.0e-4 * anchor, 1.0e-8);
    if (root_history.size() >= 2) {
        half_width = std::max(
            half_width,
            8.0 * std::abs(
                root_history[root_history.size() - 1]
                - root_history[root_history.size() - 2]));
    }

    for (int attempt = 0;
         attempt < 16 && !(count_lo <= branch && count_hi > branch);
         ++attempt, half_width *= 2.0) {
        if (count_lo > branch) {
            lo = std::max(c_min, anchor - half_width);
            count_lo = count(lo);
        }
        if (count_hi <= branch) {
            hi = std::min(c_max, anchor + half_width);
            count_hi = count(hi);
        }
        if ((lo <= c_min && count_lo > branch)
            || (hi >= c_max && count_hi <= branch)) {
            break;
        }
    }
    // The rigid-bed estimate is only a starting point. Expand downwards
    // when the coupled mode lies below it, including a soft sediment cap.
    if (type==WaveType::Rayleigh && disper26::cowling::cowling_ocean(grid.layers,grid.halfspace)) {
        while (count_lo>branch && lo>std::numeric_limits<double>::epsilon()*c_max) {
            lo=std::min(c_min,lo*.5);
            count_lo=count(lo);
        }
        if (count_hi<=branch && hi<c_max) {
            hi=c_max;
            count_hi=count(hi);
        }
    }
    if (!(count_lo <= branch && count_hi > branch)) {
        std::ostringstream message;
        message << "mode-order branch " << branch
                << " is outside the Romberg refinement velocity window "
                << "(local bracket counts " << count_lo << "--" << count_hi << ")";
        if (hi >= c_max && count_hi <= branch)
            throw ModeOrderRootNotFound(message.str());
        throw std::runtime_error(message.str());
    }

    auto dispersion = [&](double phase_velocity) {
        return calculateDispersionPhaseValueDouble(
            grid.layers, grid.thicknesses, grid.halfspace,
            omega, phase_velocity, type);
    };

    const double relative_tolerance = std::max(
        std::min(tolerance, 1.0e-8),
        64.0 * std::numeric_limits<double>::epsilon());
    const double count_bracket_relative_tolerance = std::max(
        1.0e-5, std::sqrt(relative_tolerance));
    const double count_bracket_tolerance =
        count_bracket_relative_tolerance * c_max;
    const double early_polish_tolerance = std::min(tolerance, 1.0e-12);
    int early_handoff_attempts = 0;
    double next_early_handoff_width = std::numeric_limits<double>::infinity();

    // Once [lo, hi] isolates a single mode jump (branch -> branch + 1), attempt
    // an early Brent solve and verify the candidate with a narrow certificate
    // bracket [lo_cert, hi_cert] of width <= count_bracket_tolerance.  If the
    // secular endpoints do not bracket a valid root or the certificate fails
    // (e.g., due to a pole or multiple zeros), tighten [lo, hi] with any
    // obtained counts and seamlessly continue the mode-count bisection loop.
    while (hi - lo > count_bracket_tolerance) {
        if (count_lo == branch && count_hi == branch + 1 &&
            early_handoff_attempts < 3 &&
            (hi - lo) > 4.0 * count_bracket_tolerance &&
            (hi - lo) <= next_early_handoff_width) {
            ++early_handoff_attempts;
            next_early_handoff_width = 0.25 * (hi - lo);
            const double f_lo_early = dispersion(lo);
            const double f_hi_early = dispersion(hi);
            double early_residual = std::numeric_limits<double>::infinity();
            if (std::isfinite(f_lo_early) && std::isfinite(f_hi_early) &&
                (f_lo_early == 0.0 || f_hi_early == 0.0 ||
                 std::signbit(f_lo_early) != std::signbit(f_hi_early))) {
                if (const auto cand = polish_count_bracket_root(
                        dispersion, lo, hi, f_lo_early, f_hi_early,
                        early_polish_tolerance, early_residual,
                        type == WaveType::Rayleigh)) {
                    const double half_cert = 0.5 * count_bracket_tolerance;
                    const double lo_cert = std::max(lo, *cand - half_cert);
                    const double hi_cert = std::min(hi, *cand + half_cert);
                    if (lo_cert < *cand && *cand < hi_cert) {
                        const double f_lo_cert =
                            (lo_cert == lo) ? f_lo_early : dispersion(lo_cert);
                        const double f_hi_cert =
                            (hi_cert == hi) ? f_hi_early : dispersion(hi_cert);
                        if (std::isfinite(f_lo_cert) && std::isfinite(f_hi_cert) &&
                            (f_lo_cert == 0.0 || f_hi_cert == 0.0 ||
                             std::signbit(f_lo_cert) != std::signbit(f_hi_cert))) {
                            const int c_lo =
                                (lo_cert == lo) ? count_lo : count(lo_cert);
                            if (c_lo == branch) {
                                const int c_hi =
                                    (hi_cert == hi) ? count_hi : count(hi_cert);
                                if (c_hi == branch + 1) {
                                    return *cand;
                                }
                                if (c_hi <= branch && hi_cert > lo) {
                                    lo = hi_cert;
                                    count_lo = c_hi;
                                    continue;
                                }
                                if (hi_cert < hi) {
                                    hi = hi_cert;
                                    count_hi = c_hi;
                                }
                                if (lo_cert > lo) {
                                    lo = lo_cert;
                                    count_lo = c_lo;
                                }
                                continue;
                            }
                            if (c_lo < branch && lo_cert > lo) {
                                lo = lo_cert;
                                count_lo = c_lo;
                                continue;
                            }
                            if (c_lo > branch && lo_cert < hi) {
                                hi = lo_cert;
                                count_hi = c_lo;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        const double mid = 0.5 * (lo + hi);
        const int count_mid = count(mid);
        if (count_mid <= branch) {
            lo = mid;
            count_lo = count_mid;
        } else {
            hi = mid;
            count_hi = count_mid;
        }
    }

    // Expansion and bisection retain the count at each current endpoint.
    // Reuse those exact evaluations for the one-branch certificate.
    if (count_lo != branch || count_hi != branch + 1) {
        std::ostringstream message;
        message << "mode-order branch " << branch
                << " is ambiguous on the Romberg refinement mesh "
                << "(bracket counts " << count_lo << "--" << count_hi << ")";
        throw std::runtime_error(message.str());
    }

    const double f_lo = dispersion(lo);
    const double f_hi = dispersion(hi);
    double best_brent_residual = std::numeric_limits<double>::infinity();
    if (std::isfinite(f_lo) && std::isfinite(f_hi) && f_lo * f_hi <= 0.0) {
        // Brent's velocity-interval tolerance does not by itself guarantee
        // the absolute secular-residual contract used by trace consumers.
        // A steep, otherwise valid Love root can have an accurate phase
        // velocity but |f(c)| > 0.1 when the interval stops at 1e-9 km/s.
        // Preserve the ordinary result when it already satisfies the shared
        // contract; otherwise polish inside the same one-branch count bracket
        // by one decimal decade at a time.  Never move to another branch.
        if (const auto root = polish_count_bracket_root(dispersion,lo,hi,
                f_lo,f_hi,tolerance,best_brent_residual,
                type == WaveType::Rayleigh)) return *root;
    }
    // Near a tangential Love root the secular function can touch zero without
    // changing sign.  The AD-z count still supplies the one-branch bracket;
    // accept only an endpoint whose residual is far below the established
    // adaptive-scan residual limit (0.1), rather than switching roots.
    constexpr double endpoint_residual_limit = 1.0e-6;
    if (std::isfinite(f_lo) && std::abs(f_lo) <= endpoint_residual_limit
        && (!std::isfinite(f_hi) || std::abs(f_lo) <= std::abs(f_hi))) {
        return lo;
    }
    if (std::isfinite(f_hi) && std::abs(f_hi) <= endpoint_residual_limit) {
        return hi;
    }

    // The integer-count jump and the secular zero can be slightly offset on
    // a finite refinement mesh.  In that case retain the nearest-root
    // candidate only when it lies inside the same narrow branch-confirmation
    // band used by ForwardEngine (3e-4 relative) around this one-branch count
    // bracket.  This handles a tangential/offset Love root without accepting
    // an arbitrary neighboring mode.
    const double candidate = find_dispersion_root_adaptive(
        grid.layers, grid.thicknesses, grid.halfspace, omega, c_guess,
        type, tolerance, root_history, 0.0, c_guess);
    const double candidate_residual = std::abs(dispersion(candidate));
    const double bracket_offset = candidate < lo
        ? lo - candidate
        : (candidate > hi ? candidate - hi : 0.0);
    const double confirmation_tolerance =
        3.0e-4 * std::max(1.0, std::abs(candidate));
    if (std::isfinite(candidate) && candidate > 0.0
        && std::isfinite(candidate_residual)
        && candidate_residual < kAdaptiveResidualLimit
        && bracket_offset <= confirmation_tolerance) {
        return candidate;
    }
    std::ostringstream message;
    message << "mode-order branch " << branch
            << " count bracket does not bracket a finite secular root "
            << "(c=" << lo << "--" << hi
            << ", f=" << f_lo << "--" << f_hi;
    if (std::isfinite(best_brent_residual)) {
        message << ", best Brent residual=" << best_brent_residual;
    }
    message << ")";
    throw std::runtime_error(message.str());
}

template <typename Refiner>
RombergResult compute_dispersion_romberg_result_from_refiner(
    Refiner&& refiner,
    double period,
    std::string wave_type_str,
    double c_guess,
    int max_steps,
    double tolerance,
    bool phase_only = false,
    bool adaptive_root_scan = true,
    double initial_root_window_frac = 0.0,
    int extrapolate_start_level = 0,
    std::optional<int> branch = std::nullopt,
    int minimum_trace_level = 0,
    std::optional<double> root_tolerance = std::nullopt
) {
    WaveType type = WaveType::Rayleigh;
    if (wave_type_str == "Love" || wave_type_str == "love") type = WaveType::Love;

    const double effective_root_tolerance = root_tolerance.value_or(tolerance);
    if (root_tolerance.has_value() &&
        (!(effective_root_tolerance > 0.0) ||
         !std::isfinite(effective_root_tolerance))) {
        throw std::invalid_argument(
            "root_tolerance must be finite and positive");
    }

    auto find_root = [type, effective_root_tolerance, adaptive_root_scan,
                      initial_root_window_frac,
                      initial_branch_anchor = c_guess, branch](
        const VelocityGridRefinement& grid,
        double omega_val,
        double c_guess_val,
        const std::vector<double>& c_history
    ) -> double {
        if (branch.has_value()) {
            return find_dispersion_root_by_mode_order(
                grid, omega_val, type, *branch, effective_root_tolerance,
                c_guess_val, c_history);
        }
        if (adaptive_root_scan) {
            return find_dispersion_root_adaptive(
                grid.layers, grid.thicknesses, grid.halfspace, omega_val, c_guess_val,
                type, effective_root_tolerance, c_history,
                initial_root_window_frac,
                initial_branch_anchor);
        }
        return find_dispersion_root_near_by_scan(
            grid.layers, grid.thicknesses, grid.halfspace, omega_val, c_guess_val, type,
            effective_root_tolerance);
    };

    auto calc_group_vel = [type](
        const VelocityGridRefinement& grid,
        double omega_val,
        double c_val
    ) -> double {
        return forward_group_velocity(grid.layers, grid.thicknesses, grid.halfspace, omega_val, c_val, type);
    };

    auto calc_hv = [type](
        const VelocityGridRefinement& grid,
        double omega_val,
        double c_val
    ) -> double {
        if (type == WaveType::Love) return std::numeric_limits<double>::quiet_NaN();
        if (disper26::cowling::gravity_range(grid.layers,grid.halfspace,omega_val,c_val))
            return disper26::cowling::ellipticity(
                {grid.layers,grid.thicknesses,grid.halfspace},omega_val,c_val);
        Eigen::Matrix<double, 5, 1> seabedState;
        seabedState.setZero();
        auto res = calculateDispersionFunction(
            grid.layers, grid.thicknesses, grid.halfspace, omega_val, c_val, type,
            NormalizationMode::Vertical, &seabedState
        );
        bool topIsLiquid = (!grid.layers.empty() && isLiquidLayer(grid.layers[0]));
        return topIsLiquid ? calculateHVRatio(seabedState) : calculateHVRatio(res);
    };

    RombergResult result = compute_with_romberg_core(
        refiner, period, c_guess,
        find_root, calc_group_vel, calc_hv,
        max_steps, tolerance, phase_only, extrapolate_start_level,
        minimum_trace_level
    );

    return result;
}

template <typename Refiner>
std::tuple<double, double, double, int, double> compute_dispersion_romberg_from_refiner(
    Refiner&& refiner,
    double period,
    std::string wave_type_str,
    double c_guess,
    int max_steps,
    double tolerance,
    bool phase_only = false,
    bool adaptive_root_scan = true,
    double initial_root_window_frac = 0.0,
    int extrapolate_start_level = 0,
    std::optional<int> branch = std::nullopt
) {
    RombergResult result = compute_dispersion_romberg_result_from_refiner(
        std::forward<Refiner>(refiner), period, std::move(wave_type_str),
        c_guess, max_steps, tolerance, phase_only, adaptive_root_scan,
        initial_root_window_frac, extrapolate_start_level, branch, 0);

    return std::make_tuple(
        result.phase_velocity,
        result.group_velocity,
        result.hv_ratio,
        result.converged_level,
        result.relative_error
    );
}
