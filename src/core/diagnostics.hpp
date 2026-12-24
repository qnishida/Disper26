#pragma once

#include "../api.hpp"
#include <cmath>
#include <set>

namespace disper26::api::detail {

inline void require(bool ok, const char* message) {
    if (!ok) throw Error("invalid_argument", message);
}
inline void require(bool ok, const std::string& message) {
    if (!ok) throw Error("invalid_argument", message);
}
[[noreturn]] inline void unsupported(const std::string& message) {
    throw Error("unsupported", message);
}
inline void positive(double x, const std::string& name) {
    require(std::isfinite(x) && x > 0, name + " must be finite and positive");
}

inline void check_options(const Options& o) {
    require(o.max_steps >= 0 && o.max_steps <= 12 && o.max_levels >= 0 && o.max_levels <= 12,
            "refinement limits must be between 0 and 12");
    require(o.num_sub_layers > 0, "num_sub_layers must be positive");
    positive(o.tolerance, "tolerance"); positive(o.root_tolerance, "root_tolerance");
    positive(o.derivative_tolerance, "derivative_tolerance");
    if (o.c_guess) positive(*o.c_guess, "c_guess");
    require(o.start == "long" || o.start == "short", "start must be long or short");
    if(o.c_range) {
        positive(o.c_range->first,"c_range lower bound");
        positive(o.c_range->second,"c_range upper bound");
        require(o.c_range->first < o.c_range->second,"c_range lower bound must be smaller than upper bound");
    }
    if(o.verify) require(*o.verify=="none" || *o.verify=="endpoints" || *o.verify=="every",
        "verify must be none, endpoints or every");
    require(!(o.verify && o.verify_mode),"Specify verify or verify_mode, not both");
    if(o.on_violation) require(*o.on_violation=="fallback" || *o.on_violation=="error" || *o.on_violation=="missing",
        "on_violation must be fallback, error or missing");
    require(o.backend == "dual" || o.backend == "vector" || o.backend == "vector_dyn", "Unknown backend");
    require(o.integration == "auto" || o.integration == "analytical" || o.integration == "trapezoidal", "Unknown integration method");
}
inline Diagnostics diagnostic(std::string method, const Options& o) {
    Diagnostics d; d.method = std::move(method);
    d.backend = d.method.rfind("variational_ad",0)==0 ? o.backend : "native";
    return d;
}
enum class ConvergenceCheck { Refinement, KernelLevels, DispersionTrace };
inline void finish(Diagnostics& d, bool strict,
                   ConvergenceCheck check = ConvergenceCheck::Refinement) {
    for(const auto& entry:d.availability) if(!d.convergence_by_quantity.count(entry.first))
        d.convergence_by_quantity[entry.first]=entry.second=="computed"?d.convergence:entry.second;
    std::string kernel_context;
    if (d.convergence == "not_converged") {
        d.status = "warning";
        if (check == ConvergenceCheck::Refinement) {
            d.messages.push_back("Refinement limit reached before requested tolerance");
        } else {
            kernel_context = check == ConvergenceCheck::DispersionTrace
                ? " on the accepted dispersion trace ending at level "
                : " at the accepted gradient level ";
            kernel_context += std::to_string(d.accepted_level);
            d.messages.push_back("Kernel gradients did not meet derivative_tolerance" + kernel_context);
        }
    }
    if (strict && d.convergence != "converged") {
        std::string message = "Requested accuracy was not established";
        for (const auto& entry : d.convergence_by_quantity) {
            if (entry.second == "not_evaluated")
                message += "; " + entry.first + " has no independent error estimate";
            else if (entry.second == "not_converged")
                message += "; " + entry.first + (kernel_context.empty()
                    ? " did not converge within the refinement limit"
                    : " did not meet derivative_tolerance" + kernel_context);
        }
        throw Error("not_converged", message + " (" + d.convergence + ")");
    }
}

inline std::set<std::string> outputs(const std::vector<std::string>& out) {
    require(!out.empty(), "outputs must not be empty"); std::set<std::string> o;
    for (const auto& s:out) {
        require(s=="phase_velocity" || s=="group_velocity" || s=="hv_ratio", "Unknown output: "+s);
        require(o.insert(s).second, "Duplicate output: "+s);
    }
    return o;
}

} // namespace disper26::api::detail
