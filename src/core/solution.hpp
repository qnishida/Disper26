#pragma once

#include "diagnostics.hpp"
#include <algorithm>
#include <mutex>

namespace disper26::api {

struct RootTraceCache {
    std::mutex mutex;
    std::vector<double> roots;
    bool mode_verified = false;
};
struct SolutionData {
    Model model, solver;
    EftInfo eft;
    double period = 0, c = 0;
    std::optional<double> u, hv;
    std::string wave;
    int mode = 0;
    Options options;
    Diagnostics diagnostics;
    double bed_residual_ppm = missing_value, root_bracket_width = missing_value;
    bool velocity_only() const { return std::isfinite(root_bracket_width); }
    std::vector<double> roots;
    std::shared_ptr<RootTraceCache> trace_cache = std::make_shared<RootTraceCache>();
};
struct Access {
    static DispersionContextData& context(DispersionContext& context);
    static Model model(ModelData d) { return Model(std::move(d)); }
    static ModeSolution solution(SolutionData d) {
        return ModeSolution(std::make_shared<const SolutionData>(std::move(d)));
    }
    static const SolutionData& solution(const ModeSolution& s) {
        if (!s.data_) throw Error("invalid_argument", "Empty solution");
        return *s.data_;
    }
};

ModeSolution::ModeSolution(std::shared_ptr<const SolutionData> d):data_(std::move(d)) {}
const EftInfo& ModeSolution::eft() const {return Access::solution(*this).eft;}
double ModeSolution::phase_velocity() const {
    const auto& d = Access::solution(*this);
    return d.c / d.eft.correction_factor;
}
std::optional<double> ModeSolution::group_velocity() const {
    const auto& d = Access::solution(*this);
    if (!d.u) return std::nullopt;
    return *d.u * d.eft.correction_factor;
}
std::optional<double> ModeSolution::hv_ratio() const {return Access::solution(*this).hv;}
double ModeSolution::period() const {return Access::solution(*this).period;}
const std::string& ModeSolution::wave() const {return Access::solution(*this).wave;}
int ModeSolution::mode() const {return Access::solution(*this).mode;}
const Model& ModeSolution::model() const {return Access::solution(*this).model;}
const Options& ModeSolution::options() const {return Access::solution(*this).options;}
const Diagnostics& ModeSolution::diagnostics() const {return Access::solution(*this).diagnostics;}
std::string ModeSolution::warning_reason() const {
    return Access::solution(*this).velocity_only() ? "bed_residual_exceeded" : "";
}
double ModeSolution::bed_residual_ppm() const {return Access::solution(*this).bed_residual_ppm;}
double ModeSolution::root_bracket_width() const {return Access::solution(*this).root_bracket_width;}

namespace detail {

inline ModeSolution missing_solution(SolutionData d, const std::string& reason,
        const std::string& message) {
    if(d.options.strict) throw Error(reason,message);
    d.c=missing_value;d.roots.clear();d.trace_cache=std::make_shared<RootTraceCache>();
    d.bed_residual_ppm=d.root_bracket_width=missing_value;
    for(auto& entry:d.diagnostics.availability) if(entry.second=="computed") {
        entry.second="missing";
        if(entry.first=="group_velocity") d.u=missing_value;
        if(entry.first=="hv_ratio") d.hv=missing_value;
    }
    d.diagnostics.status="missing";d.diagnostics.convergence="not_evaluated";
    d.diagnostics.missing_reason=reason;d.diagnostics.messages.push_back(message);
    d.diagnostics.mode_verified=false;
    std::fill(d.diagnostics.level_mode_verified.begin(),d.diagnostics.level_mode_verified.end(),false);
    d.diagnostics.accepted_level=-1;d.diagnostics.generated_level=-1;
    d.diagnostics.relative_error=missing_value;
    for(const auto& entry:d.diagnostics.availability)
        d.diagnostics.convergence_by_quantity[entry.first]=entry.second;
    return Access::solution(std::move(d));
}

inline int saved_level(const SolutionData& d, int level) {
    detail::require(level >= -1,"level must be -1 or a saved refinement level");
    if (level == -1) level=static_cast<int>(d.roots.size())-1;
    detail::require(level >= 0 && level < static_cast<int>(d.roots.size()),
                    "Requested level was not saved by the dispersion solve");
    return level;
}

} // namespace detail

} // namespace disper26::api
