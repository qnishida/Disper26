#pragma once

#include <stdexcept>
#include <vector>

struct BranCrossingInfo {
    int layer_index = -1;
    // Cumulative height above the halfspace top; a single global coordinate
    // so crossings from different layers can be compared and deduplicated.
    double local_depth_km = 0.0;
    int contribution = 0;
    double secular = 0.0;
    double secular_derivative = 0.0;
    double conjugate = 0.0;
    double test_value = 0.0;
};

struct BranModeCountResult {
    int n_integer = -1;
    int signed_count = 0;
    int initial_signed_count = 0;
    int calibrated_signed_count = 0;
    bool unsupported_liquid = false;
    bool unsupported_love = false;
    bool nan_or_radiative = false;
    std::vector<BranCrossingInfo> crossings;
};

inline int checked_mode_count(const BranModeCountResult& info) {
    if (info.unsupported_liquid) {
        throw std::runtime_error("calculate_total_mode_count currently does not support liquid Love models or unsupported liquid transitions.");
    }
    if (info.nan_or_radiative) {
        throw std::runtime_error("calculate_total_mode_count encountered a radiative or invalid halfspace state.");
    }
    return info.n_integer;
}
