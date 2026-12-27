#pragma once

#include <optional>

namespace disper26::psv::coupled {

// brents_method_with_values can stop at this residual before its interval
// reaches machine precision. At a deep-water root the scaled traction is
// asymptotic to -t/2, or (c-c_critical)/c_critical.
constexpr double brent_residual=1.e-12;

enum class Branch { Rayleigh, ExternalGravity };

// A velocity order can recur along a physical branch. The external wave also
// needs its original x = log(t), even when the stored c has rounded to g/omega.
struct Root {
    Branch branch;
    double omega;
    double c;
    std::optional<double> log_t;
    double residual;
    int evaluations;
};

struct Solution {
    Root root;
    int mode;
};

} // namespace disper26::psv::coupled
