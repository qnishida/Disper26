#pragma once

#include <optional>

namespace disper26::psv::coupled {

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
