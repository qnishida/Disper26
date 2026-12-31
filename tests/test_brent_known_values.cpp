#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/disper26.cpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

template <typename T, typename Func>
T legacy_brents_method(Func func, T min, T max, T tol = 1e-6,
                       int max_iter = 100) {
    T a = min;
    T b = max;
    T fa = func(a);
    T fb = func(b);
    if (fa * fb > 0) return T(-1.0);
    if (std::abs(fa) < std::abs(fb)) {
        std::swap(a, b);
        std::swap(fa, fb);
    }
    T c = a;
    T fc = fa;
    bool mflag = true;
    T s = 0;
    T fs = 0;
    T d = 0;
    for (int i = 0; i < max_iter; ++i) {
        if (std::abs(b - a) < tol) return b;
        if (std::abs(fb) < 1e-12) return b;
        if (fa != fc && fb != fc) {
            s = (a * fb * fc) / ((fa - fb) * (fa - fc)) +
                (b * fa * fc) / ((fb - fa) * (fb - fc)) +
                (c * fa * fb) / ((fc - fa) * (fc - fb));
        } else {
            s = b - fb * (b - a) / (fb - fa);
        }
        const T lower_bound = std::min((3 * a + b) / 4, b);
        const T upper_bound = std::max((3 * a + b) / 4, b);
        const bool s_outside = s < lower_bound || s > upper_bound;
        if (s_outside ||
            (mflag && std::abs(s - b) >= std::abs(b - c) / 2) ||
            (!mflag && std::abs(s - b) >= std::abs(c - d) / 2) ||
            (mflag && std::abs(b - c) < tol) ||
            (!mflag && std::abs(c - d) < tol)) {
            s = (a + b) / 2;
            mflag = true;
        } else {
            mflag = false;
        }
        fs = func(s);
        d = c;
        c = b;
        fc = fb;
        if (fa * fs < 0) {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if (std::abs(fa) < std::abs(fb)) {
            std::swap(a, b);
            std::swap(fa, fb);
        }
    }
    return b;
}

template <typename Func>
std::vector<double> legacy_search_roots(Func func, double min_c, double max_c,
                                        double step_c, double tol) {
    std::vector<double> roots;
    double c1 = min_c;
    double f1 = func(c1);
    for (double c2 = min_c + step_c; c2 <= max_c; c2 += step_c) {
        double f2 = func(c2);
        if (!std::isnan(f1) && !std::isnan(f2) && f1 * f2 < 0.0) {
            const double root = legacy_brents_method(func, c1, c2, tol);
            if (root > 0.0 && std::abs(func(root)) < 0.1) roots.push_back(root);
        }
        c1 = c2;
        f1 = f2;
    }
    if (std::abs(f1) < 1e-12 &&
        (roots.empty() || std::abs(roots.back() - c1) > 1e-4)) {
        roots.push_back(c1);
    }
    return roots;
}

// A large endpoint residual makes the first secant step round to b.
// Both orientations must probe inside the bracket, only once.
void check_stalled_bracket(double a, double b) {
    const double tol = 8 * std::numeric_limits<double>::epsilon();
    const double q = b + std::copysign(tol / 2, a - b);
    const double fa = -1.e15, fb = 1.e-4;
    std::vector<double> trials;
    auto solve = [&](double probe_value, double limit, bool restart = false) {
        trials.clear();
        auto f = [&](double x) {
            trials.push_back(x);
            if (x == a) return fa;
            if (x == q) return probe_value;
            if (x == b) return fb;
            return 0.25 - std::abs(x - b);
        };
        if (restart) {
            // The first bisection encounters an invalid solid scale after
            // the failed probe. Restarting with R must not grant a new probe.
            auto bed = [&](double x) {
                return BedBrentSample{f(x), {x == (a+b)/2 ? 0. : 1.}};
            };
            return brents_method_with_values(bed, std::min(a,b), std::max(a,b),
                BedBrentSample{a < b ? fa : fb, {1.}},
                BedBrentSample{a < b ? fb : fa, {1.}}, tol, 100, limit);
        }
        return brents_method_with_values(f, std::min(a,b), std::max(a,b),
            a < b ? fa : fb, a < b ? fb : fa, tol, 100, limit);
    };
    for (double fq : {0., -fb / 2, -fb * 2}) {
        const auto root = solve(fq, 0.1);
        require(trials == std::vector<double>{q}, "Stalled probe missed the narrow bracket");
        const bool take_q = std::abs(fq) < fb;
        require(root.root == (take_q ? q : b) && root.function_value == (take_q ? fq : fb),
                "Stalled probe lost the best root/residual pair");
    }
    const auto baseline = solve(fb, 0.);
    const auto history = trials;
    require(std::abs(baseline.root - b) == 0.25, "Expected an interior fallback root");
    solve(fb, fb);
    require(trials == history, "Probe ignored the residual limit");
    for (double fq : {fb, std::numeric_limits<double>::quiet_NaN()}) {
        const auto root = solve(fq, 0.1);
        require(trials.size() == history.size() + 1 && trials.front() == q &&
                std::equal(history.begin(), history.end(), trials.begin() + 1) &&
                root.root == baseline.root && root.function_value == baseline.function_value,
                "Failed probe changed the original Brent iteration");
    }
    const auto restarted = solve(fb, 0.1, true);
    require(std::count(trials.begin(), trials.end(), q) == 1 &&
            std::count(trials.begin(), trials.end(), (a+b)/2) == 2 &&
            restarted.root == baseline.root && restarted.function_value == baseline.function_value,
            "Seabed restart repeated the probe or changed the scalar result");
}

// The point used for interpolation need not have the better residual.
// Lock in both rankings and the pairing of each velocity with its residual.
void check_bed_ordinates() {
    using Sample = BedBrentSample;
    const auto no_trial = [](double) -> Sample {
        throw std::runtime_error("Unexpected extra Brent evaluation");
    };
    const Sample a{-.02, {1.}}, b{.08, {.01}};
    const auto width = brents_method_with_values(no_trial, 1., 2., a, b, 2.);
    const auto limit = brents_method_with_values(no_trial, 1., 2., a, b, 1.e-12, 0);
    for (auto r : {width, limit})
        require(r.root == 1. && r.function_value == a.residual,
                "Interpolation ranking leaked into endpoint selection");

    // A tiny ordinate alone cannot satisfy the residual shortcut. If
    // interpolation rounds to b, probe from the opposite, better endpoint.
    const double tol = 8 * std::numeric_limits<double>::epsilon();
    const double q = 1. + tol/2;
    std::vector<double> trials;
    auto probe = [&](double x) {
        trials.push_back(x);
        return Sample{.01, {.25}};
    };
    const auto near = brents_method_with_values(
        probe, 1., 2., a, Sample{.25, {1.e-24}}, tol, 100, .1);
    require(trials == std::vector<double>{q} && near.root == q && near.function_value == .01,
            "Seabed probe did not use the best physical residual");

    // The new left endpoint must replace the discarded point, even if
    // the latter had a smaller residual than either active endpoint.
    const auto replaced = brents_method_with_values(
        [](double) { return Sample{-.2, {.01}}; }, 1., 2.,
        Sample{-.01, {1.}}, Sample{.02, {1.}}, tol, 1);
    require(replaced.root == 2. && replaced.function_value == .02,
            "Brent retained a discarded endpoint or returned an ordinate");

    // The rescaled function is linear. Reuse both endpoint evaluations.
    trials.clear();
    auto f = [&](double x) {
        trials.push_back(x);
        return Sample{(x - 1.25) / x, {x}};
    };
    const auto root = brents_method_with_values(
        f, 1., 2., Sample{-.25, {1.}}, Sample{.375, {2.}}, 1.e-12);
    require(trials == std::vector<double>{1.25} && root.root == 1.25 &&
            root.function_value == 0., "Secant used the varying solid scale");
}

void check_bed_restart() {
    using Sample = BedBrentSample;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const auto residual = [](double x) { return x - 1.25; };
    for (double invalid : {0., -1., nan, tiny, std::numeric_limits<double>::infinity()}) {
        std::vector<double> trials;
        auto f = [&](double x) {
            trials.push_back(x);
            return Sample{residual(x), {1.}};
        };
        const auto r = brents_method_with_values(
            f, 1., 2., Sample{-.25, {invalid}}, Sample{.75, {2.}}, 1.e-12);
        require(trials == std::vector<double>{1.25} && r.root == 1.25 &&
                r.function_value == 0., "Invalid endpoint scale did not reuse the bracket");
    }
    // When both bed components reverse, the first trial must use R.
    std::vector<double> trials;
    auto linear = [&](double x) {
        trials.push_back(x);
        return Sample{residual(x), {1.}};
    };
    const auto reversed = brents_method_with_values(
        linear, 1., 2., Sample{-.25, {3., false, false}},
        Sample{.75, {1., true, true}}, 1.e-12);
    require(trials == std::vector<double>{1.25} && reversed.root == 1.25,
            "Reversing bed state changed the original interpolation");

    trials.clear();
    auto skipped_scale = [&](double x) {
        trials.push_back(x);
        return Sample{residual(x), {0.}};
    };
    const auto r = brents_method_with_values(
        skipped_scale, 1., 2., Sample{-.25, {3.}}, Sample{.75, {1.}}, 1.e-12);
    require(trials == std::vector<double>{1.5, 1.25} &&
            r.root == 1.25 && r.function_value == 0.,
            "Invalid trial scale did not restart with the original residuals");
}

}  // namespace

int main() {
    check_bed_ordinates();
    check_bed_restart();
    check_stalled_bracket(1., 2.);
    check_stalled_bracket(2., 1.);
    const auto mesh_node_root = searchRoots([](double x) {return x - 1.75;},
                                          1., 1.8, .25);
    require(mesh_node_root == std::vector<double>{1.75}, "Lost exact last interior root");
    const auto polynomial = [](double x) {
        return (x - 1.23) * (x - 1.87);
    };

    int legacy_count = 0;
    const auto legacy_func = [&](double x) {
        ++legacy_count;
        return polynomial(x);
    };
    const auto legacy_roots = legacy_search_roots(
        legacy_func, 0.5, 2.5, 0.25, 1e-10);

    int optimized_count = 0;
    const auto optimized_func = [&](double x) {
        ++optimized_count;
        return polynomial(x);
    };
    const auto optimized_roots = searchRoots(
        optimized_func, 0.5, 2.5, 0.25, 1e-10);

    require(optimized_roots == legacy_roots,
            "searchRoots changed the returned roots");
    require(optimized_roots.size() == 2, "expected two accepted brackets");
    require(legacy_count - optimized_count ==
                3 * static_cast<int>(optimized_roots.size()),
            "searchRoots did not save three evaluations per accepted bracket");

    int legacy_brent_count = 0;
    const auto counted_legacy = [&](double x) {
        ++legacy_brent_count;
        return polynomial(x);
    };
    const double legacy_root = legacy_brents_method(
        counted_legacy, 1.0, 1.5, 1e-12, 100);

    int compatible_count = 0;
    const auto counted_compatible = [&](double x) {
        ++compatible_count;
        return polynomial(x);
    };
    const double compatible_root = brents_method(
        counted_compatible, 1.0, 1.5, 1e-12, 100);
    require(compatible_root == legacy_root,
            "legacy brents_method wrapper changed the root");
    require(compatible_count == legacy_brent_count,
            "legacy brents_method wrapper changed evaluation count");

    int known_count = 0;
    const auto counted_known = [&](double x) {
        ++known_count;
        return polynomial(x);
    };
    const double fa = counted_known(1.0);
    const double fb = counted_known(1.5);
    const auto result = brents_method_with_values(
        counted_known, 1.0, 1.5, fa, fb, 1e-12, 100);
    require(result.root == legacy_root, "known-value Brent changed the root");
    require(result.function_value == polynomial(result.root),
            "known-value Brent did not return final fb");
    require(legacy_brent_count - known_count == 0,
            "known-value Brent core changed iteration evaluations");

    const auto no_bracket = brents_method_with_values(
        polynomial, 0.0, 0.5, polynomial(0.0), polynomial(0.5), 1e-10, 100);
    require(no_bracket.root == -1.0,
            "known-value Brent changed the unbracketed sentinel");

    int nan_count = 0;
    const auto nan_func = [&](double x) {
        ++nan_count;
        return x >= 0.9 && x <= 1.1
            ? std::numeric_limits<double>::quiet_NaN()
            : x - 1.0;
    };
    const auto nan_roots = searchRoots(nan_func, 0.5, 1.5, 0.2, 1e-10);
    require(nan_roots.empty(), "searchRoots changed NaN-gap handling");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    require(brents_method_with_values(polynomial, 0., 1., nan, 0.01).root < 0.,
            "Nonfinite bracket endpoint accepted");
    require(brents_method_with_values([nan](double) { return nan; },
            0., 1., -0.01, 0.01).root < 0., "Nonfinite trial point accepted");
    const auto last = searchRoots([](double x) { return x - 4.499; },
                                  1., 4.5, 3.5 / 200., 1e-10);
    require(last.size() == 1 && std::abs(last.front() - 4.499) < 1e-10,
            "Root lost in final scan interval");

    const auto pole = [](double x) { return 1.0 / (x - 1.23); };
    require(searchRoots(pole, 0.5, 2.0, 0.25, 1e-10).empty(),
            "cached residual accepted a pole");
    const auto exhausted = brents_method_with_values(
        polynomial, 1.0, 1.5, polynomial(1.0), polynomial(1.5), 1e-12, 0);
    require(exhausted.root == legacy_brents_method(polynomial, 1.0, 1.5, 1e-12, 0) &&
            exhausted.function_value == polynomial(exhausted.root),
            "iteration limit changed the returned root/residual pair");

    std::cout << "Brent known-endpoint tests passed: roots="
              << optimized_roots.size() << " evaluations_saved="
              << legacy_count - optimized_count << '\n';
    return 0;
}
