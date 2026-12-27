#include <disper26/api.hpp>
#include <cmath>
#include <stdexcept>

using namespace disper26::api;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_shift(double value, double expected) {
    check(std::abs(value-expected) <= 1.e-12+1.e-9*std::abs(expected),
          "Incorrect gravity phase shift");
}
}

int main() {
    const auto water = create_fluid_parameters(1.5, 1.03);
    auto crust = create_isotropic_parameters(3.2, 5.8, 2.7);
    crust.A *= 1.08;
    crust.F *= .96;
    crust.N *= 1.06;
    const auto hs = create_isotropic_parameters(4.5, 8., 3.3);
    const auto model = create_layer_cake_model({water, crust}, {3., 20.}, hs);
    int matches = 0;
    for (const auto& capability : get_capabilities(model, "Rayleigh")) {
        if (capability.operation != "gravity_phase_correction") continue;
        ++matches;
        check(capability.supported && capability.method == "analytical",
              "Unexpected gravity phase capability");
    }
    check(matches == 1, "Expected one gravity phase capability");
    const auto reference = compute_dispersion(model, 100.);
    const auto result = compute_gravity_phase_correction(reference);
    check(!reference.group_velocity() && reference.phase_velocity()==result.phase_velocity,
          "Modified the reference solution");
    check(result.region=="solid" && result.gravity==9.80665e-3 &&
          result.layer_coefficients.size()==2, "Incorrect phase correction defaults");
    // Same independent determinant derivatives as the isolated integral test.
    check_shift(result.gravity*result.layer_coefficients[0], -.000016184350203555957);
    check_shift(result.gravity*result.layer_coefficients[1], -.008314138140924681);
    check_shift(result.gravity*result.halfspace_coefficient, .005471679803546515);
    check_shift(result.delta_c, -.008314138140924681+.005471679803546515);
    const auto saved = compute_dispersion(model, 100., "Rayleigh", 0,
                                          {"phase_velocity", "group_velocity"});
    const auto all = compute_gravity_phase_correction(saved, .005, "all");
    check(all.group_velocity==saved.group_velocity().value() && all.diagnostics.mode_verified,
          "Missing verified reference speed");
    check_shift(all.delta_c, .005*result.total_coefficient);
    check_shift(all.delta_c, .005*(all.fluid_coefficient+all.solid_coefficient));
    check_shift(compute_gravity_phase_correction(saved, .005, "fluid").delta_c,
                .005*result.fluid_coefficient);
}
