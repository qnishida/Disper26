#include <disper26/api.hpp>
#include <iomanip>
#include <iostream>

int main() {
    namespace d26 = disper26::api;
    const auto layer = d26::create_isotropic_parameters(3., 5.2, 2.5);
    const auto halfspace = d26::create_isotropic_parameters(4.5, 8., 3.3);
    auto earth = d26::create_layer_cake_model({layer}, {10.}, halfspace);
    std::cout << std::fixed << std::setprecision(3)
              << d26::compute_dispersion(earth, 5.).phase_velocity() << " km/s\n";
}
