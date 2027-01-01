"""Predict a Rayleigh phase speed from first-order gravity coefficients."""
import numpy as np

import disper26 as d26


def run():
    water = d26.create_fluid_parameters(1.5, 1.03)
    crust = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
    mantle = d26.create_isotropic_parameters(4.5, 8.0, 3.3)
    sea = d26.create_layer_cake_model([water, crust], [3., 20.], mantle)
    reference = d26.compute_dispersion(sea, period=100., mode=0)
    correction = d26.compute_gravity_phase_correction(reference, region="all")

    # Reuse the coefficients (s) for a different gravity profile (km/s²).
    delta_profile = (np.dot(correction.layer_coefficients, [0.00980, 0.00981])
                     + correction.halfspace_coefficient * 0.00990)
    return correction, delta_profile


def main():
    correction, delta_profile = run()
    c0 = correction.phase_velocity
    print("Water and crust coefficients (s):", correction.layer_coefficients)
    print("Halfspace coefficient (s):", correction.halfspace_coefficient)
    print(f"Gravity-free c (km/s): {c0:.9f}")
    print(f"First-order c, uniform gravity (km/s): {c0 + correction.delta_c:.9f}")
    print(f"First-order c, variable gravity (km/s): {c0 + delta_profile:.9f}")


if __name__ == "__main__":
    main()
