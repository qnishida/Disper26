"""Signed seabed D/P and its sensitivity to sediment shear speed."""
import math

import disper26.lowlevel as ll
from disper26.lowlevel import compliance


def run(sediment_vs=0.65):
    """Use the same bed for a 100 s external wave and a 10 s Rayleigh wave."""
    sediment = ll.create_isotropic_parameters(sediment_vs, 2.0, 1.9)
    crust = ll.create_isotropic_parameters(3.2, 5.8, 2.7)
    mantle = ll.create_isotropic_parameters(4.5, 8.0, 3.3)
    thicknesses = [3.0, 0.8, 12.0]  # Water, sediment and crust in km.
    depths = [0.0, 0.4, 0.8, 4.0, 12.8, 20.0]  # Below the seabed.
    compute = compliance.compute_kernels_variational_layer_cake

    water = ll.create_fluid_parameters(1.5, 1.03, gravity=0.00980665)
    external = compute([water, sediment, crust], thicknesses, mantle, 2*math.pi/100,
                       branch="external_gravity", depths=depths)

    # Use the coupled acoustic root for this model and frequency.
    acoustic = ll.create_fluid_parameters(1.5, 1.03)
    args = ([acoustic, sediment, crust], thicknesses, mantle, 2*math.pi/10)
    speed, = ll.search_roots(*args, 2.5, 3.0, 500, "Rayleigh")
    rayleigh = compute(*args, branch="rayleigh", phase_velocity=speed, depths=depths)
    return external, rayleigh


def main():
    for result in run():
        branch = result["diagnostics"]["branch"]
        print(f"{branch}  c = {result['phase_velocity']:.8f} km/s  "
              f"D/P = {result['dp_ratio']:.8f} km/GPa  "
              f"-k D/P = {result['normalized_compliance']:.8f} 1/GPa")
        # Column 0 holds the Vs derivative at fixed Vp and density.
        print("Depth below bed (km)    Layer    Vs kernel (s/GPa/km)")
        sensitivity = result["point_kernels"]["dp_ratio"][:, 0]
        for depth, layer, value in zip(result["depth"], result["layer_index"], sensitivity):
            print(f"{depth:20.2f} {layer:8d} {value:22.8e}")
        print("Integrated Vs derivatives (s/GPa)")
        for name, value in zip(("sediment", "crust", "mantle"),
                               result["layer_kernels"]["dp_ratio"][:, 0]):
            print(f"{name:>20} {value:22.8e}")


if __name__ == "__main__":
    main()
