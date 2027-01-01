"""Solve the Rayleigh dispersion equation with gravity at sea and on land."""
import disper26 as d26


def run():
    water = d26.create_fluid_parameters(1.5, 1.03)
    crust = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
    mantle = d26.create_isotropic_parameters(4.5, 8.0, 3.3)
    sea = d26.create_layer_cake_model([water, crust], [3., 20.], mantle)
    land = d26.create_layer_cake_model([crust], [20.], mantle)
    return {
        (site, region): d26.compute_dispersion_cowling_rayleigh(
            model, period=100., reference_mode=0, region=region)
        for site, model in (("sea", sea), ("land", land))
        for region in ("all", "fluid")
    }


def main():
    for (site, region), result in run().items():
        print(site, "gravity region:", region)
        if result.diagnostics.status == "ok":
            print(f"Reference c = {result.reference_phase_velocity:.9f} km/s")
            print(f"Direct c = {result.phase_velocity:.9f} km/s, U = {result.group_velocity:.9f} km/s")
            print("Reference mode verified:", result.reference_mode_verified)
            print("Loaded mode verified:", result.diagnostics.mode_verified)
        else:
            print("Missing:", result.diagnostics.missing_reason)
        for message in result.diagnostics.messages:
            print(message)


if __name__ == "__main__":
    main()
