"""Check the mode index and accuracy warnings for a weakly coupled Rayleigh wave."""
import disper26 as d26


def run():
    water = d26.create_fluid_parameters(1.5, 1.03)
    cap = d26.create_isotropic_parameters(1.2, 2.9, 2.15)
    sediment = d26.create_isotropic_parameters(0.35, 2.05, 2.)
    rock = d26.create_isotropic_parameters(3.2, 5.6, 2.7)
    model = d26.create_layer_cake_model([water, cap, sediment], [0.5, 3., 2.], rock)
    solution = d26.compute_dispersion(
        model, period=4., outputs=("phase_velocity", "group_velocity", "hv_ratio"))

    # Request only phase speed to isolate the strict seabed check.
    try:
        d26.compute_dispersion(model, period=4., options=d26.Options(strict=True))
    except d26.Error as error:
        if error.code != "not_converged":
            raise
        return solution, error.code
    return solution, "ok"


def main():
    solution, strict_status = run()
    diagnostics = solution.diagnostics
    print("Status:", diagnostics.status, "mode verified:", diagnostics.mode_verified)
    print("Phase convergence:", diagnostics.convergence_by_quantity["phase_velocity"])
    print("Output availability:", diagnostics.availability)
    if solution.warning_reason == "bed_residual_exceeded":
        print("Phase and group speeds have uncertain accuracy. Neither diagnostic bounds the error.")
        print("This solution cannot be used for derived calculations.")
        print("Weighted mismatch (ppm):", solution.bed_residual_ppm)
        print("Bracket width (km/s):", solution.root_bracket_width)
    elif diagnostics.status == "missing":
        print("Missing:", diagnostics.missing_reason)
    print("Strict phase-only solve:", strict_status)


if __name__ == "__main__":
    main()
