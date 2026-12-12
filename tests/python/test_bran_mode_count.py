"""Diagnostic AD-z bran-style mode-count checks."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for build_lib in sorted((ROOT / "build").glob("lib.*")):
    sys.path.insert(0, str(build_lib))
import disper26py as dp


def assert_aliases_agree(layers, thicknesses, halfspace, omega, c, wave, expected):
    """calculate_total_mode_count and calculate_bran_mode_count are not separate
    counters -- both reach calculateAdModeCount with the same arguments, and
    compute_mode_count (docs/naming_convention.md #4/#5/#9) is the canonical
    name for it; the calculate_* spellings are deprecated aliases. Checking
    them here keeps that true if anyone rewires one of the aliases."""
    for alias in ("compute_mode_count", "calculate_total_mode_count", "calculate_bran_mode_count"):
        got = getattr(dp, alias)(layers, thicknesses, halfspace, omega, c, wave)
        assert got == expected, f"{alias} gave {got}, calculate_mode_count gave {expected}"
    assert (dp.debug_bran_mode_count(layers, thicknesses, halfspace, omega, c, wave)["n_integer"]
            == dp.debug_mode_count_crossings(layers, thicknesses, halfspace, omega, c, wave)["n_integer"]
            == dp.debug_mode_count(layers, thicknesses, halfspace, omega, c, wave)["n_integer"])


def build_solid_model():
    l1 = dp.create_isotropic_parameters(1.0, 1.73, 2.0)
    l2 = dp.create_isotropic_parameters(1.5, 2.6, 2.2)
    l3 = dp.create_isotropic_parameters(2.2, 3.8, 2.5)
    halfspace = dp.create_isotropic_parameters(3.0, 5.2, 2.7)
    return [l1, l2, l3], [2.0, 5.0, 8.0], halfspace


def test_bran_mode_count_debug_runs_on_solid_rayleigh_roots():
    layers, thicknesses, halfspace = build_solid_model()
    omega = 2.0 * math.pi * 0.5
    roots = dp.search_roots(layers, thicknesses, halfspace, omega, 0.5, 3.0, 500, "Rayleigh")

    assert len(roots) == 10
    previous_bran = -1
    for expected_mode, c_phase in enumerate(roots):
        count = dp.calculate_mode_count(layers, thicknesses, halfspace, omega, c_phase, "Rayleigh")
        debug = dp.debug_mode_count_crossings(layers, thicknesses, halfspace, omega, c_phase, "Rayleigh")

        assert_aliases_agree(layers, thicknesses, halfspace, omega, c_phase, "Rayleigh", count)
        bran = count
        assert debug["status"] == "ok"
        assert bran == debug["n_integer"]
        assert bran == expected_mode
        assert debug["crossing_count"] == len(debug["crossings"])
        assert debug["n_integer"] == abs(debug["calibrated_signed_count"])
        assert bran >= previous_bran
        previous_bran = bran

        for crossing in debug["crossings"]:
            assert set(crossing) == {
                "layer_index",
                "local_depth_km",
                "contribution",
                "secular",
                "secular_derivative",
                "conjugate",
                "test_value",
            }
            assert crossing["contribution"] in (-1, 1)


def test_bran_mode_count_debug_runs_on_solid_love_roots():
    layers, thicknesses, halfspace = build_solid_model()
    omega = 2.0 * math.pi * 0.5
    roots = dp.search_roots(layers, thicknesses, halfspace, omega, 0.5, 3.0, 500, "Love")

    assert len(roots) > 0
    previous_bran = -1
    for expected_mode, c_phase in enumerate(roots):
        count = dp.calculate_mode_count(layers, thicknesses, halfspace, omega, c_phase, "Love")
        debug = dp.debug_mode_count_crossings(layers, thicknesses, halfspace, omega, c_phase, "Love")

        assert_aliases_agree(layers, thicknesses, halfspace, omega, c_phase, "Love", count)
        bran = count
        assert debug["status"] == "ok"
        assert bran == debug["n_integer"]
        assert bran == expected_mode
        assert debug["crossing_count"] == len(debug["crossings"])
        assert debug["n_integer"] == abs(debug["calibrated_signed_count"])
        assert bran >= previous_bran
        previous_bran = bran


def build_ocean_model():
    fluid = dp.create_fluid_parameters(1.5, 1.03)
    crust = dp.create_isotropic_parameters(2.2, 3.8, 2.5)
    halfspace = dp.create_isotropic_parameters(3.0, 5.2, 2.7)
    return [fluid, crust], [3.0, 12.0], halfspace


def test_bran_mode_count_debug_runs_on_ocean_rayleigh_roots():
    layers, thicknesses, halfspace = build_ocean_model()
    omega = 2.0 * math.pi * 0.5
    roots = dp.search_roots(layers, thicknesses, halfspace, omega, 0.5, 3.0, 500, "Rayleigh")

    assert len(roots) > 0
    previous_bran = -1
    for expected_mode, c_phase in enumerate(roots):
        count = dp.calculate_mode_count(layers, thicknesses, halfspace, omega, c_phase, "Rayleigh")
        debug = dp.debug_mode_count_crossings(layers, thicknesses, halfspace, omega, c_phase, "Rayleigh")

        assert_aliases_agree(layers, thicknesses, halfspace, omega, c_phase, "Rayleigh", count)
        bran = count
        assert debug["status"] == "ok"
        assert bran == debug["n_integer"]
        assert bran == expected_mode
        assert debug["crossing_count"] == len(debug["crossings"])
        assert debug["n_integer"] == abs(debug["calibrated_signed_count"])
        assert bran >= previous_bran
        previous_bran = bran


def test_bran_mode_count_reports_unsupported_fluid_love_cases():
    layers, thicknesses, halfspace = build_solid_model()
    omega = 2.0 * math.pi * 0.5
    c_phase = 1.5

    fluid = dp.create_fluid_parameters(1.5, 1.03)
    ocean_layers = [fluid, fluid, layers[0]]
    ocean_thicknesses = [2.0, 2.0, 5.0]
    ocean_debug = dp.debug_mode_count_crossings(ocean_layers, ocean_thicknesses, halfspace, omega, c_phase, "Love")
    assert ocean_debug["status"] == "unsupported_liquid"
    try:
        dp.calculate_mode_count(ocean_layers, ocean_thicknesses, halfspace, omega, c_phase, "Love")
        raise AssertionError("Liquid Love bran count should be unsupported")
    except RuntimeError as exc:
        assert "liquid" in str(exc)


def test_bran_mode_count_cap_over_lvz_exiting_surface_crossing():
    """High-velocity surface cap over an LVZ places an exiting crossing (+1) at
    the free surface on exact trapped-mode roots with beta_LVZ < c0 < beta_cap.
    Only entering surface crossings may be subtracted; exiting ones must stay."""
    cap = dp.create_isotropic_parameters(4.0, 6.8, 2.9)
    lvz = dp.create_isotropic_parameters(2.0, 3.6, 2.3)
    hs = dp.create_isotropic_parameters(4.5, 7.8, 3.2)
    layers = [cap, lvz]
    thicknesses = [2.0, 6.0]
    omega = 2.0 * math.pi * 0.35

    for wave in ("Love", "Rayleigh"):
        roots = dp.search_roots(layers, thicknesses, hs, omega, 1.8, 4.45, 800, wave)
        evanescent_cap_roots = [(idx, c0) for idx, c0 in enumerate(roots) if 2.0 < c0 < 3.95]
        assert len(evanescent_cap_roots) >= 2, f"Expected >=2 evanescent-cap roots for {wave}, got {roots}"

        for expected_mode, c0 in evanescent_cap_roots:
            # Polish c0 tightly so the zero sits directly on the free surface z=0.
            lo, hi = c0 - 1e-6, c0 + 1e-6
            flo = dp.compute_dispersion_value(layers, thicknesses, hs, omega, lo, wave)
            fhi = dp.compute_dispersion_value(layers, thicknesses, hs, omega, hi, wave)
            assert flo * fhi <= 0.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                fmid = dp.compute_dispersion_value(layers, thicknesses, hs, omega, mid, wave)
                if flo * fmid <= 0.0:
                    hi, fhi = mid, fmid
                else:
                    lo, flo = mid, fmid
            c_exact = 0.5 * (lo + hi)

            count_at_root = dp.calculate_mode_count(layers, thicknesses, hs, omega, c_exact, wave)
            debug = dp.debug_mode_count_crossings(layers, thicknesses, hs, omega, c_exact, wave)
            assert_aliases_agree(layers, thicknesses, hs, omega, c_exact, wave, count_at_root)
            assert debug["status"] == "ok"
            assert count_at_root == expected_mode, (
                f"{wave} mode {expected_mode} at c={c_exact:.12f}: got {count_at_root}, "
                f"debug={debug}"
            )

            dc = 1e-4
            n_below = dp.calculate_mode_count(layers, thicknesses, hs, omega, c_exact - dc, wave)
            n_above = dp.calculate_mode_count(layers, thicknesses, hs, omega, c_exact + dc, wave)
            assert n_below == expected_mode
            assert n_above == expected_mode + 1


def test_recount_saved_rayleigh_cap_over_lvz_solution():
    """Recounting saved public ModeSolutions under fast surface caps (both
    kilometer-scale and meter-scale thin layers) must preserve solved mode
    labels, surrounding +/-1e-5 counts, and steep trapped-root acceptance."""
    import disper26 as api
    import numpy as np

    model5 = api.create_model(
        [0.0, 5.0, 20.0, 40.0],
        kind="layer_cake",
        vs=[5.0, 2.0, 3.5, 4.5],
        vp=[9.0, 3.8, 6.2, 8.0],
        rho=[3.5, 2.3, 2.7, 3.3],
    )
    layers = [
        dp.create_isotropic_parameters(5.0, 9.0, 3.5),
        dp.create_isotropic_parameters(2.0, 3.8, 2.3),
        dp.create_isotropic_parameters(3.5, 6.2, 2.7),
    ]
    thicknesses5 = [5.0, 15.0, 20.0]
    halfspace = dp.create_isotropic_parameters(4.5, 8.0, 3.3)

    for period, target_mode in ((0.8, 16), (0.8, 17), (1.0, 7)):
        omega = 2.0 * math.pi / period
        sol = api.compute_dispersion(model5, period=period, wave="Rayleigh", mode=target_mode)
        assert sol.diagnostics.mode_verified
        assert api.compute_mode_count(sol) == target_mode
        c0 = sol.phase_velocity
        assert dp.compute_mode_count(layers, thicknesses5, halfspace, omega, c0 - 1.0e-5, "Rayleigh") == target_mode
        assert dp.compute_mode_count(layers, thicknesses5, halfspace, omega, c0 + 1.0e-5, "Rayleigh") == target_mode + 1

    # Subdividing the homogeneous 5 km cap into 0.0001 + 4.9999 km must preserve
    # the saved mode-7 recount, and public evaluation counters must record any
    # unsubdivided dispersion sweeps performed by the surface-endpoint check.
    model5_split = api.create_model(
        [0.0, 0.0001, 5.0, 20.0, 40.0],
        kind="layer_cake",
        vs=[5.0, 5.0, 2.0, 3.5, 4.5],
        vp=[9.0, 9.0, 3.8, 6.2, 8.0],
        rho=[3.5, 3.5, 2.3, 2.7, 3.3],
    )
    layers_split = [layers[0], layers[0], layers[1], layers[2]]
    thick_split = [0.0001, 4.9999, 15.0, 20.0]
    sol7_split = api.compute_dispersion(model5_split, period=1.0, wave="Rayleigh", mode=7)
    assert sol7_split.diagnostics.mode_verified
    assert api.compute_mode_count(sol7_split) == 7
    assert dp.compute_mode_count(layers_split, thick_split, halfspace, 2.0 * math.pi / 1.0, sol7_split.phase_velocity - 1.0e-5, "Rayleigh") == 7
    assert dp.compute_mode_count(layers_split, thick_split, halfspace, 2.0 * math.pi / 1.0, sol7_split.phase_velocity + 1.0e-5, "Rayleigh") == 8

    dp.reset_dispersion_eval_counts()
    assert dp.compute_mode_count(layers, thicknesses5, halfspace, 2.0 * math.pi / 1.0, 2.3884403887598555, "Rayleigh") == 7
    eval_counts = dp.get_dispersion_eval_counts()
    assert eval_counts["double"] == 2
    assert eval_counts["total"] == 2

    # Steep trapped Rayleigh mode 6 under a 3 km fast cap at T = 0.7 s, and
    # mode 2 at T = 1.5 s counted at a resolved +1e-10 km/s off-root speed.
    model3 = api.create_model(
        [0.0, 3.0, 18.0, 38.0],
        kind="layer_cake",
        vs=[5.0, 2.0, 3.5, 4.5],
        vp=[9.0, 3.8, 6.2, 8.0],
        rho=[3.5, 2.3, 2.7, 3.3],
    )
    f_fixed = dp.compute_dispersion_value(
        layers, [3.0, 15.0, 20.0], halfspace, 2.0 * math.pi / 0.7, 2.12099756553777, "Rayleigh"
    )
    assert math.isfinite(f_fixed) and abs(f_fixed) < 0.1
    sol6 = api.compute_dispersion(model3, period=0.7, wave="Rayleigh", mode=6)
    assert sol6.diagnostics.mode_verified
    np.testing.assert_allclose(sol6.phase_velocity, 2.12099756553777, rtol=1.0e-12, atol=0.0)
    assert api.compute_mode_count(sol6) == 6

    sol2 = api.compute_dispersion(model3, period=1.5, wave="Rayleigh", mode=2)
    assert sol2.diagnostics.mode_verified
    assert api.compute_mode_count(sol2) == 2
    assert dp.compute_mode_count(layers, [3.0, 15.0, 20.0], halfspace, 2.0 * math.pi / 1.5, 2.105550853677587, "Rayleigh") == 3

    # Thin 20 m / 60 m layer stack at T = 0.02 s: exterior zero ~4.4e-7 km past
    # the surface at c_root + 1e-5 must preserve off-root count 2 and solve mode 1.
    thin_model = api.create_model(
        [0.0, 0.02, 0.08],
        kind="layer_cake",
        vs=[4.0, 2.0, 4.5],
        vp=[6.8, 3.6, 7.8],
        rho=[2.9, 2.3, 3.2],
    )
    thin_layers = [
        dp.create_isotropic_parameters(4.0, 6.8, 2.9),
        dp.create_isotropic_parameters(2.0, 3.6, 2.3),
    ]
    thin_hs = dp.create_isotropic_parameters(4.5, 7.8, 3.2)
    omega_thin = 2.0 * math.pi / 0.02
    sol_thin = api.compute_dispersion(thin_model, period=0.02, wave="Rayleigh", mode=1)
    assert sol_thin.diagnostics.mode_verified
    np.testing.assert_allclose(sol_thin.phase_velocity, 2.684710317123274, rtol=1.0e-12, atol=0.0)
    assert api.compute_mode_count(sol_thin) == 1
    assert dp.compute_mode_count(thin_layers, [0.02, 0.06], thin_hs, omega_thin, sol_thin.phase_velocity - 1.0e-5, "Rayleigh") == 1
    assert dp.compute_mode_count(thin_layers, [0.02, 0.06], thin_hs, omega_thin, sol_thin.phase_velocity + 1.0e-5, "Rayleigh") == 2


def test_love_halfspace_cutoff_returns_nan():
    """At c = V_SH on a homogeneous halfspace, both the Love secular value and
    the mode counter must agree on radiative / NaN classification."""
    omega = 2.0 * math.pi
    for vs, vp, rho in ((1.0, 1.8, 2.5), (2.5, 4.5, 2.5)):
        halfspace = dp.create_isotropic_parameters(vs, vp, rho)
        val = dp.compute_dispersion_value([], [], halfspace, omega, vs, "Love")
        debug = dp.debug_mode_count([], [], halfspace, omega, vs, "Love")
        assert math.isnan(val), f"Expected NaN at c=Vsh={vs} cutoff, got {val}"
        assert debug["nan_or_radiative"] is True
        assert debug["status"] == "nan_or_radiative"
        try:
            dp.compute_mode_count([], [], halfspace, omega, vs, "Love")
            raise AssertionError(f"Expected radiative RuntimeError at c=Vsh={vs}")
        except RuntimeError as exc:
            assert "radiative" in str(exc) or "invalid" in str(exc)


def test_fast_cap_love_steep_roots_tight_range_and_recount():
    """Steep fast-cap-over-LVZ Love modes must satisfy the 0.1 residual limit,
    honor tight root_tolerance=1e-14 inside narrow c_range brackets, and recount
    consistently while keeping independent off-root counts."""
    import numpy as np
    import disper26 as api

    layers = [
        dp.create_isotropic_parameters(5.0, 9.0, 3.5),
        dp.create_isotropic_parameters(2.0, 3.8, 2.3),
        dp.create_isotropic_parameters(3.5, 6.2, 2.7),
    ]
    halfspace = dp.create_isotropic_parameters(4.5, 8.0, 3.3)

    def make_cap_model(h_km):
        return api.create_model(
            [0.0, h_km, h_km + 15.0, h_km + 35.0],
            kind="layer_cake",
            vs=[5.0, 2.0, 3.5, 4.5],
            vp=[9.0, 3.8, 6.2, 8.0],
            rho=[3.5, 2.3, 2.7, 3.3],
        )

    steep_cases = (
        (4.0, 0.45, 4, 2.0226834964309375),
        (4.0, 0.50, 1, 2.004416424103033),
        (4.5, 0.45, 9, 2.095619039999313),
        (5.5, 0.55, 6, 2.0685203108210155),
        (6.0, 0.50, 15, 2.358655723617073),
        (6.0, 0.55, 10, 2.183150800905541),
        (6.0, 0.60, 7, 2.109519871397879),
    )
    # Fused and separate products fall on opposite sides of the residual
    # limit for these roots. Use the full SH propagator from the same build.
    rounding_cases = (
        (6.0, 0.99, 11, 3.1613765007389887),
        (6.1, 0.50, 11, 2.179943728068079),
        (6.6, 0.65, 18, 3.3872405800645553),
        (4.0, 0.34, 19, 2.241593441169247),
    )
    for case in steep_cases + rounding_cases:
        h_km, period, mode, c_ref = case
        omega = 2.0 * math.pi / period
        model = make_cap_model(h_km)
        # Use the same depth differences as the solver, including their rounding.
        thick = list(model.thicknesses)
        args = (layers, thick, halfspace, omega, c_ref, "Love")
        f_val = dp.compute_dispersion_value(*args)
        assert math.isfinite(f_val)
        if case in rounding_cases:
            # For Love, component I24 of the full state holds -T_surface.
            f_full = dp.get_rayleigh_minors(*args)[4]
            assert math.isfinite(f_full)
            assert (abs(f_val) <= 0.1) == (abs(f_full) <= 0.1)
            if abs(f_full) > 0.1:
                continue
        else:
            assert abs(f_val) < 0.1
        sol = api.compute_dispersion(model, period=period, wave="Love", mode=mode)
        assert sol.diagnostics.mode_verified
        np.testing.assert_allclose(sol.phase_velocity, c_ref, rtol=1.0e-12, atol=0.0)
        assert dp.compute_mode_count(layers, thick, halfspace, omega, sol.phase_velocity - 1.0e-5, "Love") == mode
        assert dp.compute_mode_count(layers, thick, halfspace, omega, sol.phase_velocity + 1.0e-5, "Love") == mode + 1

    # Tight root_tolerance=1e-14 with and without a narrow supplied c_range.
    model3 = make_cap_model(3.0)
    opts_range = api.Options(
        root_tolerance=1.0e-14,
        c_range=(2.6221179249931885, 2.6221179249932205),
    )
    dp.reset_dispersion_eval_counts()
    sol_range = api.compute_dispersion(model3, period=0.7, wave="Love", mode=13, options=opts_range)
    evals_range = dp.get_dispersion_eval_counts()
    assert sol_range.diagnostics.mode_verified
    assert evals_range["double"] > 2
    assert abs(sol_range.phase_velocity - 2.6221179249932064) < 1.0e-14
    assert api.compute_mode_count(sol_range) == 13

    sol_tight = api.compute_dispersion(
        model3, period=0.7, wave="Love", mode=13, options=api.Options(root_tolerance=1.0e-14)
    )
    assert sol_tight.diagnostics.mode_verified
    assert abs(sol_tight.phase_velocity - 2.6221179249932064) < 1.0e-14
    assert api.compute_mode_count(sol_tight) == 13

    # Saved-root recount and independent off-root controls on fast-cap Love modes.
    for h_km, period, mode in ((2.0, 0.5, 8), (4.5, 0.8, 13), (6.0, 0.9, 12)):
        omega = 2.0 * math.pi / period
        thick = [h_km, 15.0, 20.0]
        sol_m = api.compute_dispersion(make_cap_model(h_km), period=period, wave="Love", mode=mode)
        assert sol_m.diagnostics.mode_verified
        assert api.compute_mode_count(sol_m) == mode
        assert dp.compute_mode_count(layers, thick, halfspace, omega, sol_m.phase_velocity - 1.0e-5, "Love") == mode
        assert dp.compute_mode_count(layers, thick, halfspace, omega, sol_m.phase_velocity + 1.0e-5, "Love") == mode + 1
    assert dp.compute_mode_count(layers, [2.0, 15.0, 20.0], halfspace, 2.0 * math.pi / 0.5, 2.095514374741189, "Love") == 9


if __name__ == "__main__":
    test_bran_mode_count_debug_runs_on_solid_rayleigh_roots()
    test_bran_mode_count_debug_runs_on_solid_love_roots()
    test_bran_mode_count_debug_runs_on_ocean_rayleigh_roots()
    test_bran_mode_count_reports_unsupported_fluid_love_cases()
    test_bran_mode_count_cap_over_lvz_exiting_surface_crossing()
    test_recount_saved_rayleigh_cap_over_lvz_solution()
    test_love_halfspace_cutoff_returns_nan()
    test_fast_cap_love_steep_roots_tight_range_and_recount()
    test_love_halfspace_cutoff_returns_nan()
    print("OK")
