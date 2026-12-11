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
    """Recounting a saved public ModeSolution on a 5 km fast cap over an LVZ
    must preserve the solved mode index as well as the surrounding +/-1e-5
    counts when substep roundoff nudges the exiting surface zero slightly past
    z = 0 within the 1e-6 km free-surface tolerance."""
    import disper26 as api

    model = api.create_model(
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
    thicknesses = [5.0, 15.0, 20.0]
    halfspace = dp.create_isotropic_parameters(4.5, 8.0, 3.3)
    omega = 2.0 * math.pi / 0.8

    for target_mode in (16, 17):
        sol = api.compute_dispersion(model, period=0.8, wave="Rayleigh", mode=target_mode)
        assert sol.diagnostics.mode_verified
        assert api.compute_mode_count(sol) == target_mode
        c0 = sol.phase_velocity
        assert dp.compute_mode_count(layers, thicknesses, halfspace, omega, c0 - 1.0e-5, "Rayleigh") == target_mode
        assert dp.compute_mode_count(layers, thicknesses, halfspace, omega, c0 + 1.0e-5, "Rayleigh") == target_mode + 1


def test_love_halfspace_cutoff_returns_nan():
    """At c = V_SH on a homogeneous halfspace, the Love secular value must be
    NaN (not a finite FMA-rounding artifact) and match debug_mode_count."""
    halfspace = dp.create_isotropic_parameters(1.0, 1.8, 2.5)
    omega = 2.0 * math.pi
    val = dp.compute_dispersion_value([], [], halfspace, omega, 1.0, "Love")
    debug = dp.debug_mode_count([], [], halfspace, omega, 1.0, "Love")
    assert math.isnan(val), f"Expected NaN at c=Vsh cutoff, got {val}"
    assert debug["nan_or_radiative"] is True
    assert debug["status"] == "nan_or_radiative"


if __name__ == "__main__":
    test_bran_mode_count_debug_runs_on_solid_rayleigh_roots()
    test_bran_mode_count_debug_runs_on_solid_love_roots()
    test_bran_mode_count_debug_runs_on_ocean_rayleigh_roots()
    test_bran_mode_count_reports_unsupported_fluid_love_cases()
    test_bran_mode_count_cap_over_lvz_exiting_surface_crossing()
    test_recount_saved_rayleigh_cap_over_lvz_solution()
    test_love_halfspace_cutoff_returns_nan()
    print("OK")
