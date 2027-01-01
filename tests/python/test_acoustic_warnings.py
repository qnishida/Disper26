"""Verified velocity intervals for modes trapped beneath an elastic cap."""

import itertools
import math
import warnings
from types import SimpleNamespace

from mpmath import mp
import pytest

import disper26 as d26
import disper26.lowlevel as low
import disper26py as raw
from vti_cowling_reference import Solid, basis, generator, match, water


# A midpoint can fall between the sign and count transitions.
# Depending on rounding, the ordinary double-precision check can also pass.
ROUNDING_CASE = (.5, (3., 1.8, 3.5, 2.15), (1., .35, 2.05, 2.), (3.2, 5.6, 2.7),
                 3., 0, .7406538260)


# (water depth, cap and buried layer (h, Vs, Vp, rho), halfspace, period,
#  mode, phase speed seed). The third mode oscillates in the water.
CASES = [
    (.5, (3., 1.2, 2.9, 2.15), (2., .35, 2.05, 2.), (3.2, 5.6, 2.7),
     4., 0, .3911449226),
    (.1, (1., 1.2, 2.9, 2.15), (2., .35, 2.05, 2.), (3.2, 5.6, 2.7),
     2., 0, .3568938860),
    (4., (20., 3.45, 6., 2.7), (6., 2.4, 5., 2.5), (4.5, 8., 3.3),
     2., 2, 2.6756586202),
    ROUNDING_CASE,
]


def stack(case, api, slices=1):
    depth, cap, buried, hs = case[:4]
    ocean = api.create_fluid_parameters(1.5, 1.03)
    iso = api.create_isotropic_parameters
    return ([ocean]*slices + [iso(*cap[1:]), iso(*buried[1:])],
            [depth/slices]*slices + [cap[0], buried[0]], iso(*hs))


def reference(case):
    """Independent full-state determinant and its implicit derivative."""
    layers, heights, hs = stack(case, low)
    fluid = layers[0]

    def rock(p):
        return Solid(*map(mp.mpf, (p.c11, p.c33, p.c13, p.c44, p.c66, p.rho)))

    with mp.workdps(95):
        model = SimpleNamespace(water_density=mp.mpf(fluid.rho), water_depth=heights[0],
                                water_speed=mp.sqrt(mp.mpf(fluid.c33)/fluid.rho))
        omega = mp.mpf(2*math.pi/case[4])

        def determinant(w, k):
            y = basis(rock(hs), w, k, 0)
            for i in (2, 1):
                y = mp.expm(heights[i]*generator(rock(layers[i]), w, k, 0))*y
            b = match(y, water(model, w, k, 0))
            return b[0, 0]*b[1, 1] - b[1, 0]*b[0, 1]

        seed = mp.mpf(case[6])
        f = lambda c: determinant(omega, omega/c)
        # Scale out growth through the cap before the absolute residual test.
        scale = max(abs(f(seed-1e-8)), abs(f(seed+1e-8)))
        c = mp.findroot(lambda x: f(x)/scale, (seed-1e-8, seed+1e-8), tol=mp.mpf("1e-60"))
        k = omega/c
        u = -mp.diff(lambda x: determinant(omega, x), k) / mp.diff(
            lambda x: determinant(x, k), omega)
        return float(c), float(u)


@pytest.mark.parametrize("case", CASES)
def test_buried_waveguide(case):
    t, mode = case[4:6]
    c, u = reference(case)
    model = d26.create_layer_cake_model(*stack(case, d26))
    args = (*stack(case, low), 2*math.pi/t)
    for delta in (1e-8, 1e-11):
        speeds = [c-delta, c+delta]
        assert [low.compute_mode_count(*args, v) for v in speeds] == [mode, mode+1]
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("error")
        warnings.simplefilter("always", d26.ConvergenceWarning)
        s = d26.compute_dispersion(model, period=t, mode=mode,
                                   outputs=("phase_velocity", "group_velocity", "hv_ratio"))
    diag = s.diagnostics
    assert diag.mode_verified and diag.level_mode_verified == [True]
    assert abs(s.phase_velocity-c) <= 1e-12
    assert s.group_velocity == pytest.approx(u, rel=1e-9)
    assert diag.convergence_by_quantity["group_velocity"] == "not_evaluated"
    assert math.isnan(diag.relative_error)
    residual = abs(raw.compute_dispersion_value(*args, s.phase_velocity, "Rayleigh"))
    if case == ROUNDING_CASE and diag.status == "ok":
        assert not emitted and not s.warning_reason
        assert residual <= .1
        assert diag.convergence_by_quantity["phase_velocity"] == "converged"
        assert math.isfinite(s.hv_ratio) and diag.availability["hv_ratio"] == "computed"
        assert math.isnan(s.bed_residual_ppm) and math.isnan(s.root_bracket_width)
        # An ordinary root can round to either side of the count jump.
        sides = [low.compute_mode_count(*args, s.phase_velocity+dc) for dc in (-1e-11, 1e-11)]
        assert sides == [mode, mode+1]
        return

    assert diag.status == "warning" and s.warning_reason == "bed_residual_exceeded"
    assert any(issubclass(w.category, d26.ConvergenceWarning) and
               "bed residual" in str(w.message) for w in emitted)
    assert diag.convergence_by_quantity["phase_velocity"] == "not_converged"
    assert d26.compute_mode_count(s) == mode
    assert math.isnan(s.hv_ratio) and diag.availability["hv_ratio"] == "missing"
    assert 0 < s.root_bracket_width <= 1e-12
    assert math.isfinite(s.bed_residual_ppm) and s.bed_residual_ppm == residual
    if case == ROUNDING_CASE:
        # The warning records failure of the original solve. The lower
        # endpoint saved after recovery can have a smaller residual.
        assert low.compute_mode_count(*args, s.phase_velocity+s.root_bracket_width) == mode+1
        with pytest.raises(d26.Error) as exc:
            d26.compute_dispersion(model, period=t, mode=mode, options=d26.Options(strict=True))
        assert exc.value.code == "not_converged"
    else:
        assert s.bed_residual_ppm > .1


@pytest.mark.filterwarnings("ignore:The bed residual check failed")
def test_buried_mode_count_grid():
    # Inspect both sides independently of the saved label. The mix of
    # ordinary and warned roots can depend on floating-point rounding.
    for water_depth, cap, h, vs, thickness, t in itertools.product(
            (.1, .5, 1., 3.), (1.2, 1.8), (1., 2., 3., 4., 5., 6.),
            (.35, .65, .9), (1., 2.), (2., 3., 4.)):
        case = (water_depth, (h, cap, 1.7+cap, 2.15),
                (thickness, vs, 1.7+vs, 2.), (3.2, 5.6, 2.7), t)
        model = d26.create_layer_cake_model(*stack(case, d26))
        args = (*stack(case, low), 2*math.pi/t)
        # Sample at most four modes below the water and lid speeds.
        for mode in range(min(4, low.compute_mode_count(*args, min(cap, 1.49)))):
            s = d26.compute_dispersion(model, period=t, mode=mode)
            assert s.diagnostics.mode_verified, (case, mode)
            c = s.phase_velocity
            sides = [low.compute_mode_count(*args, c+dc) for dc in (-1e-5, 1e-5)]
            assert sides == [mode, mode+1], (case, mode)
            if s.diagnostics.status == "warning":
                assert s.warning_reason == "bed_residual_exceeded"
                assert d26.compute_mode_count(s) == mode, (case, mode)
                assert low.compute_mode_count(*args, c+s.root_bracket_width) == mode+1
                assert 0 < s.root_bracket_width <= 1e-12


def test_unstable_group_does_not_discard_the_identified_phase():
    case = (.1, (4., 1.2, 2.9, 2.15), (2., .35, 2.05, 2.), (3.2, 5.6, 2.7),
            2., 1, .3804511543)
    model = d26.create_layer_cake_model(*stack(case, d26))
    with pytest.warns(d26.ConvergenceWarning):
        s = d26.compute_dispersion(model, period=2., mode=1, outputs=("group_velocity",))
    assert d26.compute_mode_count(s) == 1 and s.diagnostics.status == "warning"
    c, u = reference(case)
    assert abs(s.phase_velocity-c) <= 1e-12
    args = (*stack(case, low), math.pi)
    lo = low.compute_group_velocity_ad(*args, s.phase_velocity, "Rayleigh")
    hi = low.compute_group_velocity_ad(*args, s.phase_velocity+s.root_bracket_width, "Rayleigh")
    if abs(lo-hi) > 1e-9*max(abs(lo), abs(hi)) + 64*2.**-52:
        assert math.isnan(s.group_velocity)
        assert s.diagnostics.availability["group_velocity"] == "missing"
        assert s.diagnostics.convergence_by_quantity["group_velocity"] == "missing"
    else:
        assert s.group_velocity == pytest.approx(u, rel=1e-9)


@pytest.mark.parametrize("slices", [1, 4])
def test_recovery_is_velocity_only(slices):
    model = d26.create_layer_cake_model(*stack(CASES[0], d26, slices))
    with pytest.warns(d26.ConvergenceWarning):
        s = d26.compute_dispersion(model, period=4.)
    assert s.group_velocity is None and s.hv_ratio is None
    assert d26.compute_mode_count(s) == 0
    for call in (d26.compute_eigenfunctions, d26.compute_energy_integrals,
                 d26.compute_frequency_curvature, d26.compute_gravity_correction,
                 d26.compute_gravity_phase_correction,
                 lambda x: d26.compute_kernels(x, basis="velocity_iso"),
                 lambda x: d26.compute_hessian(x, basis="stiffness")):
        with pytest.raises(d26.Error) as exc:
            call(s)
        assert exc.value.code == "bed_residual_exceeded"
    with pytest.raises(d26.Error) as exc:
        d26.compute_dispersion(model, period=4., options=d26.Options(strict=True))
    assert exc.value.code == "not_converged"


def test_cps_keeps_the_flat_interval_and_restrictions():
    model = d26.create_layer_cake_model(*stack(CASES[0], d26),
                                       geometry=d26.Geometry(kind="spherical_cps"))
    with pytest.warns(d26.ConvergenceWarning):
        s = d26.compute_dispersion(model, period=4., outputs=("group_velocity",))
    corrected = d26.apply_cps_spherical_correction(s)
    assert corrected.phase_velocity == s.phase_velocity/corrected.eft.correction_factor
    assert corrected.group_velocity == s.group_velocity*corrected.eft.correction_factor
    assert corrected.bed_residual_ppm == s.bed_residual_ppm
    assert corrected.root_bracket_width == s.root_bracket_width
    assert corrected.warning_reason == s.warning_reason and d26.compute_mode_count(corrected) == 0
    with pytest.raises(d26.Error) as exc:
        d26.compute_energy_integrals(corrected)
    assert exc.value.code == "bed_residual_exceeded"


def test_unresolved_interval_and_absent_mode_are_distinct():
    model = d26.create_layer_cake_model(*stack(CASES[0], d26))
    # At this speed 1e-20 km/s is less than a single binary64 step.
    s = d26.compute_dispersion(model, period=4., options=d26.Options(root_tolerance=1e-20),
                               outputs=("phase_velocity", "group_velocity", "hv_ratio"))
    assert s.diagnostics.status == "missing" and not s.diagnostics.mode_verified
    assert s.diagnostics.missing_reason == "bed_interval_unverified"
    assert not s.warning_reason and math.isnan(s.root_bracket_width)
    assert all(math.isnan(x) for x in (s.phase_velocity, s.group_velocity, s.hv_ratio))
    with pytest.raises(d26.Error) as exc:
        d26.compute_mode_count(s)
    assert exc.value.code == "missing_solution"
    absent = d26.compute_dispersion(model, period=4., mode=50)
    assert absent.diagnostics.missing_reason == "mode_not_found"
    assert math.isnan(absent.phase_velocity)


def test_warning_does_not_seed_predictions_or_escape_the_requested_policy():
    model = d26.create_layer_cake_model(*stack(CASES[0], d26))
    context = d26.create_dispersion_context()
    opts = d26.Options(start="short", predictor="group_velocity")
    with pytest.warns(d26.ConvergenceWarning) as messages:
        curve = d26.compute_dispersion_curve(model, periods=[6., 4., 4.], context=context,
                                             options=opts)
    assert len(messages) == 2
    normal, a, b = curve.solutions
    assert a.phase_velocity == b.phase_velocity and a.warning_reason == b.warning_reason
    assert a.diagnostics.status == b.diagnostics.status == "warning"
    assert a.diagnostics.predictor_ad_evaluations == 0
    assert normal.diagnostics.status == "ok" and normal.diagnostics.predictors == ["initial"]
    assert normal.phase_velocity == d26.compute_dispersion(model, period=6., context=context).phase_velocity
    assert not normal.warning_reason and math.isnan(normal.bed_residual_ppm)
    assert math.isnan(normal.root_bracket_width)
    opts = d26.Options(c_range=(.1, .2), verify="every", on_violation="missing")
    missed = d26.compute_dispersion(model, period=4., options=opts)
    assert missed.diagnostics.missing_reason == "tracking_violation"
    opts.on_violation = "error"
    with pytest.raises(d26.Error) as exc:
        d26.compute_dispersion(model, period=4., options=opts)
    assert exc.value.code == "tracking_violation"


@pytest.mark.parametrize("verify", ["every", "endpoints"])
def test_strict_curve_failure_allows_context_reuse(verify):
    model = d26.create_layer_cake_model(*stack(CASES[0], d26))
    context = d26.create_dispersion_context()
    opts = d26.Options(strict=True, verify=verify, start="long")
    with pytest.raises(d26.Error) as exc:
        d26.compute_dispersion_curve(model, periods=[6., 4.], context=context, options=opts)
    assert exc.value.code == "not_converged"
    s = d26.compute_dispersion(model, period=6., context=context, options=opts)
    reference = d26.compute_dispersion(model, period=6., options=opts)
    assert s.diagnostics.mode_verified
    assert abs(s.phase_velocity-reference.phase_velocity) <= opts.root_tolerance


@pytest.mark.parametrize("strict", [False, True])
def test_raw_scans_and_unchecked_continuation_keep_the_residual_gate(strict):
    c = CASES[0][6]
    args = (*stack(CASES[0], low), math.pi/2)
    assert not low.search_roots(*args, c-.0001, c+.0001, 101, "Rayleigh")
    model = d26.create_layer_cake_model(*stack(CASES[0], d26))
    opts = d26.Options(method="continuation", c_guess=c, verify_mode=False, strict=strict)
    with pytest.raises(d26.Error) as exc:
        d26.compute_dispersion(model, period=4., options=opts)
    assert exc.value.code == "root_not_found"
