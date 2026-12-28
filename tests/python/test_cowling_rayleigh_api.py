"""Public direct Rayleigh calls and model support across the Python boundary."""

import math
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest

import disper26 as d26
import disper26py as low


G = 9.80665e-3
WATER = d26.create_fluid_parameters(1.5, 1.03)
CRUST = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
HS = d26.create_isotropic_parameters(4.5, 8., 3.3)
BARE = d26.create_layer_cake_model([], [], HS)
LAND = d26.create_layer_cake_model([CRUST], [20.], HS)
SEA = d26.create_layer_cake_model([WATER, WATER, CRUST], [1., 2., 20.], HS)


def capability(model, wave="Rayleigh"):
    cap, = [c for c in d26.get_capabilities(model, wave=wave)
            if c.operation == "dispersion_cowling_rayleigh"]
    assert cap.method == "cowling_local" and cap.basis == ""
    assert bool(cap.reason) == (not cap.supported)
    return cap


def test_public_contract():
    for name in ("compute_dispersion_cowling_rayleigh", "CowlingRayleighResult"):
        assert name in d26.__all__ and not hasattr(low, name)
    solve = d26.compute_dispersion_cowling_rayleigh
    with pytest.raises(TypeError):
        solve(SEA, 100.)
    with pytest.raises(TypeError):
        solve(SEA, period=100., mode=0)
    with pytest.raises(TypeError):
        d26.CowlingRayleighResult()
    r = solve(SEA, period=100.)
    assert isinstance(r, d26.CowlingRayleighResult) and not isinstance(r, d26.ModeSolution)
    assert (r.period, r.reference_mode, r.gravity, r.region) == (100., 0, G, "solid")
    assert r.reference_mode_verified and not r.diagnostics.mode_verified
    assert "reference_mode=0" in repr(r) and "status='ok'" in repr(r)
    for name in ("period", "reference_mode", "gravity", "region", "reference_phase_velocity",
                 "reference_mode_verified", "phase_velocity", "group_velocity", "residual",
                 "local_evaluations", "diagnostics"):
        with pytest.raises(AttributeError):
            setattr(r, name, getattr(r, name))
    for operation in (d26.compute_mode_count, d26.compute_gravity_phase_correction,
                      d26.compute_gravity_correction, d26.apply_cps_spherical_correction):
        with pytest.raises(TypeError):
            operation(r)


# Independent determinant roots used by the installed C++ API test.
@pytest.mark.parametrize("region, gravity, phase, group", [
    ("solid", G, 4.04599876140675, 3.9649328014038883),
    ("fluid", G, 4.050578413831592, 3.96891097772839),
    ("all", G, 4.045995999533634, 3.9649015712676383),
    ("all", 0., 4.050581190363335, 3.968942345000505),
])
def test_ocean(region, gravity, phase, group):
    r = d26.compute_dispersion_cowling_rayleigh(SEA, period=100., gravity=gravity, region=region)
    assert (r.region, r.gravity) == (region, gravity)
    assert (r.phase_velocity, r.group_velocity, r.reference_phase_velocity) == pytest.approx(
        (phase, group, 4.050581190363335), rel=1.e-9)
    assert 0. <= r.residual <= 1.e-12 and r.local_evaluations > 0
    assert all(p.gravity == 0. for p in SEA.materials) and SEA.halfspace.gravity == 0.
    d = r.diagnostics
    assert d.status == "ok" and not d.missing_reason
    assert d.method == "cowling_local" and d.backend == "native"
    assert d.convergence == "not_evaluated" and math.isnan(d.relative_error)
    assert all("No fluid layers" not in msg for msg in d.messages)
    for field in ("reference_phase_velocity", "phase_velocity", "group_velocity", "residual"):
        assert d.availability[field] == "computed"
        assert d.convergence_by_quantity[field] == "not_evaluated"


# Independent 85-digit determinant and derivatives from vti_cowling_reference.
@pytest.mark.parametrize("region, phase, group", [
    ("solid", 4.230729644239442, 2.957849689439956),
    ("fluid", 4.230661339419761, 2.9514403323335485),
    ("all", 4.229772883796897, 2.9491140409108074),
])
def test_wet_vti_overtone_keeps_unloaded_reference(region, phase, group):
    p = CRUST
    vti = d26.Material(p.rho, 1.08 * p.A, p.C, .96 * p.F, p.L, 1.06 * p.N)
    sea = d26.create_layer_cake_model([WATER, vti], [3., 20.], HS)
    r = d26.compute_dispersion_cowling_rayleigh(sea, period=8., reference_mode=1, region=region)
    assert r.diagnostics.status == "ok" and r.reference_mode == 1
    assert r.reference_mode_verified and not r.diagnostics.mode_verified
    assert (r.reference_phase_velocity, r.phase_velocity, r.group_velocity) == pytest.approx(
        (4.231615082364668, phase, group), rel=1.e-9)
    assert 0. <= r.residual <= 1.e-12


def test_dry_fluid_warning_preserves_status():
    solve = d26.compute_dispersion_cowling_rayleigh
    zero = solve(LAND, period=100., gravity=0.)
    with warnings.catch_warnings():
        warnings.simplefilter("error", d26.ConvergenceWarning)
        dry = solve(LAND, period=100., region="fluid")
        missing = solve(BARE, period=100., region="fluid", reference_mode=1)
    assert dry.diagnostics.status == zero.diagnostics.status == "ok"
    assert (dry.phase_velocity, dry.group_velocity) == pytest.approx(
        (zero.phase_velocity, zero.group_velocity), rel=1.e-9)
    assert missing.diagnostics.status == "missing"
    assert missing.diagnostics.missing_reason == "reference_not_found"
    for r in (dry, missing):
        assert r.gravity == G and r.region == "fluid"
        assert any("No fluid layers" in msg for msg in r.diagnostics.messages)


def test_shared_models_keep_gravity_and_diagnostics_separate():
    cases = [(SEA, "fluid", 0), (LAND, "all", 0), (SEA, "solid", 0),
             (LAND, "fluid", 0), (SEA, "all", 0), (BARE, "fluid", 1)]

    def solve(case):
        model, region, mode = case
        return d26.compute_dispersion_cowling_rayleigh(
            model, period=100., region=region, reference_mode=mode)

    expected = list(map(solve, cases))
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(solve, cases * 4))
    for r, ref in zip(actual, expected * 4):
        d, baseline = r.diagnostics, ref.diagnostics
        assert (d.status, d.missing_reason, d.messages) == (
            baseline.status, baseline.missing_reason, baseline.messages)
        assert (r.reference_phase_velocity, r.phase_velocity, r.group_velocity) == pytest.approx(
            (ref.reference_phase_velocity, ref.phase_velocity, ref.group_velocity),
            rel=1.e-9, nan_ok=True)
    for model in (SEA, LAND, BARE):
        assert all(p.gravity == 0. for p in model.materials) and model.halfspace.gravity == 0.


@pytest.mark.parametrize("model, period, mode, reason", [
    (BARE, 100., 1, "reference_not_found"),
    (BARE, 900., 0, "no_local_crossing"),
    (LAND, 10., 1, "precision_unresolved"),
])
def test_eligible_model_can_have_missing_pair(model, period, mode, reason):
    assert capability(model).supported
    r = d26.compute_dispersion_cowling_rayleigh(model, period=period, reference_mode=mode)
    assert r.reference_mode == mode and r.period == period
    assert not r.reference_mode_verified and not r.diagnostics.mode_verified
    assert r.diagnostics.status == "missing" and r.diagnostics.missing_reason == reason
    assert (r.local_evaluations > 0) == (reason != "reference_not_found")
    for field in ("reference_phase_velocity", "phase_velocity", "group_velocity", "residual"):
        assert math.isnan(getattr(r, field))
        assert r.diagnostics.availability[field] == "missing"
        assert r.diagnostics.convergence_by_quantity[field] == "missing"


def test_water_uniformity_after_flattening():
    def flatten(layers, thicknesses):
        sphere = d26.create_layer_cake_model(layers, thicknesses, HS,
                                             geometry=d26.Geometry("spherical_cps"))
        return d26.earth_flattening_transformation(sphere, wave="Rayleigh")

    single = flatten([WATER, CRUST], [3., 20.])
    assert capability(single).supported
    r = d26.compute_dispersion_cowling_rayleigh(single, period=100., region="all")
    assert r.diagnostics.status == "ok"
    split = flatten([WATER, WATER, CRUST], [1., 2., 20.])
    assert not capability(split).supported
    with pytest.raises(d26.Error, match="uniform surface ocean") as exc:
        d26.compute_dispersion_cowling_rayleigh(split, period=100., region="all")
    assert exc.value.code == "unsupported"


def test_overflowing_total_water_depth():
    sea = d26.create_layer_cake_model([WATER, WATER], [1.e308, 1.e308], HS)
    cap = capability(sea)
    assert not cap.supported and "total water depth" in cap.reason
    with pytest.raises(d26.Error) as exc:
        d26.compute_dispersion_cowling_rayleigh(sea, period=100.)
    assert exc.value.code == "invalid_argument" and str(exc.value) == cap.reason


def test_model_eligibility_and_errors():
    sphere = d26.create_layer_cake_model([CRUST], [20.], HS, geometry=d26.Geometry("spherical_cps"))
    fluid = d26.Material(WATER.rho, WATER.A, WATER.C, WATER.F, 0., 0., gravity=G)
    for model, code in [
        (sphere, "unsupported"),
        (d26.create_grid_model([0., 20.], [CRUST, HS], interpolation="stiffness"), "unsupported"),
        (d26.create_layer_cake_model([CRUST, WATER], [20., 3.], HS), "unsupported"),
        (d26.create_layer_cake_model([WATER, d26.create_fluid_parameters(1.6, 1.03)],
                                     [1., 2.], HS), "unsupported"),
        (d26.create_layer_cake_model([fluid], [3.], HS), "invalid_argument"),
        (d26.earth_flattening_transformation(sphere, wave="Love"), "invalid_argument"),
    ]:
        cap = capability(model)
        assert not cap.supported
        with pytest.raises(d26.Error) as exc:
            d26.compute_dispersion_cowling_rayleigh(model, period=100.)
        assert exc.value.code == code and str(exc.value) == cap.reason
    assert capability(SEA, "rayleigh").supported and not capability(LAND, "Love").supported
    flat = d26.earth_flattening_transformation(sphere, wave="Rayleigh")
    assert capability(flat).supported
    assert d26.compute_dispersion_cowling_rayleigh(flat, period=100.).diagnostics.status == "ok"
    for kwargs in ({"gravity": -G}, {"region": "water"}, {"reference_mode": -1}):
        with pytest.raises(d26.Error) as exc:
            d26.compute_dispersion_cowling_rayleigh(LAND, period=100., **kwargs)
        assert exc.value.code == "invalid_argument"


@pytest.mark.parametrize("model, qkappa, qmu", [
    (BARE, [600.], [300.]),
    (SEA, [50000., 50000., 600., 600.], [0., 0., 300., 300.]),
])
def test_q_period_binding(model, qkappa, qmu):
    q = d26.apply_mineos_physical_dispersion(model, qkappa, qmu, reference_period=1., period=100.)
    assert capability(q).supported
    assert d26.compute_dispersion_cowling_rayleigh(q, period=100., region="all").diagnostics.status == "ok"
    with pytest.raises(d26.Error, match="correction period") as exc:
        d26.compute_dispersion_cowling_rayleigh(q, period=50.)
    assert exc.value.code == "invalid_argument"
