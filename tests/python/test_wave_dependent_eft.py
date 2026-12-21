"""Regression checks for wave-dependent EFT and the optional CPS output map."""

from pathlib import Path

import numpy as np
import pytest

import disper26 as d26
import disper26py as raw


PAPER = "spherical_ba97"
CPS = "spherical_cps"
LEGACY = "spherical_ba97_legacy"
WAVES = ("Rayleigh", "Love")
OUTPUTS = ("phase_velocity", "group_velocity")
OPTIONS = d26.Options(max_steps=8, tolerance=1.e-10)
LEVELS = d26.Options(max_levels=7)
# Use the interface AD suite's tolerances for central finite differences.
FD = dict(rtol=3.e-5, atol=1.e-7)


def layer(geometry, vs=3.2, upper=20., lower=70.):
    return d26.create_model([0., upper, lower], kind="layer_cake", vs=[vs, 3.7, 4.6],
                            vp=[5.8, 6.5, 8.1], rho=[2.6, 2.9, 3.4], geometry=geometry)


def grid(geometry, vs=3., upper=18., interpolation="stiffness"):
    return d26.create_grid_model(
        [0., upper, upper, 43., 43.], vs=[vs, 3.55, 4.04, 4.25, 4.55],
        vp=[5.4, 6.3, 7.2, 7.6, 8.22], rho=[2.55, 2.75, 3.05, 3.18, 3.35],
        interpolation=interpolation, geometry=geometry)


def solve(model, wave, period=26., **kwargs):
    return d26.compute_dispersion(model, wave=wave, period=period, options=OPTIONS,
                                  outputs=OUTPUTS, **kwargs)


def speeds(s):
    return np.array([s.phase_velocity, s.group_velocity])


@pytest.mark.parametrize("kind,exponents", [(PAPER, (0., -3.)), (CPS, (-.275, -3.)),
                                             (LEGACY, (-2., -2.))])
@pytest.mark.parametrize("interpolation", ["stiffness", "velocity"])
def test_one_grid_for_alternating_waves(kind, exponents, interpolation):
    model = grid(d26.Geometry(kind), interpolation=interpolation)
    context = d26.create_dispersion_context()
    first = solve(model, "Rayleigh", context=context)
    for wave, e in zip(reversed(WAVES), reversed(exponents)):
        s = solve(model, wave, context=context)
        ref = solve(grid(d26.Geometry(PAPER, 6371., e), interpolation=interpolation), wave)
        np.testing.assert_allclose(speeds(s), speeds(ref), rtol=1.e-12)
        assert (s.eft.policy, s.eft.wave, s.eft.flattening_exponent) == (kind, wave, e)
        assert (s.eft.p, s.eft.q) == (-e, 2. - e)
        assert ref.eft.explicit_exponent and not s.eft.explicit_exponent
        assert not s.eft.cps_corrected and s.eft.correction_factor == 1.
    assert not model.eft.wave and not model.flattened
    # Alternating the context must leave the first saved trace usable.
    np.testing.assert_allclose(speeds(first), speeds(solve(model, "Rayleigh")), rtol=1.e-12)
    assert d26.compute_mode_count(first) == 0
    if kind != LEGACY:
        assert np.isnan(model.eft.q) and np.isnan(model.geometry.flattening_exponent)


@pytest.mark.parametrize("wave,q", [("Rayleigh", 2.275), ("Love", 5.)])
def test_layer_midpoints_halfspace_and_explicit_binding(wave, q):
    radius = 4210.
    model = layer(d26.Geometry(CPS, radius))
    with pytest.raises(d26.Error, match="wave"):
        d26.earth_flattening_transformation(model)
    flat = d26.earth_flattening_transformation(model, wave=wave.lower())
    assert flat.eft.flattened and flat.eft.wave == wave and flat.eft.q == q
    assert flat.eft.planet_radius == radius and flat.geometry.kind == "flat"
    with pytest.raises(d26.Error, match="already"):
        d26.earth_flattening_transformation(flat, wave=wave)
    with pytest.raises(d26.Error, match="different wave"):
        solve(flat, WAVES[1-WAVES.index(wave)])
    ratio = 1. - np.array([10., 45., 70.]) / radius
    reference = d26.create_model(
        -radius * np.log(1. - np.array([0., 20., 70.]) / radius), kind="layer_cake",
        vs=np.array([3.2, 3.7, 4.6]) / ratio, vp=np.array([5.8, 6.5, 8.1]) / ratio,
        rho=np.array([2.6, 2.9, 3.4]) * ratio**q)
    direct = solve(model, wave, 100.)
    explicit = solve(flat, wave, 100.)
    np.testing.assert_allclose(speeds(direct), speeds(solve(reference, wave, 100.)), rtol=1.e-11)
    np.testing.assert_allclose(speeds(direct), speeds(explicit), rtol=1.e-12)
    assert direct.model.geometry.kind == CPS and direct.eft.wave == wave
    assert explicit.model.geometry.kind == "flat"
    assert d26.compute_mode_count(direct) == d26.compute_mode_count(explicit)
    np.testing.assert_allclose(d26.compute_eigenfunctions(direct).depth,
                               d26.compute_eigenfunctions(explicit).depth)
    corrected = d26.apply_cps_spherical_correction(explicit)
    np.testing.assert_allclose(speeds(corrected),
                               speeds(d26.apply_cps_spherical_correction(direct)))


@pytest.mark.parametrize("kind,e,q", [(PAPER, 0., 2.), (CPS, -1.5, 3.5),
                                      (LEGACY, np.nan, 4.),
                                      ("spherical_experimental_density", -2.275, -2.275)])
def test_fixed_exponent_can_serve_both_waves(kind, e, q):
    model = layer(d26.Geometry(kind, 6371., e))
    flat = d26.earth_flattening_transformation(model)
    assert not flat.eft.wave and flat.eft.q == q
    assert flat.halfspace.rho == pytest.approx(3.4 * (1 - 70./6371.)**q)
    for wave in WAVES:
        s = solve(flat, wave)
        assert s.eft.wave == wave and s.eft.q == q
        np.testing.assert_allclose(speeds(s), speeds(solve(model, wave)), rtol=1.e-12)


@pytest.mark.parametrize("kind", [PAPER, CPS, LEGACY])
def test_vti_water_and_raw_grid_transform(kind):
    water = d26.create_fluid_parameters(1.5, 1.)
    solid = d26.create_velocity_vti_parameters(3., 7.1, 7., 4., 3.9, .95)
    depths = [0., 4., 4., 100.]
    model = d26.create_grid_model(depths, [water, water, solid, solid],
                                  geometry=d26.Geometry(kind), interpolation="stiffness")
    flat = d26.earth_flattening_transformation(model, wave="Rayleigh")
    assert flat.materials[1].rho == water.rho
    assert flat.materials[1].C == pytest.approx(water.C / (1.-4./6371.)**2)
    ratio = 1.-100./6371.
    for name in ("A", "C", "F", "L", "N"):
        assert getattr(flat.halfspace, name) == pytest.approx(getattr(solid, name) * ratio**flat.eft.p)
    assert flat.halfspace.rho == pytest.approx(solid.rho * ratio**flat.eft.q)
    flags = [False, True, False, False]
    params = [raw.create_isotropic_parameters(v, vp, rho) for v, vp, rho in
              [(0., 1.5, 1.)]*2 + [(4., 7., 3.)]*2]
    z, values, _ = raw.earth_flattening_transformation_grid(
        depths, params, flags, 6371., wave_type="Rayleigh", grid_policy=kind)
    np.testing.assert_allclose(z, flat.depths)
    assert values[-1].rho == pytest.approx(flat.halfspace.rho)
    assert values[1].rho == water.rho
    refined = raw.debug_refined_grid_layers(depths, params, flags, 1,
                                             grid_policy=kind, wave_type="Rayleigh")
    assert refined["halfspace"].rho == pytest.approx(values[-1].rho)
    assert refined["layers"][0].rho == water.rho
    # Sample the very same flat-depth midpoints used by the internal GRID.
    edges = np.linspace(z[2], z[3], 3)
    midpoints = 6371. * (1. - np.exp(-.5*(edges[1:] + edges[:-1])/6371.))
    _, samples, _ = raw.earth_flattening_transformation_grid(
        [0., *midpoints], [params[2]]*3, [False]*3, 6371.,
        wave_type="Rayleigh", grid_policy=kind)
    assert len(refined["layers"]) == 4
    for material, sample in zip(refined["layers"][2:], samples[1:]):
        np.testing.assert_allclose([material.rho, material.c44], [sample.rho, sample.c44],
                                   rtol=1.e-12)


@pytest.mark.parametrize("wave", WAVES)
@pytest.mark.parametrize("interpolation", ["stiffness", "velocity"])
def test_grid_flattening_order_converges(wave, interpolation):
    crust = d26.create_isotropic_parameters(3.4, 6.2, 2.7)
    mantle = d26.create_isotropic_parameters(4.65, 8.1, 3.4)
    errors = []
    for n in (4, 8, 16):
        model = d26.create_grid_model(
            np.r_[np.linspace(0., 120., n+1), 120.], [crust]*(n+1)+[mantle],
            interpolation=interpolation, geometry=d26.Geometry(CPS))
        flat = d26.earth_flattening_transformation(model, wave=wave)
        errors.append(abs(speeds(solve(model, wave, 100.)) - speeds(solve(flat, wave, 100.))))
    # Linear interpolation of a smooth flattened interval is second order.
    # Allow a factor of three for each doubling of resolution.
    assert np.all(3*np.array(errors[1:]) < np.array(errors[:-1]))


@pytest.mark.parametrize("kind", ["layer_cake", "stiffness", "velocity"])
def test_ocean_over_vti(kind):
    water = d26.create_fluid_parameters(1.5, 1.)
    solid = d26.create_velocity_vti_parameters(3., 7.1, 7., 4., 3.9, .95)
    hs = d26.create_isotropic_parameters(4.65, 8.1, 3.4)

    def compute(geometry):
        if kind == "layer_cake":
            m = d26.create_layer_cake_model([water, solid], [4., 40.], hs, geometry=geometry)
        else:
            m = d26.create_grid_model([0., 4., 4., 44., 44.], [water, water, solid, solid, hs],
                                      interpolation=kind, geometry=geometry)
        return d26.compute_dispersion(m, wave="Rayleigh", period=50., outputs=OUTPUTS+("hv_ratio",))

    s = compute(d26.Geometry(CPS))
    ref = compute(d26.Geometry(PAPER, flattening_exponent=-.275))
    np.testing.assert_allclose(speeds(s), speeds(ref), rtol=1.e-12)
    mapped = d26.apply_cps_spherical_correction(s)
    assert mapped.hv_ratio == ref.hv_ratio
    options = d26.Options(method="ad")
    g = d26.compute_kernels(mapped, basis="velocity_vti", options=options)
    g0 = d26.compute_kernels(ref, basis="velocity_vti", options=options)
    np.testing.assert_allclose(g.gradient, g0.gradient / mapped.eft.correction_factor**3,
                               rtol=1.e-9, atol=1.e-11)


def test_ambiguous_and_inapplicable_requests():
    with pytest.raises(d26.Error, match="wave"):
        d26.earth_flattening_transformation(grid(d26.Geometry(PAPER)))
    with pytest.raises(ValueError, match="wave"):
        raw.earth_flattening_transformation_layers(
            [raw.create_isotropic_parameters(3., 5., 2.5)], [10.], 6371.)
    plain = layer(d26.Geometry())
    with pytest.raises(d26.Error, match="spherical"):
        d26.earth_flattening_transformation(plain, wave="Love")
    for model in (plain, layer(d26.Geometry(PAPER)), layer(d26.Geometry(LEGACY))):
        with pytest.raises(d26.Error, match="spherical_cps"):
            d26.apply_cps_spherical_correction(solve(model, "Love"))


def test_prem_and_inversion_provenance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'inversion'))
    from disper26_inv import prem
    from disper26_inv.long_period_taylor_manifest import reference_fingerprint
    from disper26_inv.model import GridRefinementPolicy

    source = d26.load_prem_spherical()
    assert source.geometry.kind == PAPER and np.isnan(source.eft.q)
    with pytest.raises(d26.Error, match="wave"):
        d26.load_prem_flat()
    with pytest.raises(ValueError, match="wave"):
        prem.load_prem_flat()
    assert d26.load_prem_flat(density_exponent=-2.275).eft.q == -2.275
    assert prem.load_prem_flat(density_exponent=-2.275).refinement_policy.resolve().q == -2.275
    for wave, q in zip(WAVES, (2., 5.)):
        flat = d26.load_prem_flat(wave=wave)
        old_api = d26.load_prem_flat(density_exponent=q)
        np.testing.assert_allclose([m.rho for m in flat.materials],
                                   [m.rho for m in old_api.materials], rtol=1.e-12)
        inv = prem.load_prem_flat(wave=wave)
        np.testing.assert_allclose(inv.rho, [m.rho for m in flat.materials], rtol=1.e-12)
        assert inv.refinement_policy.resolve().q == q
        with pytest.raises(ValueError, match="different wave"):
            inv.refined_layers(wave=WAVES[1-WAVES.index(wave)])
    models = [prem.load_prem_spherical(refinement_policy=GridRefinementPolicy(kind))
              for kind in (PAPER, CPS, LEGACY)]
    assert len({reference_fingerprint(m) for m in models}) == 3
    assert [m.refinement_kwargs("Rayleigh")["flattening_exponent"] for m in models] == [0., -.275, -2.]
    assert [m.refinement_kwargs("Love")["flattening_exponent"] for m in models] == [-3., -3., -2.]


@pytest.mark.parametrize("wave,alpha", [("Rayleigh", .5), ("Love", 1.5)])
def test_cps_outputs_and_frequency_derivatives(wave, alpha):
    radius = 4910.
    model = layer(d26.Geometry(CPS, radius))
    periods = [100., 80., 100.]
    plain = d26.compute_dispersion_curve(model, wave=wave, periods=periods, outputs=OUTPUTS)
    result = d26.apply_cps_spherical_correction(plain)
    factor = np.sqrt(1. + (alpha * plain.phase_velocity * periods / (2*np.pi*radius))**2)
    np.testing.assert_allclose(result.phase_velocity, plain.phase_velocity / factor, rtol=1.e-12)
    np.testing.assert_allclose(result.group_velocity, plain.group_velocity * factor, rtol=1.e-12)
    assert not plain.solutions[0].eft.cps_corrected
    s = result.solutions[0]
    assert s.eft.cps_corrected and s.eft.correction_factor == pytest.approx(factor[0])
    with pytest.raises(d26.Error, match="already"):
        d26.apply_cps_spherical_correction(s)
    overtone = d26.compute_dispersion_curve(model, wave=wave, periods=[100., 10., 100.],
                                              mode=1, outputs=OUTPUTS)
    mapped = d26.apply_cps_spherical_correction(overtone)
    assert [point.diagnostics.status for point in mapped.solutions] == ["missing", "ok", "missing"]
    assert np.isnan(mapped.phase_velocity[[0, 2]]).all()
    assert d26.compute_mode_count(mapped.solutions[1]) == 1
    old = d26.compute_eigenfunctions(plain.solutions[0])
    new = d26.compute_eigenfunctions(s)
    for key, values in old.components.items():
        np.testing.assert_allclose(new.components[key], values)
    energy = d26.compute_energy_integrals(s)
    np.testing.assert_allclose(speeds(energy), speeds(s), rtol=1.e-9)
    omega = 2*np.pi/s.period
    h = omega * .001
    # Five-point differentiation keeps truncation small compared with the CPS term.
    dk = du = 0.
    for i, weight in [(-2, 1), (-1, -8), (1, 8), (2, -1)]:
        w = omega + i*h
        other = d26.apply_cps_spherical_correction(solve(model, wave, 2*np.pi/w))
        dk += weight * w / other.phase_velocity
        du += weight * other.group_velocity
    curvature = d26.compute_frequency_curvature(s)
    np.testing.assert_allclose(12*h/dk, s.group_velocity, rtol=1.e-9)
    np.testing.assert_allclose(curvature.group_velocity_omega_derivative, du/(12*h), **FD)
    np.testing.assert_allclose(curvature.wavenumber_omega_second_derivative,
                               -du/(12*h*s.group_velocity**2), **FD)


@pytest.mark.parametrize("wave", WAVES)
@pytest.mark.parametrize("factory", [layer, grid])
@pytest.mark.parametrize("correct", [False, True])
def test_derivatives_in_input_coordinates(wave, factory, correct):
    # Perturb spherical Vs and interface depths, including the moving halfspace.
    is_grid = factory == grid
    period = 26. if is_grid else 100.
    opts = d26.Options(method="ad", max_levels=7)

    def output(solution):
        return d26.apply_cps_spherical_correction(solution) if correct else solution

    def evaluate(**kwargs):
        model = factory(d26.Geometry(CPS), **kwargs)
        return output(solve(model, wave, period))

    def kernels(s):
        return d26.compute_kernels(s, basis="velocity_iso", outputs=OUTPUTS, options=opts).gradients

    def depth(s):
        return d26.compute_interface_kernels(s, options=LEVELS).gradient

    s = evaluate()
    g = kernels(s)
    z = depth(s)
    hessian = d26.compute_hessian(s, basis="velocity_iso", options=LEVELS).hessian
    phase_only = d26.compute_dispersion(factory(d26.Geometry(CPS)), wave=wave, period=period,
                                        options=OPTIONS)
    group_only = d26.compute_kernels(output(phase_only),
                                     basis="velocity_iso", outputs=("group_velocity",), options=opts)
    assert set(group_only.gradients) == {"group_velocity"}
    np.testing.assert_allclose(group_only.gradients["group_velocity"], g["group_velocity"],
                               rtol=1.e-9, atol=1.e-11)
    vs = 3. if is_grid else 3.2
    h = 1.e-4
    plus, minus = evaluate(vs=vs+h), evaluate(vs=vs-h)
    np.testing.assert_allclose([g[k][0] for k in OUTPUTS], (speeds(plus)-speeds(minus))/(2*h), **FD)
    column = (kernels(plus)["phase_velocity"] - kernels(minus)["phase_velocity"])/(2*h)
    np.testing.assert_allclose(hessian[:, 0], column, **FD)

    h = .001
    for j, value in enumerate((18.,) if is_grid else (20., 70.)):
        name = ("upper", "lower")[j]
        plus, minus = [evaluate(**{name: value+sign*h}) for sign in (1, -1)]
        np.testing.assert_allclose(z[j], (plus.phase_velocity-minus.phase_velocity)/(2*h), **FD)
        if is_grid:
            row = d26.compute_interface_hessian_row(s, interface_index=j, basis="velocity_iso",
                                                     options=LEVELS)
            def full_gradient(solution):
                return np.r_[kernels(solution)["phase_velocity"], depth(solution)]
            expected = (full_gradient(plus)-full_gradient(minus))/(2*h)
            np.testing.assert_allclose(row.hessian.ravel(), expected, **FD)


@pytest.mark.parametrize("wave", WAVES)
def test_corrected_reduced_hessian(wave):
    original = solve(grid(d26.Geometry(CPS)), wave)
    s = d26.apply_cps_spherical_correction(original)
    flat = d26.compute_hessian(original, basis="stiffness", options=LEVELS)
    full = d26.compute_hessian(s, basis="stiffness", options=LEVELS)
    # The outer product can be smaller than finite-difference uncertainty.
    alpha = .5 if wave == "Rayleigh" else 1.5
    b = (alpha * original.period / (2*np.pi*6371.))**2
    c, u = speeds(original)
    f = np.sqrt(1.+b*c*c)
    expected = flat.hessian/f**3 - 3*b*c/f**5 * np.outer(flat.gradient, flat.gradient)
    np.testing.assert_allclose(full.hessian, expected, rtol=1.e-12, atol=1.e-15)
    joint = d26.compute_kernels(original, basis="stiffness", outputs=OUTPUTS).gradients
    corrected = d26.compute_kernels(s, basis="stiffness", outputs=("group_velocity",))
    np.testing.assert_allclose(corrected.gradients["group_velocity"],
                               f*joint["group_velocity"] + b*c*u/f*joint["phase_velocity"],
                               rtol=1.e-12, atol=1.e-15)
    projection = np.eye(len(full.gradient))[:, [3, 5, 11, 15]]
    small = d26.compute_hessian_reduced(s, projection, options=LEVELS)
    np.testing.assert_allclose(small.gradient, projection.T @ full.gradient, rtol=1.e-6, atol=1.e-10)
    np.testing.assert_allclose(small.hessian, projection.T @ full.hessian @ projection,
                               rtol=1.e-6, atol=1.e-10)
