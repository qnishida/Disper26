"""Analytical phase shifts from layerwise gravity, in km/s."""

from types import SimpleNamespace

from mpmath import mp
import numpy as np
import pytest

import disper26 as d26
from vti_cowling_reference import Solid, basis, generator, match, water


G = .00980665
WATER = d26.create_fluid_parameters(1.5, 1.03)
CRUST = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
VTI = d26.create_velocity_vti_parameters(2.9, 6.7, 6.4, 3.8, 3.7, .97)
HS = d26.create_isotropic_parameters(4.5, 8., 3.3)


def check_shift(actual, expected):
    # Use the same tolerance on the shift as the isolated C++ integral test.
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-12, equal_nan=False)


def determinant_shifts(solution, profiles):
    """Independently differentiate the loaded boundary determinant at g=0."""
    model = solution.model

    def solid(p):
        return Solid(p.A, p.C, p.F, p.L, p.N, p.rho)

    with mp.workdps(85):
        omega = 2*mp.pi/solution.period
        layers = list(zip(model.materials, map(mp.mpf, model.thicknesses)))
        zero = [0]*(len(layers)+1)

        def residual(c, g):
            k = omega/c
            q = basis(solid(model.halfspace), omega, k, g[-1])
            b = mp.eye(2)
            for i in reversed(range(len(layers))):
                p, h = layers[i]
                if p.L == 0:
                    ocean = SimpleNamespace(water_depth=h, water_density=p.rho,
                                            water_speed=mp.sqrt(mp.mpf(p.C)/p.rho))
                    b = water(ocean, omega, k, g[i])*b
                else:
                    q = mp.expm(h*generator(solid(p), omega, k, g[i]))*q
            return mp.det(match(q, b))

        seed = mp.mpf(solution.phase_velocity)
        c = mp.findroot(lambda v: residual(v, zero), (seed, seed + solution.options.root_tolerance))
        assert abs(seed-c) <= solution.options.root_tolerance
        # At 85 digits a small positive load also resolves the one-sided
        # derivative in the halfspace, where negative gravity is unsupported.
        step = mp.mpf("1e-22")
        slope = (residual(c+step, zero)-residual(c-step, zero))/(2*step)
        base = residual(c, zero)
        return [float((base-residual(c, [step*x for x in g]))/(slope*step))
                for g in profiles]


def test_independent_layer_and_profile_shifts():
    model = d26.create_layer_cake_model(
        [WATER, d26.create_fluid_parameters(1.55, 1.04), CRUST, VTI],
        [1., 2., 12., 40.], HS)
    solution = d26.compute_dispersion(model, period=30.)
    result = d26.compute_gravity_phase_correction(solution)
    # One active layer at a time, then an independently prescribed profile.
    profile = np.array([.0098, .00981, .0099, .0100, .0101])
    expected = determinant_shifts(solution, np.vstack((G*np.eye(5), profile)))
    coefficients = np.append(result.layer_coefficients, result.halfspace_coefficient)
    check_shift(G*coefficients, expected[:-1])
    check_shift(profile @ coefficients, expected[-1])
    check_shift(G*result.fluid_coefficient, sum(expected[:2]))
    check_shift(G*result.solid_layers_coefficient, sum(expected[2:4]))
    check_shift(result.delta_c, sum(expected[2:5]))
    check_shift(G*result.total_coefficient, sum(expected[:5]))


def test_overtone_with_vti_halfspace():
    model = d26.create_layer_cake_model([WATER, CRUST], [3., 20.], VTI)
    solution = d26.compute_dispersion_curve(model, periods=[5.], mode=1).solutions[0]
    result = d26.compute_gravity_phase_correction(solution, region="all")
    expected = determinant_shifts(solution, G*np.eye(3))
    check_shift(G*np.append(result.layer_coefficients, result.halfspace_coefficient), expected)
    check_shift(result.delta_c, sum(expected))


def test_nonfinite_shift_is_a_numerical_failure():
    # Deliberately overflow the final product after a valid integral.
    model = d26.create_layer_cake_model([], [], VTI)
    solution = d26.compute_dispersion(model, period=1000.)
    assert abs(d26.compute_gravity_phase_correction(solution).solid_coefficient) > 1.
    with pytest.raises(d26.Error) as e:
        d26.compute_gravity_phase_correction(solution, gravity=np.finfo(float).max)
    assert e.value.code == "numerical_failure"


def test_verify_saved_continuation_root_without_replacing_it():
    model = d26.create_layer_cake_model([WATER, CRUST], [3., 20.], HS)
    reference = d26.compute_dispersion(model, period=10.)
    expected = d26.compute_gravity_phase_correction(reference)

    def track(mode=0, c_guess=reference.phase_velocity, **kwargs):
        options = d26.Options(method="continuation", verify_mode=False,
                              c_guess=c_guess, **kwargs)
        return d26.compute_dispersion(model, period=10., mode=mode, options=options)

    saved = track()
    assert not saved.diagnostics.mode_verified
    c = saved.phase_velocity
    result = d26.compute_gravity_phase_correction(saved)
    assert result.diagnostics.mode_verified and result.phase_velocity == c
    assert saved.phase_velocity == c and not saved.diagnostics.mode_verified
    check_shift(G*result.layer_coefficients, G*expected.layer_coefficients)
    check_shift(G*result.halfspace_coefficient, G*expected.halfspace_coefficient)

    # The local root is real, but its requested mode is absent below the cap.
    absent = track(mode=99)
    assert np.isfinite(absent.phase_velocity) and not absent.diagnostics.mode_verified
    for correction in (d26.compute_gravity_phase_correction, d26.compute_gravity_correction):
        with pytest.raises(d26.Error) as e:
            correction(absent)
        assert e.value.code == "mode_mismatch"

    # The uniform-ocean bed residual rejects the coarse candidate, so even
    # a rounded guess and a loose velocity tolerance recover the root here.
    rounded = track(c_guess=round(reference.phase_velocity, 3), root_tolerance=1.e-3)
    check_shift(d26.compute_gravity_phase_correction(rounded).delta_c, expected.delta_c)


def test_unresolved_saved_continuation_root_is_rejected():
    # A stratified ocean still yields a genuinely loose saved root. Keep
    # testing the independent energy check without relying on a failed match.
    top = d26.create_fluid_parameters(1.48, 1.03)
    model = d26.create_layer_cake_model([top, WATER, CRUST], [1.5, 1.5, 20.], HS)
    reference = d26.compute_dispersion(model, period=10.)
    options = d26.Options(method="continuation", verify_mode=False,
                          c_guess=round(reference.phase_velocity, 3), root_tolerance=1.e-3)
    loose = d26.compute_dispersion(model, period=10., options=options)
    c = loose.phase_velocity
    assert abs(c - reference.phase_velocity) > reference.options.root_tolerance, (
        "This test requires a less accurate saved root to exercise the energy check")
    with pytest.raises(d26.Error, match="Unresolved analytical gravity integral") as e:
        d26.compute_gravity_phase_correction(loose)
    assert e.value.code == "numerical_failure" and loose.phase_velocity == c


@pytest.mark.parametrize("region", ["fluid", "solid", "all"])
def test_reuse_and_regions(region):
    model = d26.create_layer_cake_model([WATER, CRUST], [3., 20.], HS)
    phase = d26.compute_dispersion(model, period=100.)
    saved = d26.compute_dispersion(model, period=100., outputs=("phase_velocity", "group_velocity"))
    zero = d26.compute_gravity_phase_correction(phase, gravity=0.)
    result = d26.compute_gravity_phase_correction(saved, gravity=.005, region=region)
    assert phase.group_velocity is None and result.group_velocity == saved.group_velocity
    assert zero.phase_velocity == phase.phase_velocity and zero.group_velocity == result.group_velocity
    assert isinstance(result, d26.GravityPhaseCorrection)
    assert result.region == region and result.gravity == .005
    assert zero.delta_c == 0. and zero.region == "solid"
    check_shift(G*result.layer_coefficients, G*zero.layer_coefficients)
    check_shift(G*result.halfspace_coefficient, G*zero.halfspace_coefficient)
    f, s = zero.layer_coefficients
    h = zero.halfspace_coefficient
    check_shift(result.delta_c, .005*{"fluid": f, "solid": s+h, "all": f+s+h}[region])
    check_shift(G*result.solid_coefficient, G*(s+h))
    diag = result.diagnostics
    assert diag.mode_verified and diag.convergence == "not_evaluated"
    assert diag.availability["layer_coefficients"] == "computed"
    assert diag.convergence_by_quantity["delta_c"] == "not_evaluated"
    assert "delta_u" not in diag.availability
    copy = result.layer_coefficients
    copy[:] = np.nan
    assert np.all(np.isfinite(result.layer_coefficients))


def test_identical_material_boundaries_and_empty_finite_stack():
    def correction(layers, heights):
        model = d26.create_layer_cake_model(layers, heights, HS)
        return d26.compute_gravity_phase_correction(d26.compute_dispersion(model, period=100.))

    bare = correction([], [])
    assert bare.layer_coefficients.shape == (0,)
    assert bare.fluid_coefficient == bare.solid_layers_coefficient == 0.
    check_shift(bare.delta_c, G*bare.halfspace_coefficient)
    original = correction([WATER, CRUST], [3., 20.])
    split = correction([WATER, WATER, CRUST, CRUST, HS], [1., 2., 8., 12., 100.])
    a, b, c, d, e = split.layer_coefficients
    check_shift(G*np.array([a+b, c+d, e+split.halfspace_coefficient]),
                G*np.append(original.layer_coefficients, original.halfspace_coefficient))
    check_shift(split.delta_c, original.delta_c)


def test_validation_and_capabilities():
    dry = d26.create_layer_cake_model([CRUST], [20.], HS)
    grid = d26.create_grid_model([0., 20.], [HS, HS], interpolation="stiffness")
    loaded = d26.Material(WATER.rho, WATER.A, WATER.C, WATER.F, 0., 0., G)
    wet = d26.create_layer_cake_model([loaded, CRUST], [3., 20.], HS)
    sphere = d26.create_layer_cake_model([CRUST], [20.], HS, geometry=d26.Geometry("spherical_cps"))
    flat = d26.earth_flattening_transformation(sphere, wave="Rayleigh")

    def supported(model, wave):
        cap, = [x for x in d26.get_capabilities(model, wave=wave)
                if x.operation == "gravity_phase_correction"]
        assert cap.method == "analytical"
        return cap.supported

    assert supported(dry, "Rayleigh") and supported(flat, "Rayleigh")
    ordinary = d26.compute_dispersion(dry, period=20.)
    for kwargs in ({"gravity": -G}, {"gravity": np.inf}, {"gravity": np.nan}, {"region": "tail"}):
        with pytest.raises(d26.Error) as e:
            d26.compute_gravity_phase_correction(ordinary, **kwargs)
        assert e.value.code == "invalid_argument"
    for model, wave in [(dry, "Love"), (grid, "Rayleigh"), (wet, "Rayleigh"), (sphere, "Rayleigh")]:
        assert not supported(model, wave)
        solution = d26.compute_dispersion(model, period=20., wave=wave)
        with pytest.raises(d26.Error) as e:
            d26.compute_gravity_phase_correction(solution)
        assert e.value.code == ("invalid_argument" if model is wet else "unsupported")
    solution = d26.compute_dispersion(flat, period=20.)
    # The gravity load and both shifts are in the explicitly flattened frame.
    result = d26.compute_gravity_phase_correction(solution)
    expected = determinant_shifts(solution, G*np.eye(2))
    check_shift(G*np.append(result.layer_coefficients, result.halfspace_coefficient), expected)
    check_shift(result.delta_c, sum(expected))
    with pytest.raises(d26.Error) as e:
        d26.compute_gravity_phase_correction(d26.apply_cps_spherical_correction(solution))
    assert e.value.code == "unsupported"
