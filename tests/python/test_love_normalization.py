"""Love energy and weak-form derivatives across evanescent intervals."""

import math

import numpy as np
import pytest

import disper26 as d26
import disper26py as raw


MEDIA = [(5., 9., 3.5), (2., 3.8, 2.3), (3.5, 6.2, 2.7), (4.5, 8., 3.3)]
OMEGA = 4 * math.pi
# Independent single-guide solution. At the upper and lower boundaries
# use the impedances L*nu*tanh(nu*h) and the upward impedance of the
# halfspace through the lower barrier. Differentiate the unwrapped guide
# phase q*h - atan(Z_top/(L*q)) - atan(Z_bottom/(L*q)) = 13*pi at 100 digits.
U = 1.7747173051397531
H_RHO = 0.5153281021576607
DZ = [0.0409692736435931, -0.0409692736435931, -2.2648610719646695e-76]


def solve(z1=5., split=None):
    depths = [0., z1, 20., 40.]
    media = MEDIA.copy()
    if split is not None:
        depths.insert(1, split)
        media.insert(0, media[0])
    vs, vp, rho = zip(*media)
    model = d26.create_model(depths, kind="layer_cake", vs=vs, vp=vp, rho=rho)
    sol = d26.compute_dispersion(model, period=.5, wave="Love", mode=13,
                                 outputs=("phase_velocity", "group_velocity"))
    assert sol.diagnostics.mode_verified and d26.compute_mode_count(sol) == 13
    return sol


def test_surface_normalized_energy_and_physical_boundaries():
    sol = solve()
    np.testing.assert_allclose(sol.group_velocity, U, rtol=1e-10, atol=0.)
    for subdivisions in (1, 10):
        e = d26.compute_energy_integrals(sol, options=d26.Options(num_sub_layers=subdivisions))
        np.testing.assert_allclose([e.I1, e.I2, e.I3, e.group_velocity],
                                   [4.222119836711199e24, 6.667304403573045e26,
                                    1.6917657604070543e25, U], rtol=1e-10, atol=0.)
        np.testing.assert_allclose(e.I2, OMEGA**2 * e.I1, rtol=1e-10, atol=0.)
    gradient = d26.compute_interface_kernels(sol).gradient
    # The third interface is at 40 km, after two interior sampling points.
    np.testing.assert_allclose(gradient, DZ, rtol=1e-9, atol=0.)
    for step in (1e-4, 5e-5):
        delta = solve(5.+step).phase_velocity - solve(5.-step).phase_velocity
        np.testing.assert_allclose(gradient[0], delta/(2*step), rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("backend", ["dual", "vector", "vector_dyn"])
def test_matched_cap_hessian_and_adjacent_doubles(backend):
    sol = solve()
    options = d26.Options(backend=backend)
    h = d26.compute_hessian(sol, basis="stiffness", options=options)
    # Fixed stiffness, second layer density (public index 11, raw VTI index 6).
    np.testing.assert_allclose(h.hessian[11, 11], H_RHO, rtol=1e-9, atol=1e-11)
    c = sol.phase_velocity
    layers = [raw.create_isotropic_parameters(*v) for v in MEDIA]
    for v in (np.nextafter(c, 0.), c, np.nextafter(c, math.inf)):
        result = raw.compute_hessian_variational_ad_love_layer_cake(
            layers[:-1], [5., 15., 20.], layers[-1], OMEGA, v,
            sensitivity_mode="VTI", backend=backend)
        np.testing.assert_allclose(result["hessian"][6, 6], H_RHO, rtol=1e-9, atol=1e-11)


def test_split_cap_preserves_physical_derivatives_and_risk():
    sol = solve()
    reference = d26.compute_hessian(sol, basis="stiffness")
    info = d26.compute_love_normalization_diagnostics(sol)
    assert info.phase_risk and info.energy_risk and info.derivative_risk
    assert info.derivative_path == "matched_cap" and info.energy_path == "two_ended"
    # Tie the parameters of the two copies before comparing derivatives.
    projection = np.vstack((np.eye(24)[:6], np.eye(24)))
    for split in (1e-4, 2.5):
        other = solve(split=split)
        report = d26.compute_love_normalization_diagnostics(other)
        np.testing.assert_allclose(report.max_phase_exponent, info.max_phase_exponent,
                                   rtol=1e-12, atol=0.)
        np.testing.assert_allclose(d26.compute_interface_kernels(other).gradient,
                                   [0., *DZ], rtol=1e-9, atol=0.)
        np.testing.assert_allclose(d26.compute_energy_integrals(other).group_velocity,
                                   U, rtol=1e-10, atol=0.)
        h = d26.compute_hessian(other, basis="stiffness")
        np.testing.assert_allclose(projection.T @ h.hessian @ projection,
                                   reference.hessian, rtol=1e-9, atol=1e-11)


def test_lower_barrier_diagnostic_is_on_demand():
    model = d26.create_layer_cake_model(
        [d26.create_isotropic_parameters(*v) for v in MEDIA[1:3]],
        [15., 20.], d26.create_isotropic_parameters(*MEDIA[-1]))
    sol = d26.compute_dispersion(model, period=.5, wave="Love", mode=13)
    raw.reset_dispersion_eval_counts()
    count = sol.diagnostics.mode_count_evaluations
    report = d26.compute_love_normalization_diagnostics(sol)
    assert report.level == 0 and report.max_phase_exponent == 0.
    assert report.max_exponent > 80. and report.energy_risk
    assert not report.phase_risk and not report.derivative_risk
    assert report.derivative_path == "scaled_upward"
    assert raw.get_dispersion_eval_counts()["total"] == 0
    assert sol.diagnostics.mode_count_evaluations == count
    with pytest.raises(d26.Error, match="level"):
        d26.compute_love_normalization_diagnostics(sol, level=1)
    with pytest.raises(d26.Error, match="Love"):
        d26.compute_love_normalization_diagnostics(
            d26.compute_dispersion(model, period=10., wave="Rayleigh"))


def test_grid_and_reduced_hessian_match_tied_layer_parameters():
    media = [d26.create_isotropic_parameters(*v) for v in MEDIA]
    grid = d26.create_grid_model([0., 1., 1., 16., 16., 36., 36.],
                                 [m for m in media for _ in range(2)][:-1],
                                 interpolation="stiffness")
    single = d26.create_layer_cake_model(media[:-1], [1., 15., 20.], media[-1])
    s, ref = [d26.compute_dispersion(m, period=.5, wave="Love", mode=13)
              for m in (grid, single)]
    for level in range(s.diagnostics.generated_level + 1):
        report = d26.compute_love_normalization_diagnostics(s, level=level)
        assert report.level == level and report.energy_risk
        assert d26.compute_mode_count(s, level=level) == 13
    np.testing.assert_allclose(d26.compute_interface_kernels(s).gradient,
                               d26.compute_interface_kernels(ref).gradient,
                               rtol=1e-9, atol=1e-11)
    # The three active stiffness axes of the guide move at both end nodes.
    jac = np.zeros((42, 3))
    jac[15:18] = jac[21:24] = np.eye(3)
    expected = d26.compute_hessian(ref, basis="stiffness").hessian[9:12, 9:12]
    for backend in ("dual", "vector", "vector_dyn"):
        options = d26.Options(backend=backend)
        full = d26.compute_hessian(s, basis="stiffness", options=options)
        reduced = d26.compute_hessian_reduced(s, jac, options=options)
        np.testing.assert_allclose(jac.T @ full.hessian @ jac, expected,
                                   rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(reduced.hessian, expected, rtol=1e-9, atol=1e-11)
