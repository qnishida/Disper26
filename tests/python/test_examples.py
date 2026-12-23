"""The public practice examples must run and demonstrate their stated result."""
import numpy as np

from examples import (basic_dispersion, gradient_convergence, kernels_hessian,
                      seabed_compliance, tracking_options)


def test_layered_dispersion_has_physical_fundamental_velocities():
    curves = basic_dispersion.run()
    for wave, curve in curves.items():
        assert np.all(np.isfinite(curve.phase_velocity))
        assert np.all(curve.phase_velocity > 0.0)
        assert np.all(curve.phase_velocity < 4.5)  # Halfspace shear velocity.
        assert all(s.diagnostics.mode_verified for s in curve.solutions)
        if wave == "Love":
            assert np.all(curve.phase_velocity > 3.0)  # Layer shear velocity.

    vti = basic_dispersion.run(vti=True)
    for wave, curve in vti.items():
        np.testing.assert_array_equal(curve.periods, np.linspace(2., 20., 37))
        np.testing.assert_array_equal(curve.periods, curves[wave].periods)
        assert all(s.diagnostics.mode_verified for s in curve.solutions)
    # Only Vsh changes. The Rayleigh roots agree to the solver's root tolerance.
    np.testing.assert_allclose(vti["Rayleigh"].phase_velocity, curves["Rayleigh"].phase_velocity,
                               rtol=0, atol=curves["Rayleigh"].solutions[0].options.root_tolerance)
    assert np.all(vti["Love"].phase_velocity > curves["Love"].phase_velocity)


def test_tracking_example_checks_endpoints_and_keeps_input_order():
    curve = tracking_options.run()
    np.testing.assert_array_equal(curve.periods, [8., 8.2, 8.4, 8.6])
    assert np.isfinite(curve.phase_velocity).all()
    assert curve.solutions[0].diagnostics.mode_verified
    assert curve.solutions[-1].diagnostics.mode_verified
    assert not any(s.diagnostics.mode_verified for s in curve.solutions[1:-1])


def test_gradient_example_reaches_its_requested_phase_tolerance():
    solutions = gradient_convergence.run()
    final = solutions[-1]
    assert all(np.isfinite(s.phase_velocity) for s in solutions)
    assert final.diagnostics.convergence == "converged"
    assert final.diagnostics.relative_error <= final.options.tolerance
    assert final.diagnostics.accepted_level <= final.options.max_steps


def test_hessian_improves_the_small_vs_perturbation_predictions():
    solution, kernels, hessian, rows = kernels_hessian.run()
    kernel_axes = [(p.entity, p.index, p.name) for p in kernels.parameters]
    assert kernel_axes == [(p.entity, p.index, p.name) for p in hessian.parameters]
    assert hessian.hessian.shape == (len(kernel_axes), len(kernel_axes))
    for _, exact, linear, quadratic in rows:
        assert np.isfinite([exact, linear, quadratic]).all()
        assert exact > solution.phase_velocity
        assert abs(quadratic - exact) < abs(linear - exact)


def test_compliance_example_resolves_interfaces_and_sediment_sensitivity():
    # Use the smaller central-difference step from the material kernel tests.
    vs = 0.65
    step = vs*2.5e-5
    lower, base, upper = (seabed_compliance.run(vs+d) for d in (-step, 0., step))
    for lo, result, hi in zip(lower, base, upper):
        assert result["layer_index"] == [1, 1, 1, 2, 2, 2, -1, -1]
        assert result["depth"] == [0., .4, .8, .8, 4., 12.8, 12.8, 20.]
        derivative = (hi["dp_ratio"]-lo["dp_ratio"])/(2*step)
        np.testing.assert_allclose(result["layer_kernels"]["dp_ratio"][0, 0],
                                   derivative, rtol=1.e-6)
