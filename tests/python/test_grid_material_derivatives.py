"""Public GRID material derivatives at a fixed, verified root trace."""
import warnings

import numpy as np
import pytest

import disper26 as dp
import disper26py as raw


pytestmark = pytest.mark.filterwarnings("error::disper26.ConvergenceWarning")
PHASE = "phase_velocity"
GROUP = "group_velocity"


@pytest.mark.parametrize("wave", ["Rayleigh", "Love"])
@pytest.mark.filterwarnings("ignore::disper26.ConvergenceWarning")
def test_log_hessian_includes_curvature_across_node_panels(wave):
    z = np.linspace(0., 75., 11)
    vs = np.linspace(3., 4.55, len(z))
    vp = np.linspace(5.4, 8.22, len(z))
    rho = np.linspace(2.55, 3.35, len(z))
    model = dp.create_grid_model(z, vs=vs, vp=vp, rho=rho, interpolation="stiffness")
    sol = dp.compute_dispersion(model, period=26., wave=wave)
    opt = dp.Options(backend="vector", max_levels=2)
    v = dp.compute_hessian(sol, basis="velocity_vti", options=opt)
    log_v = dp.compute_hessian(sol, basis="log_velocity_vti", options=opt)
    x = np.column_stack([rho, vp, vp, vs, vs, np.ones_like(vs)]).ravel()
    expected = x[:, None] * v.hessian * x + np.diag(x * v.gradient)
    # Compare whole arrays at double precision, including the last partial
    # panel and the density, velocity and eta coordinates of the halfspace.
    assert np.linalg.norm(log_v.hessian - expected) <= 1e-14 * np.linalg.norm(expected)
    assert np.linalg.norm(log_v.gradient - x * v.gradient) <= 1e-14 * np.linalg.norm(x * v.gradient)


def solve(wave, interpolation="stiffness", geometry=None, levels=5,
          upper=18., lower=43., bottom_vs=4.55):
    model = dp.create_grid_model(
        [0., upper, upper, lower, lower, 75.],
        vs=[3., 3.55, 4.04, 4.25, 4.42, bottom_vs],
        vp=[5.4, 6.3, 7.2, 7.6, 7.92, 8.22],
        rho=[2.55, 2.75, 3.05, 3.18, 3.25, 3.35],
        interpolation=interpolation, geometry=geometry or dp.Geometry())
    # Deliberately short dispersion traces can miss the phase tolerance.
    # Keep the kernel warnings from the subsequent calls visible.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.ConvergenceWarning)
        return dp.compute_dispersion(model, period=26., wave=wave,
                                     options=dp.Options(max_steps=levels))


@pytest.mark.parametrize("wave", ["Rayleigh", "Love"])
@pytest.mark.parametrize("interpolation,outputs", [
    ("stiffness", (PHASE, GROUP)), ("velocity", (PHASE, GROUP)), ("velocity", (PHASE,))])
def test_kernel_warning_uses_accepted_dispersion_trace(wave, interpolation, outputs):
    sol = solve(wave, interpolation, levels=2)
    last = sol.diagnostics.accepted_level
    assert 0 < last <= 2
    reason = f"derivative_tolerance on the accepted dispersion trace ending at level {last}"
    gradients = []
    for limit in (0, 8):
        with pytest.warns(dp.ConvergenceWarning, match=reason):
            result = dp.compute_kernels(sol, basis="velocity_vti", outputs=outputs,
                                        options=dp.Options(max_levels=limit))
        diag = result.diagnostics
        assert diag.status == "warning" and diag.convergence == "not_converged"
        assert diag.accepted_level == diag.generated_level == last
        assert not any("refinement limit" in msg.lower() for msg in diag.messages)
        gradients.append(result.gradients)
    for name in outputs:
        np.testing.assert_array_equal(gradients[0][name], gradients[1][name])
    with pytest.raises(dp.Error, match=reason) as exc:
        dp.compute_kernels(sol, basis="velocity_vti", outputs=outputs,
                           options=dp.Options(max_levels=8, strict=True))
    assert exc.value.code == "not_converged"


def test_phase_only_refinement_does_not_extend_joint_kernel_check():
    sol = solve("Rayleigh", levels=2)
    assert sol.diagnostics.accepted_level == 2
    # Populate the shared root cache beyond the accepted dispersion level.
    with pytest.warns(dp.ConvergenceWarning, match="Refinement limit"):
        phase = dp.compute_kernels(sol, basis="stiffness", options=dp.Options(max_levels=4))
    assert phase.diagnostics.accepted_level == 4
    # A 1% threshold separates the two extrapolation changes on this mesh.
    opts = dict(max_levels=4, derivative_tolerance=0.01)
    with pytest.warns(dp.ConvergenceWarning, match="trace ending at level 2"):
        both = dp.compute_kernels(sol, basis="stiffness", outputs=(PHASE, GROUP),
                                  options=dp.Options(**opts))
    states = both.diagnostics.convergence_by_quantity
    assert states[PHASE] == "converged" and states[GROUP] == "not_converged"
    with pytest.raises(dp.Error, match="group_velocity.*derivative_tolerance") as exc:
        dp.compute_kernels(sol, basis="stiffness", outputs=(PHASE, GROUP),
                           options=dp.Options(strict=True, **opts))
    assert PHASE not in str(exc.value)


def test_phase_gradient_stops_before_limit_when_level_change_grows():
    vs = np.array([3., 3.4, 4.5])
    model = dp.create_grid_model([0., 10., 30.], vs=vs, vp=1.8 * vs,
                                 rho=[2.5] * 3, interpolation="stiffness")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.ConvergenceWarning)
        sol = dp.compute_dispersion(model, period=1., mode=2, options=dp.Options(max_steps=2))
    # The gradient step increases at level 2, so the result retains level 1.
    reason = "derivative_tolerance at the accepted gradient level 1"
    with pytest.warns(dp.ConvergenceWarning, match=reason):
        phase = dp.compute_kernels(sol, basis="stiffness", options=dp.Options(max_levels=3))
    assert phase.diagnostics.accepted_level == 1
    assert phase.diagnostics.generated_level == 3
    with pytest.raises(dp.Error, match=reason):
        dp.compute_kernels(sol, basis="stiffness", options=dp.Options(max_levels=3, strict=True))


def test_strict_kernel_requires_an_estimate_for_every_requested_gradient():
    sol = solve("Rayleigh")
    strict = dp.Options(strict=True)
    joint = dp.compute_kernels(sol, basis="stiffness", outputs=(PHASE, GROUP), options=strict)
    assert joint.diagnostics.convergence == "converged"
    group = dp.compute_kernels(sol, basis="stiffness", outputs=(GROUP,))
    np.testing.assert_array_equal(joint.gradients[GROUP], group.gradients[GROUP])
    assert group.diagnostics.convergence == "not_evaluated"
    with pytest.raises(dp.Error, match="group_velocity.*no independent error estimate"):
        dp.compute_kernels(sol, basis="stiffness", outputs=(GROUP,), options=strict)
    coarse = solve("Rayleigh", levels=0)
    with pytest.raises(dp.Error, match="phase_velocity.*no independent error estimate"):
        dp.compute_kernels(coarse, basis="stiffness", outputs=(PHASE, GROUP), options=strict)


@pytest.mark.parametrize("wave", ["Rayleigh", "Love"])
@pytest.mark.parametrize("interpolation", ["stiffness", "velocity"])
@pytest.mark.parametrize("geometry", [dp.Geometry(), dp.Geometry("spherical_ba97")])
@pytest.mark.filterwarnings("ignore::disper26.ConvergenceWarning")
def test_material_projection_at_coarse_and_fine_roots(wave, interpolation, geometry):
    for levels in (0, 5):
        solution = solve(wave, interpolation, geometry, levels)
        basis = "velocity_vti"
        result = dp.compute_kernels(solution, basis=basis, outputs=(PHASE, GROUP))
        phase_ad = dp.compute_kernels(solution, basis=basis, options=dp.Options(method="ad"))
        group = dp.compute_kernels(solution, basis=basis, outputs=(GROUP,))
        assert result.diagnostics.method == "variational_frequency_ad"
        assert result.diagnostics.accepted_level == solution.diagnostics.accepted_level
        assert result.diagnostics.mode_verified
        if levels == 0:
            assert result.diagnostics.convergence == "not_evaluated"
        else:
            assert np.isfinite(result.diagnostics.relative_error)
            for name in (PHASE, GROUP):
                assert result.diagnostics.convergence_by_quantity[name] in (
                    "converged", "not_converged")
        # Even at L0 the phase gradient must match the propagation derivative.
        # The established frequency quadrature must be independent of outputs.
        np.testing.assert_allclose(result.gradients[PHASE], phase_ad.gradient,
                                   rtol=1e-8, atol=1e-10)
        np.testing.assert_array_equal(result.gradients[GROUP], group.gradients[GROUP])
        if interpolation == "velocity":
            phase = dp.compute_kernels(solution, basis=basis)
            assert phase.diagnostics.method == "variational"
            np.testing.assert_allclose(phase.gradient, phase_ad.gradient,
                                       rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("wave", ["Love", "Rayleigh"])
def test_flat_interface_hessian_mixed_partials(wave):
    # 36 material and two interface coordinates span two 16-column blocks
    # and a partial block containing both halfspace and depth derivatives.
    solution = solve(wave)
    options = dp.Options(max_levels=5)
    rows = np.vstack([
        dp.compute_interface_hessian_row(solution, interface_index=i,
            basis="velocity_iso", options=options).hessian for i in range(2)])
    np.testing.assert_allclose(rows[0, -1], rows[1, -2], rtol=1e-7, atol=1e-12)

    def diff(name, value, step, fn):
        plus, minus = [solve(wave, **{name: value + sign * step}) for sign in (1, -1)]
        assert plus.diagnostics.accepted_level == minus.diagnostics.accepted_level
        return (fn(plus) - fn(minus)) / (2 * step)

    def depth(sol):
        return dp.compute_interface_kernels(sol, options=options).gradient

    def material(sol):
        return dp.compute_kernels(sol, basis="velocity_iso", options=dp.Options(method="ad")).gradient

    for scale in (1., .5):
        # Use the same central-difference budget as the spherical row check.
        np.testing.assert_allclose(rows[:, 15], diff("bottom_vs", 4.55, scale * 1e-4, depth),
                                   rtol=3e-5, atol=1e-7)
        np.testing.assert_allclose(rows[:, -2], diff("upper", 18., scale * .01, depth),
                                   rtol=3e-5, atol=1e-7)
        np.testing.assert_allclose(rows[0, :-2], diff("upper", 18., scale * .01, material),
                                   rtol=3e-5, atol=1e-7)


@pytest.mark.parametrize("interpolation", ["stiffness", "velocity"])
def test_rayleigh_buried_low_velocity_layer_retains_propagation_ad(interpolation):
    z = [0., 3., 3., 18., 18., 38., 38.]
    vs = [5., 5., 2., 2., 3.5, 3.5, 4.5]
    vp = [9., 9., 3.8, 3.8, 6.2, 6.2, 8.]
    rho = [3.5, 3.5, 2.3, 2.3, 2.7, 2.7, 3.3]
    model = dp.create_grid_model(z, vs=vs, vp=vp, rho=rho, interpolation=interpolation)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.ConvergenceWarning)
        traced = dp.compute_dispersion(model, period=1.5, mode=2, options=dp.Options(max_steps=2))
        sol = dp.compute_dispersion(model, period=1.5, mode=2, options=dp.Options(max_steps=0))
    assert traced.diagnostics.accepted_level > 0
    fallback = dp.compute_kernels(traced, basis="stiffness", outputs=(PHASE, GROUP))
    assert fallback.diagnostics.method == "ad+variational_frequency_ad"
    assert fallback.diagnostics.convergence == "not_evaluated"
    assert fallback.diagnostics.status == "ok"
    with pytest.raises(dp.Error, match="no independent error estimate") as exc:
        dp.compute_kernels(traced, basis="stiffness", outputs=(PHASE, GROUP),
                           options=dp.Options(strict=True))
    assert exc.value.code == "not_converged"
    ref = dp.compute_kernels(sol, basis="stiffness", options=dp.Options(method="ad"))
    both = dp.compute_kernels(sol, basis="stiffness", outputs=(PHASE, GROUP))
    assert both.diagnostics.method == "ad+variational_frequency_ad"
    np.testing.assert_array_equal(both.gradients[PHASE], ref.gradient)
    if interpolation == "velocity":
        phase = dp.compute_kernels(sol, basis="stiffness")
        assert phase.diagnostics.method == "ad"
        np.testing.assert_array_equal(phase.gradient, ref.gradient)
        return

    check_first_interface_row(sol, z, vs, vp, rho)


def check_first_interface_row(sol, z, vs, vp, rho):
    # Compare the complete L0 row with the original dynamic-width call.
    # This checks compatibility at the same root, including depth columns.
    params = [raw.create_isotropic_parameters(*t) for t in zip(vs, vp, rho)]
    flags = list(sol.model.discontinuities)
    args = (z, params, flags, sol.period, "Rayleigh", sol.phase_velocity)
    kernels = raw.compute_kernels_ad_grid(
        *args, "VTI", 0, want_kernel_u=False, want_kernel_hv=False,
        phase_only=True, want_value_u=False, want_value_hv=False,
        phase_velocity_roots=[sol.phase_velocity], phase_accepted_level=0)[5]
    # Each positive-thickness interval contributes one boundary at level 0.
    weights = np.zeros(np.count_nonzero(np.diff(z) > 0))
    weights[0] = 1.
    ref_row = raw.compute_interface_hessian_row_variational_ad_grid(
        *args, [k.d_c for k in kernels], weights, 0, "VTI")
    result = dp.compute_interface_hessian_row(
        sol, interface_index=0, basis="stiffness", options=dp.Options(max_levels=0))
    np.testing.assert_allclose(result.hessian.ravel(), ref_row, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("depths,vs,period,fallback", [
    # Buried propagating region with both layers shorter than half a wavelength.
    ([0., .5, .5, 1.5, 1.5], [5., 5., 2., 2., 4.5], 1.5, True),
    # Only the shear wavelength limits the top layer.
    ([0., 1.51, 1.51, 2.], [3., 3., 4.5, 4.5], 1., True),
    # Only the horizontal wavelength limits the bottom layer.
    ([0., 1., 1., 3.], [3., 3., 4.5, 4.5], 1., True),
    # Same structure with a resolved bottom layer.
    ([0., 1., 1., 2.], [3., 3., 4.5, 4.5], 1., False),
])
def test_rayleigh_derivative_path_on_coarse_mesh(depths, vs, period, fallback):
    model = dp.create_grid_model(depths, vs=vs, vp=1.8 * np.array(vs),
                                 rho=[2.5] * len(vs), interpolation="stiffness")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.ConvergenceWarning)
        sol = dp.compute_dispersion(model, period=period, options=dp.Options(max_steps=0))
    both = dp.compute_kernels(sol, basis="velocity_iso", outputs=(PHASE, GROUP))
    expected = "ad+variational_frequency_ad" if fallback else "variational_frequency_ad"
    assert both.diagnostics.method == expected
    ref = dp.compute_kernels(sol, basis="velocity_iso", options=dp.Options(method="ad"))
    np.testing.assert_allclose(both.gradient, ref.gradient, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("interpolation", ["stiffness", "velocity"])
@pytest.mark.parametrize("steps", [0, 5])
def test_thick_rayleigh_layer_preserves_phase_gradient(interpolation, steps):
    # The bottom segment has the same properties as the halfspace. There
    # is no buried low-velocity layer, but the coarse mesh amplifies roundoff.
    def at(surface_vs):
        model = dp.create_grid_model([0., 1., 1., 100.], vs=[surface_vs, 3., 4.5, 4.5],
                                     vp=[5.4, 5.4, 8.1, 8.1], rho=[2.5] * 4,
                                     interpolation=interpolation)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", dp.ConvergenceWarning)
            sol = dp.compute_dispersion(model, period=1., options=dp.Options(max_steps=steps))
        assert sol.diagnostics.mode_verified and sol.mode == 0
        return sol

    sol = at(3.)
    ref = dp.compute_kernels(sol, basis="velocity_iso", options=dp.Options(method="ad"))
    both = dp.compute_kernels(sol, basis="velocity_iso", outputs=(PHASE, GROUP))
    assert both.diagnostics.method == "ad+variational_frequency_ad"
    assert both.diagnostics.convergence == "not_evaluated"
    np.testing.assert_array_equal(both.gradient, ref.gradient)
    if interpolation == "velocity":
        phase = dp.compute_kernels(sol, basis="velocity_iso")
        assert phase.diagnostics.method == "ad"
        np.testing.assert_array_equal(phase.gradient, ref.gradient)

    # Check the surface Vs component independently with two centered steps.
    for h in (1e-4, 5e-5):
        plus, minus = at(3. + h), at(3. - h)
        assert plus.diagnostics.accepted_level == sol.diagnostics.accepted_level
        assert minus.diagnostics.accepted_level == sol.diagnostics.accepted_level
        fd = (plus.phase_velocity - minus.phase_velocity) / (2 * h)
        np.testing.assert_allclose(both.gradient[0], fd, rtol=1e-8, atol=1e-10)


def test_thick_rayleigh_layer_preserves_dynamic_interface_row():
    z = [0., 1., 1., 20.]
    vs, vp, rho = [3., 3., 4.5, 4.5], [5.4, 5.4, 8.1, 8.1], [2.5] * 4
    model = dp.create_grid_model(z, vs=vs, vp=vp, rho=rho, interpolation="stiffness")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.ConvergenceWarning)
        sol = dp.compute_dispersion(model, period=1., options=dp.Options(max_steps=0))
    check_first_interface_row(sol, z, vs, vp, rho)
