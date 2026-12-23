"""Only a uniform, internally gravitating ocean uses the new mode order."""

import math

import numpy as np
import pytest

import disper26 as api
import disper26py as dp

from test_compliance import CASES, G, public, stack


@pytest.mark.parametrize("period,seed", CASES)
def test_coupled_order_and_saved_recount(period, seed):
    m = stack()
    w = 2*math.pi/period
    model = public(m)
    for mode in (0, 1):
        s = api.compute_dispersion(model, period=period, mode=mode,
                                   outputs=("phase_velocity", "group_velocity", "hv_ratio"))
        c = s.phase_velocity
        if mode == 0:
            assert c == pytest.approx(seed, abs=1.e-12)
        else:
            assert c > 3
        assert np.isfinite([s.group_velocity, s.hv_ratio]).all()
        assert api.compute_mode_count(s) == mode
        for offset, expected in [(-1.e-5, mode), (0, mode), (1.e-5, mode+1)]:
            v = c*(1+offset)
            info = dp.debug_mode_count(*m, w, v, "Rayleigh")
            assert info["status"] == "ok"
            assert info["n_integer"] == dp.compute_mode_count(*m, w, v) == expected
            assert info["signed_count"] == sum(t["contribution"] for t in info["crossings"])
        if mode == 0:
            # Differentiate the same public phase branch in frequency.
            speeds = [api.compute_dispersion(model, period=period/(1+j)).phase_velocity
                      for j in (-1.e-5, 1.e-5)]
            u = c/(1-(speeds[1]-speeds[0])/(2.e-5*c))
            assert s.group_velocity == pytest.approx(u, rel=1.e-6)
            energy = api.compute_energy_integrals(s)
            assert energy.I2 == pytest.approx(w*w*energy.I1, rel=1.e-9, abs=0)
            assert energy.group_velocity == pytest.approx(u, rel=1.e-6)
            e = dp.compute_eigenfunctions_rayleigh(*m, w, c, 8)
            bed = np.flatnonzero(~e["is_fluid"])[0]
            for y in ("uz", "szz"):
                np.testing.assert_allclose(e[y][bed], e[y][bed-1], rtol=1.e-12)
            np.testing.assert_allclose(e["ur"][bed]/e["uz"][bed], s.hv_ratio, rtol=1.e-9)


def test_orientation_splitting_and_velocity_threshold():
    layers, h, hs = stack()
    w = 2*math.pi/100
    f, s = layers
    for ls, thickness in [(layers, h), ([f, f, s, s], [1., 2., 4., 16.])]:
        for c, expected in [(.1, -1), (.15, 0), (G/w, 0), (4.055, 1)]:
            d = dp.debug_mode_count(ls, thickness, hs, w, c, "Rayleigh")
            signed = sum(x["contribution"] for x in d["crossings"] if ls[x["layer_index"]].c44 == 0)
            assert signed == expected
            assert d["n_integer"] == 1+expected
        # The same zero moves across the bed into the solid. Its sign
        # reverses there, and the total order must be continuous.
        d = dp.debug_mode_count(ls, thickness, hs, w, 4.06, "Rayleigh")
        assert d["signed_count"] == -1 and d["n_integer"] == 2
        assert ls[d["crossings"][0]["layer_index"]].c44 > 0
    # Absolute gravity scaling is physical. A nonzero scale is not a flag.
    scaled = dp.create_fluid_parameters(1.5, 1.03, 2*G, .5)
    for c in (.1, .15, 4.06):
        assert dp.compute_mode_count([scaled, s], h, hs, w, c) == dp.compute_mode_count(layers, h, hs, w, c)


def test_dry_and_gravity_disabled_paths():
    layers, h, hs = stack(0)
    for period, _ in CASES:
        w = 2*math.pi/period
        for c in (.031, .05, .1, .15, 1.49, 1.5, 2.9, 3.2, 4.1, 4.45):
            base = dp.debug_mode_count(layers, h, hs, w, c, "Rayleigh")
            for settings in [(), (0., 1., 0.), (G, 0., 0.), (0., 0., 1.)]:
                f = dp.create_fluid_parameters(1.5, 1.03, *settings)
                d = dp.debug_mode_count([f, layers[1]], h, hs, w, c, "Rayleigh")
                assert d == base
    for g, internal, surface in [(G, 0., 1.), (G, 1., 1.)]:
        f = dp.create_fluid_parameters(1.5, 1.03, g, internal, surface)
        # The nonstandard surface equation retains its old count.
        assert dp.compute_mode_count([f, layers[1]], h, hs, 2*math.pi/100, .15) == 0
    layers[1].gravity = G
    assert dp.compute_mode_count(layers, h, hs, 2*math.pi/100, .15) == 0
    assert dp.compute_mode_count(layers[1:], h[1:], hs, 2*math.pi/100, .15) == 0


def test_low_velocity_and_multi_mode_counts():
    for period, model, roots in [
        (100, stack(G, [[.5, 1.7, 1.9], [4.5, 8., 3.3]]),
         [.136538412856, 1.06040651867, 4.01985453007]),
        (10, stack(), [.0156077682267, 2.80026985055, 4.34901753558]),
    ]:
        w = 2*math.pi/period
        for i, root in enumerate(roots):
            c = api.compute_dispersion(public(model), period=period, mode=i).phase_velocity
            assert c == pytest.approx(root, abs=1.e-9)
            for factor, count in [(.99999, i), (1., i), (1.00001, i+1)]:
                assert dp.compute_mode_count(*model, w, c*factor) == count


def test_checked_curve_across_the_old_lower_bound():
    model = public(stack())
    periods = [20., 30., 40., 60., 100., 200., 30.]
    curve = api.compute_dispersion_curve(model, periods=periods, mode=0)
    for s, period in zip(curve.solutions, periods):
        assert s.diagnostics.mode_verified and api.compute_mode_count(s) == 0
        assert s.phase_velocity == pytest.approx(dict(CASES)[period], abs=1.e-10)


def test_saved_roots_near_critical_velocity():
    model = public(stack())
    for period in np.geomspace(5., 400., 101):
        sol = api.compute_dispersion(model, period=period)
        assert api.compute_mode_count(sol) == 0, period


def test_checked_layer_cake_window_keeps_global_order():
    # At 20 s the external mode lies below 0.1 km/s. The first
    # in-window root is the Rayleigh wave with global index 1.
    def curve(mode, lower, periods):
        return dp.compute_dispersion_curve_layer_cake(
            *stack(), periods=periods, wave_type="Rayleigh", branch=mode,
            c_min=lower, c_max=4.4, verify_branch=True)["phase_velocities"]

    with pytest.raises(RuntimeError, match="outside the velocity interval"):
        curve(0, .1, [20., 30.])
    periods = [20., 30., 40., 60., 100.]
    np.testing.assert_allclose(curve(0, .01, periods), [dict(CASES)[t] for t in periods],
                               rtol=0, atol=1.e-10)
    np.testing.assert_allclose(curve(1, .1, periods),
                               [api.compute_dispersion(public(stack()), period=t, mode=1).phase_velocity
                                for t in periods], rtol=0, atol=1.e-10)


def soft_stack(height=1.8, ocean=3.):
    m = stack(G, [[.05, 1.6, 1.7], [4.5, 8., 3.3]], (height,))
    m[1][0] = ocean
    return m


def test_checked_prediction_preserves_order_over_sediment():
    m = soft_stack()

    def curve(periods):
        return dp.compute_dispersion_curve_layer_cake(
            *m, periods=periods, branch=1, c_min=.01, c_max=4.4,
            verify_branch=True)["phase_velocities"][-1]

    c = curve([17., 33.])
    assert c == pytest.approx(curve([33.]), rel=1.e-9)
    assert [dp.compute_mode_count(*m, 2*math.pi/33, c*j)
            for j in (.99999, 1.00001)] == [1, 2]


@pytest.mark.parametrize("period,ocean,mode", [
    (33., 3., 0), (30., 3., 1), (30., 8., 0), (30., 8., 1)])
def test_soft_mode_recount(period, ocean, mode):
    m = soft_stack(ocean=ocean)
    s = api.compute_dispersion(public(m), period=period, mode=mode)
    assert s.diagnostics.mode_verified
    assert api.compute_mode_count(s) == mode
    assert [dp.compute_mode_count(*m, 2*math.pi/period, s.phase_velocity*j)
            for j in (.99999, 1., 1.00001)] == [mode, mode, mode+1]


def test_slow_gravity_mode_below_half_shear_speed():
    m = soft_stack(height=3.)
    w = 2*math.pi/200
    c = dp.search_roots(*m, w, .002, .025, 500, "Rayleigh")[0]
    s = api.compute_dispersion(public(m), period=200., mode=0)
    assert s.phase_velocity == pytest.approx(c, abs=1.e-10)
    assert api.compute_mode_count(s) == 0


def test_tracking_below_provisional_floor():
    model = public(soft_stack(height=3.))
    periods = [200., 201., 202.]
    speeds = [api.compute_dispersion(model, period=t).phase_velocity for t in periods]
    c = speeds[0]
    initial = api.compute_dispersion(model, period=200., options=api.Options(
        method="continuation", c_guess=c))
    assert initial.phase_velocity == pytest.approx(c, abs=1.e-10)
    for verify in ("none", "endpoints"):
        options = api.Options(verify=verify, c_range=(.8*c, 1.2*c), on_violation="error")
        curve = api.compute_dispersion_curve(model, periods=periods, options=options)
        np.testing.assert_allclose(curve.phase_velocity, speeds, rtol=1.e-9)


def test_velocity_grid_keeps_uniform_ocean_gravity():
    reference = public(stack())
    water, crust = reference.materials
    model = api.create_grid_model([0., 3., 3., 23., 23.],
        [water, water, crust, crust, reference.halfspace], interpolation="velocity")
    outputs = ("phase_velocity", "group_velocity", "hv_ratio")
    target = api.compute_dispersion(reference, period=100., outputs=outputs)
    for context in (None, api.create_dispersion_context()):
        sol = api.compute_dispersion(model, period=100., outputs=outputs, context=context)
        for key in outputs:
            assert getattr(sol, key) == pytest.approx(getattr(target, key), rel=1.e-9)
        assert api.compute_mode_count(sol) == 0
        assert api.compute_energy_integrals(sol).group_velocity == pytest.approx(
            target.group_velocity, rel=1.e-9)


def test_bed_localized_wave_normalization_and_energy():
    m = soft_stack(ocean=8.)
    model = public(m)
    w = 2*math.pi/30
    s = api.compute_dispersion(model, period=30., mode=0, outputs=("group_velocity",))
    c = s.phase_velocity
    speeds = [api.compute_dispersion(model, period=30./(1+j)).phase_velocity
              for j in (-1.e-5, 1.e-5)]
    u = c/(1-(speeds[1]-speeds[0])/(2.e-5*c))
    energy = api.compute_energy_integrals(s)
    assert s.group_velocity == pytest.approx(u, rel=1.e-6)
    assert energy.I2 == pytest.approx(w*w*energy.I1, rel=1.e-9)
    # Propagate [1, 0] down from the free surface in the uniform fluid.
    trace = dp.compute_eigenfunctions_rayleigh(*m, w, c, 8)
    t = (G/(w*c))**2-1
    nu = math.sqrt((w/c)**2+(w/1.5)**2*t)
    stress = -1.03*w*w*t*math.sinh(8*nu)/nu
    assert trace["uz"][0] == pytest.approx(1.)
    assert trace["szz"][trace["is_fluid"]][-1] == pytest.approx(stress, rel=1.e-9)


def test_group_velocity_alias_for_deep_ocean():
    m = stack()
    s = api.compute_dispersion(public(m), period=10., outputs=("group_velocity",))
    args = (*m, 2*math.pi/10, s.phase_velocity, "Rayleigh")
    assert dp.calculate_group_velocity(*args) == dp.compute_group_velocity_ad(*args)
    assert dp.compute_group_velocity_ad(*args) == pytest.approx(s.group_velocity, rel=1.e-6)
    curvature = api.compute_frequency_curvature(s)
    assert curvature.group_velocity == pytest.approx(s.group_velocity, rel=1.e-6)
    # At kh > 120 the finite-depth term is below binary64 resolution.
    assert curvature.group_velocity_omega_derivative == pytest.approx(
        -s.group_velocity/args[3], rel=1.e-6)


def test_recount_from_log_coordinate():
    m = stack(G, [[.05, 1.6, 1.9], [4.5, 8., 3.3]], (5.,))
    m[1][0] = 6.
    # This saved 500 s root is valid for counting even though it lies
    # beyond a fold on the path from the rigid ocean.
    c = .011203505339591843
    assert [dp.compute_mode_count(*m, 2*math.pi/500, c*j)
            for j in (.99999, 1., 1.00001)] == [0, 0, 1]
    # At 400 s the same model has a continuous path to full loading.
    w = 2*math.pi/400
    r = dp.compliance.compute_kernels_variational_layer_cake(*m, w, branch="external_gravity")
    assert dp.compute_mode_count(*m, w, r["phase_velocity"]) == r["diagnostics"]["mode"] == 0


def test_oscillatory_cowling_energy():
    m = stack()
    w = 2*math.pi/10
    s = api.compute_dispersion(public(m), period=10., mode=1, outputs=("group_velocity",))
    energy = api.compute_energy_integrals(s)
    assert energy.I2 == pytest.approx(w*w*energy.I1, rel=1.e-9)
    assert energy.group_velocity == pytest.approx(s.group_velocity, rel=1.e-9)
    # The adaptive solid mesh caps each layer at 64 substeps. Divide
    # each material into 64 identical slabs for 4096 intervals per layer.
    (f, crust), (h, d), hs = m
    split = ([f]*64+[crust]*64, [h/64]*64+[d/64]*64, hs)
    trace = dp.compute_eigenfunctions_rayleigh(*split, w, s.phase_velocity, 64)
    trap = dp.compute_energy_integrals(trace, *split, w, s.phase_velocity, "Rayleigh")
    assert trap[-1] == pytest.approx(s.group_velocity, rel=1.e-6)


@pytest.mark.parametrize("period", [1., 2., 3.])
def test_oscillatory_energy_thick_evanescent_crust(period):
    (f, crust), (h, d), hs = stack()
    w = 2*math.pi/period
    values = []
    for n in (1, 8):
        model = public(([f]+[crust]*n, [h]+[d/n]*n, hs))
        sol = api.compute_dispersion(model, period=period, mode=1, outputs=("group_velocity",))
        e = api.compute_energy_integrals(sol)
        assert e.I2 == pytest.approx(w*w*e.I1, rel=1.e-9)
        assert e.group_velocity == pytest.approx(sol.group_velocity, rel=1.e-9)
        values.append([e.I1, e.I2, e.I3])
    np.testing.assert_allclose(*values, rtol=1.e-9)
