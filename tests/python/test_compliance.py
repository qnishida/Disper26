"""Signed compliance of a fixed ocean and isotropic solid, in km and GPa."""

import math

import numpy as np
import pytest
from mpmath import mp

import disper26 as api
import disper26py as dp


G = 0.00980665
SOLIDS = np.array([[3.2, 5.8, 2.7], [4.5, 8., 3.3]])
# Independent high-precision roots. Also used to start the reference solves.
CASES = [(200, .16249634799126), (100, .13716629130190), (60, .093421209257898),
         (40, .062431038150556), (30, .046823304679957), (20, .031215536453443)]
OBSERVABLES = ("phase_velocity", "dp_ratio", "normalized_compliance")
COMPUTE = dp.compliance.compute_kernels_variational_layer_cake


def stack(gravity=G, solids=SOLIDS, height=(20.,)):
    ocean = dp.create_fluid_parameters(1.5, 1.03, gravity)
    materials = [dp.create_isotropic_parameters(*row) for row in solids]
    return [ocean] + materials[:-1], [3.] + list(height), materials[-1]


def public(model):
    def convert(p):
        return api.Material(p.rho, p.c11, p.c33, p.c13, p.c44, p.c66,
                            gravity=p.gravity, gravity_internal_scale=p.gravity_internal_scale)
    layers, h, hs = model
    return api.create_layer_cake_model(list(map(convert, layers)), h, convert(hs))


def reference(period, seed, solids, gravity, thickness=(20.,), loading=1., water_depth=3.):
    """Independent pressure-loaded halfspace and 4x4 solid matrix exponential.

    Use the original, unscaled water matrix. At 75 digits the 20 s
    velocity gap (~1e-28 km/s) is resolved even in perturbed models.
    """
    w = 2*mp.pi/period
    g, rho = mp.mpf(gravity), mp.mpf("1.03")
    s, p, density = map(mp.mpf, solids[-1])
    heights = np.atleast_1d(thickness)
    assert len(heights) == len(solids)-1
    layers = []
    for row, h in zip(solids[:-1], heights):
        vs, vp, r = map(mp.mpf, row)
        layers.append((h, r, r*vs**2, r*vp**2))

    def evaluate(c):
        k = w/c
        # P and SV potentials, with independent positive decay rates.
        mu = density*s*s
        np_ = mp.sqrt(k*k-(w/p)**2)
        ns = mp.sqrt(k*k-(w/s)**2)
        y = mp.matrix([[np_, k], [2*mu*k*k-density*w*w, 2*mu*ns*k],
                       [k, ns], [2*mu*np_*k, 2*mu*k*k-density*w*w]])
        for h, r, mu, a in reversed(layers):
            f = a-2*mu
            gen = mp.matrix([[0, 1/a, f*k/a, 0], [-r*w*w, 0, 0, k],
                             [-k, 0, 0, 1/mu], [0, -f*k/a, (a-f*f/a)*k*k-r*w*w, 0]])
            y = mp.expm(float(h)*gen)*y
        coeff = mp.lu_solve(mp.matrix([list(y[1, :]), list(y[3, :])]), mp.matrix([-1, 0]))
        ratio = (y*coeff)[0]
        fluid = mp.matrix([[g/c**2, (1/mp.mpf("1.5")**2-1/c**2)/rho],
                           [rho*((g/c)**2-w*w), -g/c**2]])
        b = mp.expm(water_depth*fluid)
        return loading*b[1, 0]*ratio-b[1, 1], ratio

    c = mp.findroot(lambda v: evaluate(v)[0], (mp.mpf(seed), mp.mpf(seed)*mp.mpf("1.00000001")),
                    tol=mp.mpf(10)**(18-mp.dps))
    r0 = mp.re(evaluate(c)[1])
    return mp.matrix([mp.re(c), r0, -w*r0/mp.re(c)])


def check_materials(period, seed, g, result, solids=SOLIDS, thickness=(20.,), digits=75):
    keys = OBSERVABLES + (("log_t",) if g else ())

    def solve(model):
        values = reference(period, seed, model, g, thickness)
        if g:
            # Form the gap before rounding the independently solved speed.
            x = mp.log((mp.mpf(g)*period/(2*mp.pi*values[0]))**2-1)
            return mp.matrix([*values, x])
        return values

    with mp.workdps(digits):
        target = solve(solids)
        np.testing.assert_allclose([result[k] for k in OBSERVABLES],
                                   list(map(float, target[:3])), rtol=1.e-9)
        if g:
            assert result["diagnostics"]["log_t"] == pytest.approx(float(target[3]), abs=1.e-10)
        for j in range(3):
            # Re-solve the same mode at both step sizes. Normalize each
            # observable/parameter separately, including the tiny dc/dm.
            previous = None
            for factor in (5.e-5, 2.5e-5):
                reference_rows = []
                for i in range(len(solids)):
                    delta = solids[i, j]*factor
                    values = []
                    for sign in (1, -1):
                        perturbed = solids.copy()
                        perturbed[i, j] += sign*delta
                        values.append(solve(perturbed))
                    reference_rows.append(list(map(float, (values[0]-values[1])/(2*delta))))
                expected = np.asarray(reference_rows)
                actual = np.stack([result["layer_kernels"][key][:, j] for key in keys], axis=1)
                norm = np.max(np.abs(expected), axis=0)
                # At very large kh the entire phase derivative underflows.
                if np.any(norm == 0):
                    np.testing.assert_array_equal(actual[:, norm == 0], 0.)
                    norm[norm == 0] = 1.
                errors = np.max(np.abs(actual-expected), axis=0)/norm
                if previous is not None:
                    # Smaller steps may hit precision limits in very weak terms.
                    assert np.all(errors < 1.e-6), (period, j, errors, expected, actual)
                    assert np.all(np.max(np.abs(expected-previous), axis=0)/norm < 1.e-6)
                previous = expected


@pytest.mark.parametrize("period,seed", CASES)
def test_external_high_precision_and_material_derivatives(period, seed):
    w = 2*math.pi/period
    r = COMPUTE(*stack(), w, branch="external_gravity")
    assert r["diagnostics"]["mode"] == 0
    assert r["diagnostics"]["residual"] < 1.e-10
    assert 0 < r["diagnostics"]["root_evaluations"] <= 4096
    assert r["dp_ratio"] < 0 < r["normalized_compliance"]
    # Independent water-side check of dRf/dc from horizontal displacement.
    # Simpson's rule on 4096 intervals resolves the shortest decay length
    # here (nu*h about 30) to better than 1e-9 in the squared moment.
    c = r["phase_velocity"]
    trace = dp.compute_eigenfunctions_rayleigh(*stack(), w, c, 4096)
    fluid = trace["is_fluid"]
    z, index = np.unique(trace["depth"][fluid], return_index=True)
    u2 = trace["ur"][fluid].real[index]**2
    moment = z[-1]/(3*(len(z)-1)) * (
        u2[0]+u2[-1]+4*u2[1:-1:2].sum()+2*u2[2:-1:2].sum())
    pressure = -trace["szz"][fluid].real[-1]
    lf = 2*w*w*1.03*moment/(c*pressure**2)
    kernels = r["layer_kernels"]
    np.testing.assert_allclose(kernels["dp_ratio"], lf*kernels["phase_velocity"], rtol=1.e-9)
    check_materials(period, seed, G, r)


def test_deep_water_below_phase_sensitivity_range():
    # At kh = 483, t is of order 1e-419. Preserve enough digits to
    # difference the phase gap even after a small material perturbation.
    period = 5.
    w = 2*math.pi/period
    solids = SOLIDS[-1:]
    result = COMPUTE(*stack(G, solids, ()), w, branch="external_gravity")
    assert result["phase_velocity"] == G/w
    assert result["diagnostics"]["log_t"] < math.log(np.nextafter(0., 1.))
    check_materials(period, G/w, G, result, solids, (), digits=500)


@pytest.mark.parametrize("period,g,seed", [
    (10., 0., 2.8989249264221164), (200., G, .16243546397799669),
])
def test_sediment_crust_and_halfspace_derivatives(period, g, seed):
    solids = np.vstack(([.65, 2., 1.9], SOLIDS))
    thickness = (.8, 12.)
    options = dict(branch="external_gravity") if g else dict(branch="rayleigh", phase_velocity=seed)
    result = COMPUTE(*stack(g, solids, thickness), 2*math.pi/period,
                     depths=[0., .8, 12.8, 20.], **options)
    assert result["layer_index"] == [1, 1, 2, 2, -1, -1]
    check_materials(period, seed, g, result, solids, thickness)


@pytest.mark.parametrize("period,mode", [(100, 0), (10, 0), (10, 1), (5, 2)])
def test_acoustic_kernels_against_ad_and_variational(period, mode):
    w = 2*math.pi/period
    m = stack(0)
    c = api.compute_dispersion(public(m), period=period, mode=mode).phase_velocity
    result = COMPUTE(*m, w, branch="rayleigh", phase_velocity=c)
    assert result["diagnostics"]["mode"] == mode
    assert result["point_kernels"]["phase_velocity"].shape == (0, 3)
    actual = result["layer_kernels"]["phase_velocity"]
    for kernels in (dp.compute_kernels_ad_layer_cake(*m, w, c),
                    dp.compute_kernels_variational_layer_cake(
                        *m, w, c, use_analytical=True, want_kernel_u=False, want_kernel_hv=False)):
        values = {(a.layer_index, a.parameter_name): a.d_c for a in kernels}
        expected = np.array([[values[i, key] for key in ("Vs", "Vp", "Rho")] for i in (1, -1)])
        assert np.max(np.abs(actual-expected))/np.max(np.abs(expected)) < 1.e-9
    if (period, mode) == (10, 0):
        check_materials(period, c, 0, result)


@pytest.mark.parametrize("gravity", [0., G])
def test_continuous_kernels_and_layer_integrals(gravity):
    w = 2*math.pi/(100 if gravity else 10)
    m = stack(gravity)
    options = dict(branch="external_gravity") if gravity else dict(
        branch="rayleigh", phase_velocity=dp.search_roots(*m, w, 2.5, 3., 200, "Rayleigh")[0])
    # Independent Gauss-Legendre quadrature, including an exponentially
    # small halfspace tail beyond 36 times the slowest decay length.
    c = COMPUTE(*m, w, **options)["phase_velocity"]
    tail = 36/math.sqrt((w/c)**2-(w/4.5)**2)
    x, weights = np.polynomial.legendre.leggauss(64)
    depths = np.r_[0., 10*(x+1), 20., 20+tail*(x+1)/2]
    r = COMPUTE(*m, w, depths=depths, **options)
    assert r["depth"][65:67] == [20., 20.]
    assert r["layer_index"][65:67] == [1, -1]
    split = stack(gravity, SOLIDS[[0, 0, 0, 1]], (3., 1.e-4, 16.9999))
    thin = COMPUTE(*split, w, **options)
    for key in OBSERVABLES + (("log_t",) if gravity else ()):
        v = r["point_kernels"][key]
        integrated = np.stack([10*weights@v[1:65], tail/2*weights@v[67:]])
        expected = r["layer_kernels"][key]
        np.testing.assert_allclose(integrated, expected, rtol=1.e-8, atol=1.e-15)
        sub = thin["layer_kernels"][key]
        np.testing.assert_allclose(sub[:3].sum(axis=0), expected[0], rtol=1.e-8)
        mid = COMPUTE(*m, w, depths=[3.00005], **options)["point_kernels"][key][0]
        np.testing.assert_allclose(sub[1]/1.e-4, mid, rtol=1.e-6)


def test_signed_zero_and_fluid_cutoff():
    # At this dry solid vertical-displacement zero, choose a water
    # thickness giving X=pi/2. The derivative of signed D/P stays finite.
    c = 4.14161290719643
    layers, h, hs = stack(0)
    h[0] = 2.5/math.sqrt(1/1.5**2-1/c**2)
    result = COMPUTE(layers, h, hs, 2*math.pi/10, branch="rayleigh", phase_velocity=c)
    assert abs(result["dp_ratio"]) < 1.e-12
    assert result["layer_kernels"]["dp_ratio"][0, 0] > 0
    # A soft solid also admits a subsonic mode (imaginary X).
    slow = stack(0, [[.5, 1.7, 1.9], [4.5, 8., 3.3]])
    c = api.compute_dispersion(public(slow), period=100).phase_velocity
    assert c < 1.5
    r = COMPUTE(*slow, 2*math.pi/100, branch="rayleigh", phase_velocity=c)
    q = 2*math.pi*3/100*math.sqrt(1/c**2-1/1.5**2)
    expected = -q/math.tanh(q)/(1.03*3*(2*math.pi/100)**2)
    assert r["dp_ratio"] == pytest.approx(expected, rel=1.e-9)


def test_halfspace_and_branch_identification():
    w = 2*math.pi/100
    half = stack(G, [[4.5, 8., 3.3]], ())
    r = COMPUTE(*half, w, branch="external_gravity", depths=[0., 1.])
    assert r["layer_kernels"]["dp_ratio"].shape == (1, 3)
    assert r["layer_index"] == [-1, -1]
    # The branch starting at the rigid ocean root changes order when
    # the dry sediment pole passes through that root.
    soft = [[.05, 1.6, 1.7], [4.5, 8., 3.3]]
    for h, mode in [(1.7, 0), (1.8, 1)]:
        m = stack(G, soft, (h,))
        r = COMPUTE(*m, w, branch="external_gravity")
        assert r["diagnostics"]["mode"] == mode
        c = api.compute_dispersion(public(m), period=100, mode=mode).phase_velocity
        assert r["phase_velocity"] == pytest.approx(c, abs=1.e-10)
    with pytest.raises((ValueError, RuntimeError), match="pressure node|Coincident|separate"):
        COMPUTE(*stack(G, soft, (1.74033674318829,)), w, branch="external_gravity")


def test_rejected_inputs():
    w = 2*math.pi/100
    for depths in ([-1.], [1., 0.], [0., 0.], [float("nan")]):
        with pytest.raises(ValueError, match="Depths"):
            COMPUTE(*stack(), w, branch="external_gravity", depths=depths)
    for mode, gravity, c in [("external_gravity", 0, None), ("rayleigh", G, 3.),
                             ("external_gravity", G, .13), ("rayleigh", 0., None),
                             ("rayleigh", 0., 2.), ("rayleigh", 0., 5.), ("unknown", G, None)]:
        with pytest.raises(ValueError):
            COMPUTE(*stack(gravity), w, branch=mode, phase_velocity=c)
    layers, h, hs = stack()
    with pytest.raises(ValueError):
        COMPUTE([layers[0], *layers], [1., *h], hs, w, branch="external_gravity")
    layers[1].c11 *= 1.1
    with pytest.raises(ValueError):
        COMPUTE(layers, h, hs, w, branch="external_gravity")


@pytest.mark.parametrize("layer,field,value", [
    (0, "c11", math.nan), (0, "c66", 1.), (1, "rho", math.inf),
    (-1, "c33", math.inf), (-1, "gravity_internal_scale", math.nan),
])
def test_invalid_materials_fail_before_root_search(layer, field, value):
    layers, h, hs = stack()
    setattr((layers + [hs])[layer], field, value)
    with pytest.raises(ValueError, match="finite|acoustic"):
        COMPUTE(layers, h, hs, 2*math.pi/100, branch="external_gravity")


def test_reject_dry_pole_inside_acoustic_certificate():
    layers, _, hs = stack(0, [SOLIDS[-1]], ())
    w = 2*math.pi/100
    dry = dp.search_roots([], [], hs, w, 3.9, 4.4, 200, "Rayleigh")[0]
    args = (layers, [.01], hs, w)
    wet = dp.search_roots(*args, 3.9, 4.4, 200, "Rayleigh")[0]
    assert abs(dry-wet) < 1.e-5*wet
    for c in (dry, round(dry, 8)):
        with pytest.raises(ValueError):
            COMPUTE(*args, branch="rayleigh", phase_velocity=c)
    result = COMPUTE(*args, branch="rayleigh", phase_velocity=wet)
    x = .01*w*math.sqrt(1/1.5**2-1/wet**2)
    assert result["dp_ratio"] == pytest.approx(-x/math.tan(x)/(1.03*.01*w*w), rel=1.e-8)
    # A rounded velocity at a coincident dry pole and pressure node.
    with pytest.raises(ValueError):
        COMPUTE(layers, [4.021776261377305], hs, 2*math.pi/5,
                branch="rayleigh", phase_velocity=round(dry, 8))


def test_decimal_interface_depths():
    args = (*stack(G, SOLIDS[[0, 0, 1]], (.1, .2)), 2*math.pi/100)
    a = COMPUTE(*args, branch="external_gravity", depths=[.1, .3])
    b = COMPUTE(*args, branch="external_gravity", depths=[.1, .1+.2])
    assert a["layer_index"] == b["layer_index"] == [1, 2, 2, -1]
    assert a["depth"] == [.1, .1, .3, .3]
    for key in OBSERVABLES:
        np.testing.assert_array_equal(a["point_kernels"][key], b["point_kernels"][key])
    sides = COMPUTE(*args, branch="external_gravity", depths=[.3-1.e-12, .3+1.e-12])
    assert sides["layer_index"] == [2, -1]


@pytest.mark.parametrize("vs,h,period,seed,mode", [
    (.05, 5.2, 35., .05433583364261859, 2),
    (.035, .4, 20., .02923203829537630, 0),
])
def test_external_gravity_stays_between_dry_poles(vs, h, period, seed, mode):
    # The first case can skip two poles while retaining the traction sign.
    # In the second, log(t) moves more than 47 units from load .75 to .76.
    solids = [[vs, 1.6, 1.7], [4.5, 8., 3.3]]
    m = stack(G, solids, (h,))
    w = 2*math.pi/period
    with mp.workdps(75):
        rigid = reference(period, G/w, solids, G, h, loading=0.)[0]
        target = reference(period, seed, solids, G, h)
    dry = (m[0][1:], [h], m[2], w)
    assert dp.compute_mode_count(*dry, float(rigid)) == mode
    r = COMPUTE(*m, w, branch="external_gravity")
    assert r["diagnostics"]["mode"] == mode
    assert dp.compute_mode_count(*dry, r["phase_velocity"]) == mode
    assert r["diagnostics"]["root_evaluations"] <= 4096
    np.testing.assert_allclose([r[key] for key in OBSERVABLES],
                               list(map(float, target)), rtol=1.e-9)


@pytest.mark.parametrize("thickness", [3., 3.116])
def test_external_gravity_with_repeated_signed_index(thickness):
    # A negative group velocity at the middle root reverses the count.
    # Follow the rigid ocean independently to identify the physical branch.
    solids = [[.05, 1.6, 1.9], [4.5, 8., 3.3]]
    m = stack(G, solids, (thickness,))
    m[1][0] = 1.
    w = 2*math.pi/500
    with mp.workdps(75):
        c = math.sqrt(G*m[1][0])
        for loading in (0., .25, .5, .65, .75, .85, .95, .975, .99, .995, .999, 1.):
            target = reference(500., c, solids, G, thickness, loading, water_depth=1.)
            c = target[0]
    roots = dp.search_roots(*m, w, .01, .08, 300, "Rayleigh")
    assert len(roots) == 3
    assert [[dp.compute_mode_count(*m, w, root*j) for j in (.99999, 1.00001)]
            for root in roots] == [[0, 1], [1, 0], [0, 1]]
    result = COMPUTE(*m, w, branch="external_gravity")
    assert result["phase_velocity"] == pytest.approx(roots[-1], rel=1.e-9)
    np.testing.assert_allclose([result[key] for key in OBSERVABLES],
                               list(map(float, target)), rtol=1.e-9)


@pytest.mark.parametrize("thickness,water_depth,period", [
    (3.12, 1., 500.), (3., 3., 300.), (5., 3., 500.), (5., 6., 500.),
])
def test_external_gravity_does_not_jump_past_fold(thickness, water_depth, period):
    # The upper pair coalesces at loading fractions of about 0.998,
    # 0.806, 0.492 and 0.637, respectively, from the matrix exponential.
    # The remaining root has the same signed index as the lost one.
    m = stack(G, [[.05, 1.6, 1.9], SOLIDS[1]], (thickness,))
    m[1][0] = water_depth
    w = 2*math.pi/period
    root, = dp.search_roots(*m, w, .01, .08, 300, "Rayleigh")
    assert [dp.compute_mode_count(*m, w, root*j)
            for j in (.99999, 1., 1.00001)] == [0, 0, 1]
    with pytest.raises(RuntimeError, match="fold|continuation"):
        COMPUTE(*m, w, branch="external_gravity")


def test_shallow_gravity_mode_certificate():
    m = stack(G, SOLIDS[-1:], ())
    m[1][0] = .01
    w = 2*math.pi/100
    r = COMPUTE(*m, w, branch="external_gravity")
    with mp.workdps(75):
        target = reference(100., math.sqrt(G*.01), SOLIDS[-1:], G, (), water_depth=.01)
    np.testing.assert_allclose([r[key] for key in OBSERVABLES],
                               list(map(float, target)), rtol=1.e-9)
    assert [dp.compute_mode_count(*m, w, r["phase_velocity"]*j)
            for j in (.99999, 1., 1.00001)] == [0, 0, 1]


@pytest.mark.parametrize("gravity,period", [(G, 100.), (0., 10.)])
def test_compliance_module_and_legacy_spelling(gravity, period):
    from disper26.lowlevel import compliance
    from disper26py.compliance import compute_kernels_variational_layer_cake
    compute = compliance.compute_kernels_variational_layer_cake
    assert compute is compute_kernels_variational_layer_cake is COMPUTE
    original = dp.compute_compliance_kernels_variational_layer_cake
    args = (*stack(gravity), 2*math.pi/period)
    options = dict(branch="external_gravity") if gravity else dict(
        branch="rayleigh", phase_velocity=dp.search_roots(*args, 2.5, 3., 500, "Rayleigh")[0])
    for depths in ({}, {"depths": np.array([0., 20., 30.])}):
        new = compute(*args, **options, **depths)
        old = original(*args, **options, **depths)
        assert new.keys() == old.keys()
        for key in new:
            if key in ("point_kernels", "layer_kernels"):
                assert new[key].keys() == old[key].keys()
                for observable in new[key]:
                    np.testing.assert_array_equal(new[key][observable], old[key][observable])
            else:
                assert new[key] == old[key]
    for call in (compute, original):
        with pytest.raises(TypeError):
            call(*args, options["branch"])
        with pytest.raises(ValueError, match="Depths"):
            call(*args, depths=[1., 1.], **options)
