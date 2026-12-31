"""Ordinary Rayleigh matching at the bed of a uniform, gravity-free ocean."""

import math
from types import SimpleNamespace

from mpmath import mp
import numpy as np
import pytest

import disper26 as d26
import disper26.lowlevel as low
import disper26py as raw
from vti_cowling_reference import Solid, match, propagate, water


G = 9.80665e-3
SPEEDS = ("phase_velocity", "group_velocity")


def model(depth, vs, h=.8, *, slices=1, vti=False):
    iso = d26.create_isotropic_parameters
    ocean = d26.create_fluid_parameters(1.5, 1.03)
    sediment = (d26.create_velocity_vti_parameters(1.9, 2.1, 2., 1.05*vs, vs, .96)
                if vti else iso(vs, 2., 1.9))
    return d26.create_layer_cake_model(
        [ocean]*slices + [sediment, iso(3.2, 5.8, 2.7)],
        [depth/slices]*slices + [h, 12.], iso(4.5, 8., 3.3))


def stack(depth, vs, h=.8, *, slices=1):
    iso = low.create_isotropic_parameters
    layers = [low.create_fluid_parameters(1.5, 1.03)]*slices
    layers += [iso(vs, 2., 1.9), iso(3.2, 5.8, 2.7)]
    return layers, [depth/slices]*slices + [h, 12.], iso(4.5, 8., 3.3)


# Independent 95-digit matrix exponentials and QR (vti_cowling_reference).
# The derivatives of the boundary determinant give U and dc/dg at g=0.
# Include an oscillatory overtone and the qH~140 end of the slow-bed grid.
@pytest.mark.parametrize("depth,vs,h,period,mode,c,u,kg", [
    (3., .65, .8, 2., 0, .5943685201546779, .48771490092593556, .007038827001420555),
    (4., .65, .8, 2., 0, .5943685201546431, .48771490092680275, .007038827001365377),
    (4., .65, .8, 2., 1, 1.5856721360597945, 1.4298741847071408, .0036407278021260464),
    (6., .65, .8, 1., 0, .5695784067966121, .5671444862798123, .002446699407113586),
    (6., .15, 3., 2., 0, .1340858176060781, .1340858176060781, .01910966261089569),
    (6., .15, 3., 10., 0, .13408671985615767, .13407535133159576, .09557956060548288),
])
@pytest.mark.parametrize("slices", [1, 4])
def test_bed_modes(depth, vs, h, period, mode, c, u, kg, slices):
    m = model(depth, vs, h, slices=slices)
    s = d26.compute_dispersion(m, period=period, mode=mode, outputs=SPEEDS)
    assert s.diagnostics.mode_verified and d26.compute_mode_count(s) == mode
    assert abs(s.phase_velocity-c) <= s.options.root_tolerance
    assert s.group_velocity == pytest.approx(u, rel=1e-9)
    e = d26.compute_energy_integrals(s)
    omega = 2*math.pi/period
    assert e.group_velocity == pytest.approx(u, rel=1e-9)
    assert e.I2 == pytest.approx(omega**2*e.I1, rel=1e-9)
    kg_result = d26.compute_gravity_phase_correction(s, region="all", gravity=G)
    assert kg_result.delta_c == pytest.approx(G*kg, rel=1e-9, abs=1e-12)
    args = (*stack(depth, vs, h, slices=slices), omega)
    assert low.compute_group_velocity_ad(*args, s.phase_velocity, "Rayleigh") == pytest.approx(u, rel=1e-9)
    roots = low.search_roots(*args, c*.999, c*1.001, 20, "Rayleigh")
    assert len(roots) == 1 and abs(roots[0]-c) <= s.options.root_tolerance


# Independent 95-digit full-state determinant and implicit derivative.
# With one water layer the first three brackets span qH = 1/2.
# At 8 s the endpoint rankings reverse. The next curve continues below
# the period threshold. At 2 s both modes use direct residual interpolation.
@pytest.mark.parametrize("depth,vs,h,periods,mode,c,u", [
    (3., 1., 3., [9.72, 9.71], 0, 1.3997873708029198, .4808532424882902),
    (1., .65, .8, [4.025, 4.015], 0, 1.3511543414992528, .39075787253773544),
    (.1, .3, 1., [4.32, 4.31], 0, .28645561364458444, .23930781370142396),
    (3., .65, .8, [8.01, 8.], 0, 2.267447846606157, .9908915642078992),
    (3., .65, .8, [8.01, 8., 7.99], 0, 2.263795541649852, .9888258358113586),
    (3., .65, .8, [50.01, 50.], 0, 4.012577660298476, 3.898429663628819),
    (4., .65, .8, [2.01, 2.], 0, .5943685201546431, .48771490092680275),
    (4., .65, .8, [2.01, 2.], 1, 1.5856721360597945, 1.4298741847071408),
])
def test_local_bed_interpolation(depth, vs, h, periods, mode, c, u):
    for slices in (1, 4):
        profile = model(depth, vs, h, slices=slices)
        args = (*stack(depth, vs, h, slices=slices), 2*math.pi/periods[-1])
        for outputs in (SPEEDS[:1], SPEEDS):
            curve = d26.compute_dispersion_curve(
                profile, periods=periods, mode=mode, outputs=outputs)
            for solution in curve.solutions:
                diag = solution.diagnostics
                assert diag.status == "ok" and diag.mode_verified and diag.fallback_count == 0
            s = curve.solutions[-1]
            assert abs(s.phase_velocity-c) <= s.options.root_tolerance
            assert abs(raw.compute_dispersion_value(*args, s.phase_velocity, "Rayleigh")) < .1
            counts = [low.compute_mode_count(*args, c*(1+dc)) for dc in (-1e-5, 1e-5)]
            assert counts == [mode, mode+1]
            if outputs == SPEEDS:
                assert s.group_velocity == pytest.approx(u, rel=1e-9)


def test_fundamental_count_grid():
    # Check the jump independently of both the saved label and its recount.
    for depth in (.1, 1., 3., 6.):
        for h in (.1, .8, 1., 3.):
            for vs in (.15, .3, .65, 1., 1.5):
                m, args = model(depth, vs, h), stack(depth, vs, h)
                for t in (2., 3., 4., 5., 6., 8., 10.):
                    case = depth, h, vs, t
                    s = d26.compute_dispersion(m, period=t)
                    assert s.diagnostics.mode_verified and d26.compute_mode_count(s) == 0, case
                    w, c = 2*math.pi/t, s.phase_velocity
                    speeds = [c*(1-1e-5), c*(1+1e-5)]
                    assert [low.compute_mode_count(*args, w, v) for v in speeds] == [0, 1], case
                    a, b = [raw.compute_dispersion_value(*args, w, v, "Rayleigh") for v in speeds]
                    assert a*b < 0, case


def test_evanescent_overtone_at_the_bed():
    # Independent 95-digit solid subspace with zero bed shear traction.
    s = d26.compute_dispersion(model(6., .15), period=2., mode=1,
                               outputs=SPEEDS + ("hv_ratio",))
    c = s.phase_velocity
    assert abs(c-.1543586862755522) <= s.options.root_tolerance
    assert s.group_velocity == pytest.approx(.14388098447538866, rel=1e-9)
    assert s.hv_ratio == pytest.approx(-.18336157760565142, rel=1e-9)
    assert s.diagnostics.mode_verified and d26.compute_mode_count(s) == 1
    args = (*stack(6., .15), math.pi)
    # The rounded root uses the lower count. Moves larger than the
    # endpoint window must still resolve the change in mode number.
    tol = s.options.root_tolerance
    counts = [low.compute_mode_count(*args, c + i*tol) for i in (-10, -.1, .1, 10)]
    assert counts == [1, 1, 1, 2]


def test_rounded_continuation_root_can_be_verified_for_gravity():
    m = model(6., .15)
    reference = d26.compute_dispersion(m, period=2.)
    opts = d26.Options(method="continuation", verify_mode=False,
                       root_tolerance=1e-8, c_guess=reference.phase_velocity*.997)
    s = d26.compute_dispersion(m, period=2., options=opts)
    assert abs(s.phase_velocity-reference.phase_velocity) <= reference.options.root_tolerance
    assert not s.diagnostics.mode_verified and d26.compute_mode_count(s) == 0
    result = d26.compute_gravity_phase_correction(s)
    assert result.diagnostics.mode_verified and result.phase_velocity == s.phase_velocity


@pytest.mark.parametrize("depth,vs,c,u,fluid,solid", [
    (3., .65, .578353810344491, .49958319798750983, -.04209358236587013, .04828243833180978),
    (6., .65, .5783538103444786, .4995831979878377, -.04209358236585106, .04828243833177138),
    (6., .3, .256619941547673, .2565948641589706, -.027542307166447795, .04492722205950525),
])
def test_vti_bed(depth, vs, c, u, fluid, solid):
    s = d26.compute_dispersion(model(depth, vs, vti=True), period=2., outputs=SPEEDS)
    assert s.diagnostics.mode_verified and d26.compute_mode_count(s) == 0
    assert abs(s.phase_velocity-c) <= s.options.root_tolerance
    assert s.group_velocity == pytest.approx(u, rel=1e-9)
    q = d26.compute_gravity_phase_correction(s, gravity=G, region="all")
    # Check each signed contribution even where they largely cancel.
    np.testing.assert_allclose(G*np.array([q.fluid_coefficient, q.solid_coefficient]),
                               G*np.array([fluid, solid]), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("vs,dc,du,d2c", [
    (.65, .1984147366399504, .22842149951684484, -.23301872342434352),
    (.650924, .19803396033515058, .2276200621904209, -.23175340543245893),
    (.65093, .19803149276568485, .22761486143776583, -.23174521324051842),
])
def test_tied_water_sensitivities_over_vti(vs, dc, du, d2c):
    # In this model the two vertical wavenumbers in the VTI sediment
    # nearly coincide. Check derivatives of the independent stiffness
    # L at fixed A, C, F, N and density against the 95-digit determinant.
    results = []
    for n in (1, 2):
        m = model(6., vs, slices=n, vti=True)
        s = d26.compute_dispersion(m, period=2.)
        for method in ("standard", "ad"):
            kw = dict(basis="stiffness", options=d26.Options(method=method))
            g = d26.compute_kernels(s, outputs=SPEEDS, **kw).gradients
            h = d26.compute_hessian(s, **kw).hessian
            i = 6*n + 3
            np.testing.assert_allclose([g[key][i] for key in SPEEDS] + [h[i, i]],
                                       [dc, du, d2c], rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(h, h.T, rtol=1e-6, atol=1e-8)
            # The two water blocks carry the same infinitesimal change.
            j = np.eye(24) if n == 1 else np.vstack((np.eye(24)[:6], np.eye(24)))
            results.append([j.T@g[key] for key in SPEEDS] + [j.T@h@j])
    for candidate in results[1:]:
        for x, y in zip(results[0], candidate):
            np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-8)


def test_equal_adjacent_solids_keep_independent_sensitivities():
    # Each sediment layer needs multiple equal integration steps. Their
    # modal basis values agree but the two AD seeds are independent.
    m = model(4., .65, h=1.5)
    ocean, silt, crust = m.materials
    split = d26.create_layer_cake_model([ocean, silt, silt, crust],
                                        [4., .75, .75, 12.], m.halfspace)
    s = d26.compute_dispersion(split, period=2.)
    gradients, hessians = [], []
    for method in ("standard", "ad"):
        kw = dict(basis="stiffness", options=d26.Options(method=method))
        g = d26.compute_kernels(s, outputs=SPEEDS, **kw).gradients
        gradients.append([g[key] for key in SPEEDS])
        hessians.append(d26.compute_hessian(s, **kw).hessian)
        assert g["phase_velocity"][9] > g["phase_velocity"][15] > 0  # L in each half
    np.testing.assert_allclose(*gradients, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(*hessians, rtol=1e-6, atol=1e-8)


def test_evanescent_fields_at_original_depths():
    s = d26.compute_dispersion(model(6., .15), period=2.)
    fields = d26.compute_eigenfunctions(s, num_sub_layers=10)
    # Fluid intervals retain both endpoints. The first solid sample is
    # the other trace at the bed, followed by ten per solid layer.
    assert len(fields.depth) == 41
    z = np.asarray(fields.depth)
    f = fields.components
    w = math.pi
    q = w*math.sqrt(s.phase_velocity**-2-1.5**-2)
    np.testing.assert_allclose(f["uz"][:20], np.cosh(q*z[:20]), rtol=1e-12)
    np.testing.assert_allclose(f["szz"][:20], 1.03*w*w*np.sinh(q*z[:20])/q, rtol=1e-12)
    assert fields.is_fluid[19] and not fields.is_fluid[20]
    assert z[19] == z[20] == pytest.approx(6.)
    for name in ("uz", "szz"):
        assert f[name][19] == f[name][20]
    assert f["szr"][20] == 0
    # The fast crust must not amplify the decaying tail. Compare all common
    # depths against a densely sampled reconstruction in bed amplitude units.
    fine = d26.compute_eigenfunctions(s, num_sub_layers=60)
    for name, values in f.items():
        expected = fine.components[name][120::6]
        np.testing.assert_allclose(values[20:], expected, rtol=1e-9, atol=1e-9*abs(f["uz"][19]))


@pytest.mark.parametrize("x", [-math.pi**2/4, -.25, -1e-12, 0., 1e-12, .25, .25+1e-12, 1e6])
def test_signed_bed_equation(x):
    # q^2 H^2 = x. Include a pressure antinode, both sides of the sonic
    # limit, the scaled-exponential crossover and an overflowing raw cosh.
    h, w, rho = 2., math.pi, 1.03
    c = 1/math.sqrt(1/1.5**2 + x/(w*h)**2)
    hs = low.create_isotropic_parameters(3.2, 5.8, 2.7)
    ocean = low.create_fluid_parameters(1.5, rho)
    y = raw.get_rayleigh_minors([], [], hs, w, c, "Rayleigh")
    a, b, horizontal = y[4], rho*w*w*h*y[2], -rho*w*w*h*y[0]
    if x < 0:
        arg = math.sqrt(-x)
        co, si = math.cos(arg), math.sin(arg)/arg
    elif x > 0:
        co, si = 1., math.tanh(math.sqrt(x))/math.sqrt(x)
    else:
        co, si = 1., 1.
    ref = (co*a-si*b)/(math.hypot(a, b, .6*horizontal)*math.hypot(co, si))
    actual = raw.compute_dispersion_value([ocean], [h], hs, w, c, "Rayleigh")
    assert actual*1e-6 == pytest.approx(ref, abs=1e-12)
    if abs(x) < 10:
        # The diagnostic still returns the physical surface vector.
        y_surface = raw.get_rayleigh_minors([ocean], [h], hs, w, c, "Rayleigh")
        assert abs(y_surface[2]) == pytest.approx(1.)
        ratio = abs(co*y[2] - x*si*y[4]/(rho*w*w*h))
        assert y_surface[4] == pytest.approx((co*a-si*b)/ratio, rel=1e-12)


def test_water_parameter_derivatives_are_independent():
    # Perturbing one of two initially identical water layers makes the
    # stack nonuniform. Use independent transfer matrices for the reference.
    m = model(4., .65, slices=2)
    s = d26.compute_dispersion(m, period=2.)
    with mp.workdps(95):
        w, c, step = mp.mpf(math.pi), mp.mpf(s.phase_velocity), mp.mpf("1e-20")

        def rock(p):
            return Solid(*map(mp.mpf, (p.A, p.C, p.F, p.L, p.N, p.rho)))

        solid = SimpleNamespace(halfspace=rock(m.halfspace), layers=[
            (rock(p), mp.mpf(h)) for p, h in zip(m.materials, m.thicknesses) if p.L])

        def residual(speed, speeds):
            k = w/speed
            q, _ = propagate(solid, w, k, 0)
            b = mp.eye(2)
            for v in speeds:
                ocean = SimpleNamespace(water_depth=2, water_density=mp.mpf(1.03), water_speed=v)
                b = b*water(ocean, w, k, 0)
            return mp.det(match(q, b))

        v = [mp.mpf(1.5)]*2
        dc = residual(c+step, v)-residual(c-step, v)
        expected = []
        for i in range(2):
            plus, minus = v.copy(), v.copy()
            plus[i] += step
            minus[i] -= step
            expected.append(float((residual(c, minus)-residual(c, plus))/dc))
    for method in ("standard", "ad"):
        g = d26.compute_kernels(s, basis="velocity_iso", options=d26.Options(method=method))
        np.testing.assert_allclose(g.gradients["phase_velocity"][[1, 4]], expected,
                                   atol=1e-12, rtol=1e-9)


@pytest.mark.parametrize("basis", ["Isotropic", "VTI"])
@pytest.mark.parametrize("depth,vs", [(.1, .65), (6., .15)])
def test_independent_water_finite_differences(basis, depth, vs):
    # One perturbed layer must keep the matching condition of the
    # uniform base model. Include the fixed zero shear derivatives.
    s = d26.compute_dispersion(model(depth, vs, slices=2), period=2.)
    args = (*stack(depth, vs, slices=2), math.pi, s.phase_velocity, "Rayleigh", basis, True)

    # The two routines place the thickness columns in different orders.
    def key(p):
        return p.layer_index, p.parameter_name

    fd = sorted(raw.compute_sensitivity_kernels_fd(*args), key=key)
    ad = sorted(raw.compute_kernels_ad_layer_cake(*args), key=key)
    assert list(map(key, fd)) == list(map(key, ad))
    assert {(0, "Thickness"), (1, "Thickness")} <= set(map(key, ad))
    # Isolate the two water layers. In very soft solids, independently
    # varying A, C or F by 1e-4 can give appreciable truncation error.
    def fluid(kernels, name):
        return [getattr(p, name) for p in kernels if p.layer_index in (0, 1)]

    for name in ("d_c", "d_U", "d_HV"):
        # Central differences take 1e-4 relative steps. Allow a step
        # squared absolute floor and the public derivative tolerance.
        np.testing.assert_allclose(fluid(fd, name), fluid(ad, name),
                                   rtol=1e-6, atol=1e-8, equal_nan=False)


def test_isotropic_finite_differences_keep_signed_c13():
    # Vp=2, Vs=1.5 is a stable isotropic material with negative F.
    s = d26.compute_dispersion(model(1., 1.5), period=3.)
    args = (*stack(1., 1.5), 2*math.pi/3, s.phase_velocity, "Rayleigh", "Isotropic")
    fd = raw.compute_sensitivity_kernels_fd(*args)
    ad = raw.compute_kernels_ad_layer_cake(*args)
    np.testing.assert_allclose([p.d_c for p in fd], [p.d_c for p in ad], rtol=1e-6, atol=1e-8)
    sediment = args[0][1]
    sediment.c13 = -sediment.c13
    with pytest.raises(RuntimeError, match="fully isotropic"):
        raw.compute_sensitivity_kernels_fd(*args)


def test_soft_sediment_stiffness_differences():
    s = d26.compute_dispersion(model(6., .15), period=2.)
    c = s.phase_velocity
    args = (*stack(6., .15), math.pi, c, "Rayleigh", "VTI")

    def column(kernels, parameter):
        p = next(x for x in kernels if x.layer_index == 1 and x.parameter_name == parameter)
        return np.array([p.d_c, p.d_U, p.d_HV])

    def solve(field, change):
        layers, h, hs = stack(6., .15)
        setattr(layers[1], field, getattr(layers[1], field)+change)
        a = layers, h, hs, math.pi
        root, = low.search_roots(*a, c*.98, c*1.02, 40, "Rayleigh")
        return np.array([root, low.compute_group_velocity_ad(*a, root, "Rayleigh"),
                         raw.calculate_hv_ratio(*a, root, "Rayleigh")])

    ad = raw.compute_kernels_ad_layer_cake(*args)
    fd = raw.compute_sensitivity_kernels_fd(*args)
    for name, field in (("A", "c11"), ("C", "c33"), ("F", "c13")):
        # Cancel the leading central-difference error using a half step.
        delta = getattr(args[0][1], field)*5e-5
        half = (solve(field, delta)-solve(field, -delta))/(2*delta)
        extrapolated = (4*half-column(fd, name))/3
        np.testing.assert_allclose(extrapolated, column(ad, name), rtol=1e-6, atol=1e-8)


def test_trapezoidal_sensitivities_converge_on_slow_bed():
    s = d26.compute_dispersion(model(6., .15), period=2.)
    args = (*stack(6., .15), math.pi, s.phase_velocity)

    def gradients(n, analytical):
        kernels = raw.compute_sensitivity_kernels_weakform(
            *args, num_sub_layers=n, use_analytical=analytical)
        return np.array([(p.d_c, p.d_U) for p in kernels])

    exact = gradients(1, True)
    coarse, fine = [np.max(abs(gradients(n, False)-exact), axis=0)
                    for n in (1000, 2000)]
    # Doubling a resolved trapezoidal mesh should quarter its error.
    assert np.all(fine < coarse/3)


def test_excessive_solid_reconstruction_is_rejected():
    layers, heights, hs = stack(6., .15)
    heights[-1] = 1.e6  # More than a million half wavelengths at c=0.15.
    with pytest.raises(ValueError, match="Excessive Rayleigh energy subdivision"):
        raw.compute_rayleigh_eigenfunctions(layers, heights, hs, math.pi, .15, 10)


@pytest.mark.parametrize("slices", [1, 4])
def test_thick_solid_overflow_does_not_return_a_spurious_mode(slices):
    # With this 12 km crust, 2*k*h exceeds the binary64 exponential
    # range at 1 Hz. Changing the number of water layers cannot help.
    with pytest.raises(RuntimeError, match="finite secular root"):
        d26.compute_dispersion(model(6., .15, slices=slices), period=1.)


@pytest.mark.parametrize("vs,t,dc,du,d2c", [
    (.65, 2., 1.039856204148497, .3175013478212329, .9565244793975315),
    (.15, 2., .8921268026033347, .8921015529651559, -.03577918022976311),
    (.15, 10., 1.651056721075593, -.2970758999345192, 30.06166650325199),
    (.15, 1., .8921252106923503, .8921252106872682, -.03594592135101404),
])
def test_slow_bed_derivatives(vs, t, dc, du, d2c):
    m = model(6., vs)
    if t == 1.:
        # Keep the original 6 km ocean. Two identical crustal layers
        # bound solid growth while the water still reaches qH ~ 280.
        ocean, sediment, crust = m.materials
        m = d26.create_layer_cake_model([ocean, sediment, crust, crust],
                                        [6., .8, 6., 6.], m.halfspace)
    s = d26.compute_dispersion(m, period=t)
    kw = dict(basis="velocity_iso")
    ad = d26.Options(method="ad")
    a = d26.compute_kernels(s, **kw, outputs=SPEEDS)
    b = d26.compute_kernels(s, **kw, outputs=SPEEDS, options=ad)
    for name in SPEEDS:
        # The group derivative contains second derivatives of the residual.
        # Allow sqrt(eps) absolute roundoff for near-zero second derivatives
        # and the public derivative tolerance (1e-6) for the full Hessian.
        floor = 1.e-10 if name == "phase_velocity" else 1.e-8
        np.testing.assert_allclose(a.gradients[name], b.gradients[name], rtol=1e-7, atol=floor)
    h = d26.compute_hessian(s, **kw).hessian
    h_ad = d26.compute_hessian(s, **kw, options=ad).hessian
    np.testing.assert_allclose(h, h.T, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(h, h_ad, rtol=1e-6, atol=1e-8)
    # Independent 95-digit derivatives of the boundary determinant
    # along the root tangent in sediment Vs (Vp and density fixed).
    observed = [a.gradients[name][3] for name in SPEEDS] + [h[3, 3]]
    np.testing.assert_allclose(observed, [dc, du, d2c], rtol=1e-6, atol=1e-9)


# The solid moves almost horizontally at the bed. The rounded roots below
# avoid coupling this derivative test to the last ulp of the root search.
# References use the unnormalized full-state determinant at 95 digits,
# differentiated along the root with the other velocities and density fixed.
@pytest.mark.parametrize("period,c,dc,du", [
    (2.998068, 2.294707852971527, .45126822336288547, .28277178119564383),
    (2.998151, 2.294738736848584, .4512755686893495, .2829307851311229),
])
def test_ad_near_bed_displacement_node(period, c, dc, du):
    args = (*stack(.1, 1., 1.), 2*math.pi/period)
    for root in (c, np.nextafter(c, 0.), np.nextafter(c, math.inf)):
        kernels = raw.compute_kernels_ad_layer_cake(*args, root, "Rayleigh", "VTI")
        # Changing sediment Vp moves A, C and F by 2*rho*Vp.
        terms = [k for k in kernels if k.layer_index == 1 and k.parameter_name in ("A", "C", "F")]
        actual = 2*1.9*2*np.sum([[k.d_c, k.d_U] for k in terms], axis=0)
        np.testing.assert_allclose(actual, [dc, du], rtol=1e-7, atol=1e-10)


def node_profiles():
    m = model(.1, 1., 1.)
    ocean, silt, crust = m.materials
    grid = d26.create_grid_model([0., .1, .1, 1.1, 1.1, 13.1, 13.1],
                                 [ocean, ocean, silt, silt, crust, crust, m.halfspace],
                                 interpolation="stiffness")
    return m, grid


# Independent 95-digit full-state determinant and implicit derivative.
# The bed vertical displacement changes sign at about 2.998096857 s.
@pytest.mark.parametrize("period,c,u", [
    (2.998, 2.294682550057702, 1.544040505753118),
    (2.998102, 2.294720504272967, 1.5440696280156405),
    (2.998151, 2.294738736848585, 1.5440836190269536),
    (2.9982, 2.294756969208889, 1.5440976106261093),
])
def test_speeds_near_bed_displacement_node(period, c, u):
    args = (*stack(.1, 1., 1.), 2*math.pi/period)
    sides = [c-1e-10, c+1e-10]
    assert [low.compute_mode_count(*args, x) for x in sides] == [0, 1]
    left, right = [raw.compute_dispersion_value(*args, x, "Rayleigh") for x in sides]
    assert left*right < 0
    for m in node_profiles():
        for outputs in (SPEEDS[:1], SPEEDS):
            s = d26.compute_dispersion(m, period=period, outputs=outputs)
            assert s.diagnostics.status == "ok" and s.diagnostics.mode_verified
            assert abs(s.phase_velocity-c) <= s.options.root_tolerance
            # Rounding can place a verified root on either side of the jump.
            assert s.diagnostics.level_mode_verified
            for level, verified in enumerate(s.diagnostics.level_mode_verified):
                assert verified and d26.compute_mode_count(s, level=level) in (0, 1)
            if outputs == SPEEDS:
                assert s.group_velocity == pytest.approx(u, rel=1e-9)


@pytest.mark.parametrize("period,c,u", [
    (2.998096, 2.2947182716978914, 1.544067914870957),
    (2.998098, 2.294719015889942, 1.5440684859182063),
])
def test_checked_tracking_across_bed_node(period, c, u):
    # Seed the local search at 3 s. The same independent determinant gives
    # the speeds on either side of the node, even where H/V is ill-conditioned.
    for m in node_profiles():
        for outputs in (SPEEDS[:1], SPEEDS):
            curve = d26.compute_dispersion_curve(m, periods=[3., period], outputs=outputs)
            s = curve.solutions[-1]
            assert s.diagnostics.status == "ok" and s.diagnostics.mode_verified
            assert abs(s.phase_velocity-c) <= s.options.root_tolerance
            if outputs == SPEEDS:
                assert s.group_velocity == pytest.approx(u, rel=1e-9)


@pytest.mark.parametrize("verify", ["every", "endpoints"])
def test_strict_bed_check_near_node(verify):
    strict = d26.Options(strict=True, verify=verify, start="long")
    periods = [4., 2.9982, 2.998151, 2.998102, 2.998]
    for m in node_profiles():
        context = d26.create_dispersion_context()
        # Which residual rejects a rounded root can depend on the last
        # ulp. The fixed scan interval below separates the two checks.
        try:
            curve = d26.compute_dispersion_curve(m, periods=periods, options=strict,
                                                 context=context)
        except d26.Error as exc:
            assert exc.code == "not_converged"
        else:
            assert all(s.diagnostics.status == "ok" for s in curve.solutions)
            assert curve.solutions[-1].diagnostics.mode_verified
        s = d26.compute_dispersion(m, period=4., options=strict, context=context)
        assert s.diagnostics.status == "ok"
        reference = d26.compute_dispersion(m, period=4., options=strict)
        assert abs(s.phase_velocity-reference.phase_velocity) <= strict.root_tolerance


@pytest.mark.parametrize("period,c", [
    (2.997533, 2.294508767379677),
    (2.998151, 2.294738736848585),
    (3., 2.295426579963245),
])
def test_strict_counted_interval_is_not_a_tracking_violation(period, c):
    bounds = (c-1e-7, c+1e-7)
    args = (*stack(.1, 1., 1.), 2*math.pi/period)
    assert [low.compute_mode_count(*args, x) for x in bounds] == [0, 1]

    def solve(m, policy):
        opts = d26.Options(strict=True, verify="every", c_range=bounds,
                           on_violation=policy)
        try:
            s = d26.compute_dispersion(m, period=period, options=opts)
        except d26.Error as exc:
            assert exc.code == "not_converged"
            return None
        assert s.diagnostics.mode_verified
        assert abs(s.phase_velocity-c) <= opts.root_tolerance
        return s.diagnostics.fallback_reasons

    for m in node_profiles():
        # Rounding can change which intervals require a second search.
        # Once the count is correct the result must be policy independent.
        result = solve(m, "fallback")
        if period == 3.:
            assert result is not None
        assert solve(m, "error") == result
        assert solve(m, "missing") == result


@pytest.mark.parametrize("grid,bounds", [
    (False, (2.294, 2.296)), (True, (2.294, 2.296)), (True, None),
])
def test_strict_initial_refinement_retries_once(grid, bounds):
    m = node_profiles()[int(grid)]
    reason = "initial_range_secular" if bounds else "local_bracket_or_residual"
    # Select an actual strict-only retry without prescribing Brent's last bit.
    # No period history exists, even for the finer levels of a GRID solve.
    for tick in range(2997500, 2998701, 5):
        period = tick*1e-6
        opts = d26.Options(verify="every", c_range=bounds, on_violation="fallback")
        trial = d26.compute_dispersion(m, period=period, options=opts)
        if trial.diagnostics.fallback_count:
            continue
        opts.strict = True
        try:
            refined = d26.compute_dispersion(m, period=period, options=opts)
        except d26.Error as exc:
            assert exc.code == "not_converged"
            continue
        if refined.diagnostics.fallback_reasons != [reason]:
            continue
        assert refined.diagnostics.mode_count_evaluations > trial.diagnostics.mode_count_evaluations
        for policy in ("error", "missing"):
            opts.on_violation = policy
            s = d26.compute_dispersion(m, period=period, options=opts)
            assert s.diagnostics.fallback_reasons == [reason]
            assert s.diagnostics.fallback_count == 1 and s.diagnostics.mode_verified
            assert abs(s.phase_velocity-refined.phase_velocity) <= opts.root_tolerance
        return
    pytest.fail("No checked initial root required a single strict refinement")


def test_strict_bed_check_recovers_before_saving_each_root():
    # At 3 s the first scan interval is narrower than the root tolerance.
    # Its lower endpoint has a weighted mismatch of about 0.002 ppm and
    # a normal-only mismatch of about 0.87 ppm on this constant profile.
    c = 2.295426579963245
    bounds = (c-2e-13, c+7.98e-11)
    for m in node_profiles():
        opts = d26.Options(verify="none", c_range=bounds, on_violation="fallback")
        trial = d26.compute_dispersion(m, period=3., options=opts)
        assert not trial.diagnostics.mode_verified
        assert trial.diagnostics.mode_count_evaluations == 0
        assert abs(trial.phase_velocity-c) > 1e-13
        opts.strict = True
        s = d26.compute_dispersion(m, period=3., options=opts)
        diag = s.diagnostics
        assert diag.status == "ok" and diag.mode_verified
        assert diag.fallback_count == len(diag.level_mode_verified) > 0
        assert all(diag.level_mode_verified)
        assert abs(s.phase_velocity-c) < abs(trial.phase_velocity-c)
        for policy in ("error", "missing"):
            opts.on_violation = policy
            with pytest.raises(d26.Error) as exc:
                d26.compute_dispersion(m, period=3., options=opts)
            assert exc.value.code == "tracking_violation"


def test_small_bed_residual_does_not_certify_a_trial_speed():
    # A small normalized mismatch alone gives no bound on the speed error.
    c = .5695784067966121
    trial = c+1e-8
    args = (*stack(6., .65), 2*math.pi)
    assert abs(raw.compute_dispersion_value(*args, trial, "Rayleigh")) < .1
    assert low.compute_mode_count(*args, trial) == 1
    for strict in (False, True):
        options = d26.Options(c_guess=trial, strict=strict)
        s = d26.compute_dispersion(model(6., .65), period=1., options=options)
        assert s.diagnostics.mode_verified and d26.compute_mode_count(s) == 0
        assert abs(s.phase_velocity-c) <= options.root_tolerance
        # Even without an integer count, a scan must locate a crossing
        # rather than accepting the small residual at the initial guess.
        options = d26.Options(method="continuation", verify_mode=False,
                              c_guess=trial, strict=strict)
        s = d26.compute_dispersion(model(6., .65), period=1., options=options)
        assert not s.diagnostics.mode_verified
        assert s.diagnostics.mode_count_evaluations == 0
        assert abs(s.phase_velocity-c) <= options.root_tolerance


@pytest.mark.parametrize("period,c,hss,hsp,hpp", [
    (2.998068, 2.294707852971527, -22.95554294187226, 3.7081336073075057, -1.5196879527684342),
    (2.998151, 2.294738736848584, -22.952938489050588, 3.707268121329659, -1.5195725280149472),
])
def test_hessian_near_bed_displacement_node(period, c, hss, hsp, hpp):
    args = (*stack(.1, 1., 1.), 2*math.pi/period, c)
    direct = raw.compute_hessian_ad_layer_cake(*args, "Rayleigh")
    variational = raw.compute_hessian_variational_ad_rayleigh_layer_cake(*args, use_analytical=True)
    for result in (direct, variational):
        np.testing.assert_allclose(result["hessian"][3:5, 3:5], [[hss, hsp], [hsp, hpp]],
                                   rtol=1e-6, atol=1e-8)


def test_group_kernel_near_bed_displacement_node():
    m, grid = node_profiles()
    # Tying the two endpoints reproduces a layer Vp perturbation. Requesting
    # H/V also exercises the default layer kernel's switch to full AD.
    for profile, indices in ((m, [4]), (grid, [7, 10])):
        s = d26.compute_dispersion(profile, period=3., outputs=SPEEDS)
        g = d26.compute_kernels(s, basis="velocity_iso", outputs=(*SPEEDS, "hv_ratio"))
        du = g.gradients["group_velocity"][indices].sum()
        np.testing.assert_allclose(du, .2864609175608872, rtol=1e-7, atol=1e-8)
        curvature = d26.compute_frequency_curvature(s)
        np.testing.assert_allclose(curvature.group_velocity_omega_derivative,
                                   -.4096592081184003, rtol=1e-7, atol=1e-8)


def test_tracking_and_direct_cowling_reference():
    m = model(6., .65)
    periods = [2., 3., 4., 2.]
    curve = d26.compute_dispersion_curve(m, periods=periods, outputs=SPEEDS)
    for i, t in enumerate(periods):
        s = d26.compute_dispersion(m, period=t, outputs=SPEEDS)
        assert curve.phase_velocity[i] == pytest.approx(s.phase_velocity, abs=s.options.root_tolerance)
        assert curve.group_velocity[i] == pytest.approx(s.group_velocity, rel=1e-9)
    result = d26.compute_dispersion_cowling_rayleigh(m, period=2., region="all")
    assert result.diagnostics.status == "ok"
    assert result.reference_phase_velocity == pytest.approx(curve.phase_velocity[0], abs=1e-12)


@pytest.mark.parametrize("x", [-1.e-12, 0., 1.e-12, .25, .25+1.e-10])
def test_derivatives_at_acoustic_limits(x):
    # Choose density to put a root at the desired q^2 H^2 for a solid
    # halfspace. This exercises both derivatives of the entire functions.
    h, w, c = 2., math.pi, 1.5
    vp = 1/math.sqrt(1/c**2 - x/(w*h)**2)
    hs = low.create_isotropic_parameters(3.2, 5.8, 2.7)
    y = raw.get_rayleigh_minors([], [], hs, w, c, "Rayleigh")
    q = math.sqrt(abs(x))
    factor = 1 if x == 0 else q/(math.tanh(q) if x > 0 else math.tan(q))
    rho = factor*y[4]/(y[2]*w*w*h)
    m = d26.create_layer_cake_model([d26.create_fluid_parameters(vp, rho)], [h],
                                    d26.create_isotropic_parameters(3.2, 5.8, 2.7))
    s = d26.compute_dispersion(m, period=2., outputs=SPEEDS)
    assert abs(s.phase_velocity-c) <= s.options.root_tolerance
    e = d26.compute_energy_integrals(s)
    assert s.group_velocity == pytest.approx(e.group_velocity, rel=1e-9)
    h0 = d26.compute_hessian(s, basis="velocity_iso").hessian
    h1 = d26.compute_hessian(s, basis="velocity_iso", options=d26.Options(method="ad")).hessian
    np.testing.assert_allclose(h0, h1, rtol=1e-9, atol=1e-10)


def test_uniform_grid_matches_layer_cake():
    m = model(4., .65)
    ocean, silt, crust = m.materials
    grid = d26.create_grid_model([0., 4., 4., 4.8, 4.8, 16.8, 16.8],
                                 [ocean, ocean, silt, silt, crust, crust, m.halfspace],
                                 interpolation="stiffness")
    ref = d26.compute_dispersion(m, period=2., outputs=SPEEDS)
    s = d26.compute_dispersion(grid, period=2., outputs=SPEEDS)
    assert s.diagnostics.mode_verified and d26.compute_mode_count(s) == 0
    assert abs(s.phase_velocity-ref.phase_velocity) <= s.options.root_tolerance
    assert s.group_velocity == pytest.approx(ref.group_velocity, rel=1e-9)


def test_uniform_grid_tied_solid_gradients():
    # A constant layer perturbation moves both endpoint stiffnesses.
    m = model(6., .15)
    ocean, silt, crust = m.materials
    grid = d26.create_grid_model([0., 6., 6., 6.8, 6.8, 18.8, 18.8],
                                 [ocean, ocean, silt, silt, crust, crust, m.halfspace],
                                 interpolation="stiffness")
    outputs = (*SPEEDS, "hv_ratio")

    def gradients(profile):
        s = d26.compute_dispersion(profile, period=10., outputs=outputs)
        return d26.compute_kernels(s, outputs=outputs, basis="stiffness",
                                   options=d26.Options(method="ad")).gradients

    ref, actual = gradients(m), gradients(grid)
    for key in outputs:
        y = actual[key].reshape(-1, 6)
        tied = np.vstack((y[2]+y[3], y[4]+y[5], y[6]))
        np.testing.assert_allclose(tied, ref[key].reshape(-1, 6)[1:], rtol=1e-6, atol=1e-8)
    # Vary crustal L alone, holding A, C, F, N and density fixed. This
    # breaks isotropy even at an isotropic reference model. The 95-digit
    # full-state reference follows the root at L +/- 1e-20 GPa.
    for values in (ref["hv_ratio"].reshape(-1, 6)[2, 3],
                   actual["hv_ratio"].reshape(-1, 6)[4:6, 3].sum()):
        assert values == pytest.approx(7.676300239479e-6, rel=1e-6, abs=0.)


def test_graded_grid_keeps_the_fundamental():
    m = model(6., .3)
    ocean, silt, crust = m.materials
    iso = d26.create_isotropic_parameters
    bottom = iso(.31, 2., 1.9)
    # Midpoint of linear stiffness at fixed density and P speed.
    mid = iso(math.sqrt((.3**2+.31**2)/2.), 2., 1.9)
    results = []
    for z, points in (([], []), ([6.4], [mid])):
        grid = d26.create_grid_model([0., 6., 6., *z, 6.8, 6.8, 18.8, 18.8],
                                     [ocean, ocean, silt, *points, bottom, crust, crust, m.halfspace],
                                     interpolation="stiffness")
        s = d26.compute_dispersion(grid, period=2., outputs=SPEEDS,
                                   options=d26.Options(max_steps=8))
        assert s.diagnostics.status == "ok"
        assert s.diagnostics.mode_verified and d26.compute_mode_count(s) == 0
        results.append((s.phase_velocity, s.group_velocity))
    np.testing.assert_allclose(*results, rtol=1e-9)


@pytest.mark.parametrize("adaptive", [False, True])
def test_steep_grid_residual_with_loose_extrapolation_tolerance(adaptive):
    (ocean, sediment, crust), _, hs = stack(.1, 1., 1.)
    ref = 2.295426579963245  # 95-digit reference, T=3 s
    result = raw.compute_dispersion_romberg(
        [0., .1, .1, 1.1, 1.1, 13.1, 13.1],
        [ocean, ocean, sediment, sediment, crust, crust, hs],
        [False, True, False, True, False, True, False],
        3., "Rayleigh", ref*1.01, 3, 1.e-8, adaptive_root_scan=adaptive)
    assert abs(result[0]-ref) <= 1.e-12
    assert result[1] == pytest.approx(1.5446119992008562, rel=1e-9)
