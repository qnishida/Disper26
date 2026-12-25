"""Independent whole-layer checks. Run this file directly for the precision audit."""
import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import pytest
from mpmath import mp
from numpy import nextafter

from cowling_whole_layer import Layer, _phi, bed, coefficients, halfspace, initial, secular
from solid_cowling_modes import G
from vti_cowling_cases import cases
from vti_cowling_propagation import impedance, samples, thick
from vti_cowling_reference import Solid, determinant, generator, propagate, spectrum, water


ROCK = Solid(7, 4, 0, 4, 1, 3)
SEMISIMPLE = Solid(3, 8, -4, 4, .5, 2)
PAIRS = list(combinations(range(4), 2))


def finite_cases():
    for f in (-4., -2., 0., 2.):
        for value in ([nextafter(f, f-1), f, nextafter(f, f+1)] if abs(f) == 2 else [f]):
            yield replace(ROCK, F=value), 1, 1, 0
    for g in (nextafter(1/128, 0.), 1/128, nextafter(1/128, 1.)):
        yield replace(ROCK, F=-3), 3/256, 3/256, g
    yield SEMISIMPLE, 1, 1, 0
    yield Solid(2, 1, 0, 1, 1, 1), 1, 1, 0
    for g in range(4):
        yield Solid(4, 4, 2, 1, 1, 1), 0, 1, g
    for w in (0, 1, 1.3, 2):
        yield ROCK, w, 1, .25


def minors(q):
    return mp.matrix([q[i, 0]*q[j, 1]-q[i, 1]*q[j, 0] for i, j in PAIRS])


def exterior(e):
    full = mp.matrix(6, 6)
    for col, (i, j) in enumerate(PAIRS):
        full[:, col] = minors(mp.matrix([[e[r, i], e[r, j]] for r in range(4)]))
    full[:, 0] -= full[:, 5]
    return full[:5, :5]


def action(layer):
    out = mp.matrix(5, 5)
    for i in range(5):
        y, log = layer.apply(mp.eye(5)[:, i])
        out[:, i] = y*mp.exp(log)
    return out


def compare(a, b):
    return mp.norm(a-b)/max(1, mp.norm(b))


def finite(p, w, k, g):
    w, k, g = map(mp.mpf, (w, k, g))
    gen = generator(p, w, k, g)
    a, c, f, l, _, rho = p.stiffness()
    # Eulerian stress divergence and density perturbation, before cancellation.
    for i in range(4):
        z, t, r, s = mp.eye(4)[:, i]
        dz, dt, dr, ds = gen[:, i]
        density = -rho*(dz-k*r)
        yield "force", mp.matrix([c*dz-f*k*r-t, l*(dr+k*z)-s,
            dt-rho*g*dz-k*s-g*density+rho*w*w*z,
            ds+k*(f*dz-a*k*r-rho*g*z)+rho*w*w*r]), mp.zeros(4, 1)
    matrices = []
    for h in map(mp.mpf, ("0", ".03", "-.03", ".06", "3")):
        layer = Layer(p, w, k, g, h)
        actual = action(layer)
        matrices.append(actual)
        expected = exterior(mp.expm(h*gen))
        yield "matrix", layer.scale*actual*layer.undo, layer.scale*expected*layer.undo
        i, j, m, n, r = actual*initial(mp.matrix([[2, 1], [1, -1]]))
        yield "Plucker", (-i*i-j*r+m*n)/(i*i+j*j+m*m+n*n+r*r), 0
    eye, up, down, double, _ = matrices
    yield "zero", eye, mp.eye(5)
    yield "inverse", up*down, eye
    yield "composition", up*up, double
    h = mp.mpf("1e-30")  # central truncation O(1e-60), 70 digits left at 100 dps
    delta = action(Layer(p, w, k, g, h))-action(Layer(p, w, k, g, -h))
    yield "derivative", delta/(2*h), (exterior(mp.eye(4)+gen)-exterior(mp.eye(4)-gen))/2


def fixed_inputs():
    path = Path(__file__).parents[1]/"fixtures"/"vti_cowling_roots.json"
    roots = json.loads(path.read_text())
    for name, model, period, gs, gw, interval in cases():
        omega = 2*mp.pi/period
        w, k = map(mp.mpf, (float(omega), float(omega/roots[name]["c"])))
        yield name, model, w, k, gs, gw


def fixed_bed(model, w, k, gs, gw):
    y, log = bed(model, w, k, gs)
    q, _ = propagate(model, w, k, gs)
    signed = minors(q)[:5, :]
    yield "QR", y, signed/mp.norm(signed)
    # Independent physical log with initial displacement determinant one.
    z = impedance(model.halfspace, w, k, gs)
    q = mp.matrix([[1, 0], list(z[0, :]), [0, 1], list(z[1, :])])
    for p, h in reversed(model.layers):
        q = mp.expm(h*generator(p, w, k, gs))*q
    full = minors(q)[:5, :]
    yield "log", log-mp.log(mp.norm(full)), 0
    p = model.layers[0][0] if model.layers else model.halfspace
    scale = Layer(p, w, k, gs, 0).scale
    scaled = scale*full
    yield "bed", scale*y/mp.norm(scale*y), scaled/mp.norm(scaled)
    row = water(model, w, k, gw)[1, :].T
    pair = mp.matrix([full[2], full[4]])
    yield "secular", secular(model, w, k, gs, gw), mp.fdot(row, pair)/(mp.norm(row)*mp.norm(pair))


def checks():
    # Continuity at the static repeated isotropic rate. Use a perturbation
    # below the comparison target but with its square resolved at 100 dps
    # by computing the perturbed invariants with additional guard digits.
    p = Solid(4, 4, 2, 1, 1, 1)
    with mp.extradps(40):
        tiny = mp.mpf("1e-55")
        z = halfspace(p, 0, 1, tiny)
        small = action(Layer(p, 0, 1, tiny, 1))
    yield "static limit", 0, z, halfspace(p, 0, 1, 0)
    yield "static limit", 1, small, action(Layer(p, 0, 1, 0, 1))
    for index, args in enumerate(finite_cases()):
        for metric, a, b in finite(*args):
            yield metric, index, a, b
    for index, args in enumerate([*samples(), *finite_cases()]):
        if spectrum(*args) in ("mixed", "imaginary", "zero"):
            with pytest.raises(ValueError, match="Untrapped"):
                halfspace(*args)
            continue
        z = impedance(*args)
        actual = halfspace(*args)
        yield "impedance", index, actual, z
        if z[0, 1]:
            yield "coupling", index, actual[0, 1]/z[0, 1], 1
    for name, *args in fixed_inputs():
        for metric, a, b in fixed_bed(*args):
            yield metric, name, a, b


def test_close_nodes():
    with mp.workdps(100):
        # After removing the scale the Hermite slope differs by O(v).
        for u in (mp.pi, -mp.pi):
            for v in map(mp.mpf, ("1e-140", "-1e-140", "1e-1000000", "1e-80")):
                sigma, pairs = coefficients(+u, v, u*u-v)
                base, limit = coefficients(+u, mp.zero, u*u)
                for (_, slope), (_, derivative) in zip(pairs, limit):
                    assert abs(mp.exp(sigma-base)*slope-derivative) < mp.mpf("1e-52")
        p = Solid(3, 5, 0, 3, 1, 3)
        w = 1-mp.mpf("1e-80")
        expected = exterior(mp.expm(2*generator(p, w, 1, 0)))
        assert compare(action(Layer(p, w, 1, 0, 2)), expected) < mp.mpf("1e-50")
        for x in (mp.mpf("1e-220"), mp.mpf("-1e-220")):
            assert abs(_phi(x, 2)[0]-mp.exp(-2)) < mp.mpf("1e-52")


def test_limits_and_validation():
    with mp.workdps(100):
        model = next(m for name, m, *_ in cases() if name == "crust_iso")
        for h in (0, -1, mp.inf, mp.nan):
            with pytest.raises(ValueError, match="thickness"):
                bed(replace(model, layers=((ROCK, h),)), 1, 1, 0)
        assert halfspace(ROCK, 1, "1", 0) == halfspace(ROCK, 1, 1, 0)
        tiny = replace(model, water_depth=mp.mpf("1e-105"))
        assert abs(secular(tiny, 1, 1, G, G)-secular(replace(tiny, water_depth=0),
                                                    1, 1, G, G)) < mp.mpf("1e-50")
        # Exact static null vector. The tiny scaled result is unresolved
        # even if individual rounded matrix products happen to be zero.
        p = Solid(4, 4, 2, 1, 1, 1)
        with pytest.raises(ArithmeticError, match="cancellation"):
            Layer(p, 0, 1, 0, 100).apply(mp.matrix([2, 1, 0, 0, -4]))


def test_series_boundary():
    with mp.workdps(100):
        for radius in (mp.one-mp.mpf("1e-10"), mp.one+mp.mpf("1e-10")):
            for sign in (-1, 0, 1):
                for branch in (-1, 0, 1):
                    if not sign and not branch:
                        continue
                    size = radius/(abs(sign)+abs(branch))
                    u, v = sign*size, branch*size**2
                    sigma, values = coefficients(u, v, u*u-v)
                    # Independent coefficients from a two by two companion
                    # block, including the derivative at a repeated node.
                    block = mp.matrix([[u, v], [1, u]])
                    for j, (a, b) in enumerate(values, 1):
                        expected = mp.eye(2)/mp.factorial(j)
                        term = expected
                        for n in range(1, 45):
                            term = block*term/((2*n+j)*(2*n+j-1))
                            expected += term
                        assert compare(mp.exp(sigma)*mp.matrix([a, b]),
                                       expected[:, 0]) < mp.mpf("1e-50")


def test_pressure_node():
    with mp.workdps(100):
        model = next(m for name, m, *_ in cases() if name == "bare_horizontal")
        dry = replace(model, water_depth=0)
        w = 2*mp.pi/100
        c = mp.findroot(lambda v: secular(dry, w, w/v, G, 0), (4.19, 4.2))
        assert abs(c-mp.mpf("4.194322494566881")) < mp.mpf("1e-12")
        k = w/c
        depth = mp.pi/mp.sqrt((w/model.water_speed)**2-k*k)
        assert abs(secular(replace(model, water_depth=depth), w, k, G, 0)) < mp.mpf("1e-50")
        y, _ = bed(dry, w, k, G)
        assert abs(y[4]/y[2]) < mp.mpf("1e-50")


@pytest.mark.parametrize("period,digits,center,expected", [
    (10, 200, -240, "-240.154286912128475634334"),
    (5, 540, -965, "-964.776457070633784427369"),
])
def test_whole_layer_water_coordinate(period, digits, center, expected):
    # Same external-wave branch as test_vti_cowling_reference. Resolving
    # exp(center) in 1+t costs about 105 and 420 decimal digits respectively.
    model = next(m for name, m, *_ in cases() if name == "bare_horizontal")

    def residual(x):
        w = 2*mp.pi/period
        k = w*w*mp.sqrt(1+mp.exp(x))/G
        return secular(model, w, k, G, G)

    interval = (center-1, center+1)
    values = []
    for precision in (digits, digits+50):
        with mp.workdps(precision):
            assert residual(interval[0])*residual(interval[1]) < 0
            root = mp.findroot(residual, interval, solver="anderson",
                               tol=mp.mpf("1e-70"), maxsteps=200)
            assert abs(root-mp.mpf(expected)) < mp.mpf("1e-14")
            assert abs(residual(root)) < mp.mpf("1e-52")
            values.append(root)
    assert abs(values[0]-values[1]) < mp.mpf("1e-52")


def stress(subdominant):
    if subdominant:
        y = mp.matrix([4, 1, -2, -4, -8])
        layer = Layer(SEMISIMPLE, 1, 1, 0, 1000)
        assert layer.multiply(layer.scale*y) == -1000*layer.scale*y
        expected = y/mp.norm(y), mp.log(mp.norm(y))-1000
    else:
        hs = replace(ROCK, F=-3)
        layer = Layer(ROCK, 1, 1, .25, 1000)
        y = initial(halfspace(hs, 1, 1, .25))
        ref = thick(ROCK, 1, 1, .25, impedance(hs, 1, 1, .25), 1000)
        expected = mp.matrix(ref[:5]), ref[5]
    actual = layer.apply(y)
    return mp.matrix([*actual[0], actual[1]]), mp.matrix([*expected[0], expected[1]])


def test_cancellation_detection():
    with mp.workdps(100), pytest.raises(ArithmeticError, match="cancellation"):
        stress(True)


def roots():
    """Compare local crossings with the independent signed QR determinant."""
    for name, model, period, gs, gw, interval in cases():
        w = 2*mp.pi/period
        lo, hi = map(mp.mpf, interval)

        def residual(c):
            return secular(model, w, w/c, gs, gw)

        def reference(c):
            return determinant(model, w, w/c, gs, gw)

        right = residual(hi)
        assert residual(lo)*right < 0
        speeds = []
        for function in (residual, reference):
            c = mp.findroot(function, (lo, hi), solver="anderson",
                            tol=mp.mpf("1e-80"), maxsteps=100)
            assert lo < c < hi and abs(residual(c)) < mp.mpf("1e-52"), name
            speeds.append(c)
        step = (hi-lo)*mp.mpf("1e-8")
        for x in (lo, c-step, c+step, hi):
            assert mp.sign(residual(x)) == mp.sign(reference(x)) == mp.sign((x-c)*right)
        yield "root", name, *speeds


def test_precision_audit():
    with mp.workdps(100):
        base = list(checks())+list(roots())
    with mp.workdps(150):
        worst = {}
        refined = list(checks())+list(roots())
        assert len(base) == len(refined)
        for low, high in zip(base, refined):
            metric, case, a, b = low
            assert low[:2] == high[:2]
            error = max(compare(a, b), compare(*high[2:]))
            drift = max(compare(a, high[2]), compare(b, high[3]))
            for key, value in ((metric, error), ("drift", drift)):
                if key not in worst or value > worst[key][0]:
                    worst[key] = value, case, metric
            assert error < mp.mpf("1e-50") and drift < mp.mpf("1e-52"), low[:2]
        for key, (error, case, metric) in worst.items():
            print(key, mp.nstr(error, 6), case, metric)
        for sub, p, g in [(False, ROCK, .25), (True, SEMISIMPLE, 0)]:
            sigma = Layer(p, 1, 1, g, 1000).sigma
            digits = 100+int(mp.ceil(2*sigma/mp.log(10)))
            with mp.workdps(digits):
                a, b = stress(sub)
            with mp.workdps(digits+50):
                c, d = stress(sub)
                error = max(mp.norm(a-b), mp.norm(c-d))
                drift = max(mp.norm(a-c), mp.norm(b-d))
                print("thick", sub, digits, mp.nstr(error, 6), mp.nstr(drift, 6))
                assert error < mp.mpf("1e-50") and drift < mp.mpf("1e-52")


if __name__ == "__main__":
    test_precision_audit()
