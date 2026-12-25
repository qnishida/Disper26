"""Re-solve perturbed material models without the production kernel formulas."""
from mpmath import mp
import pytest

from solid_cowling_kernels import boundary, cases, perturb, response, sensitivities, solve
from solid_cowling_modes import G, SEDIMENT
from solid_cowling_reference import Model, fluid_generator, forced, integrate_layer, solid_generator


def differences(m, w, gs, gw, root, i, j, target):
    """Reject a possible branch change. Track both drift and absolute accuracy."""
    c, r, eta, x = root
    k = w/c
    material = (m.layers + (m.halfspace,))[i]
    value = mp.mpf(material[j])
    seed = c if x is None else x
    expected = list(target[:4])
    if x is not None:
        expected.append(target[4])
    # Differentiate log|y| directly, including a negative R or eta.
    expected.extend(value*d/y for y, d in zip((c, r, eta), target[1:4]))

    def evaluate(step):
        other = perturb(m, i, j, step)
        h = response(other, w, k, gs)
        cp, rp, ep, xp = solve(other, w, gs, gw, seed, x is not None)
        # These intervals isolate the reference roots, including the two
        # opposite crossings at 466.65 s. A vanished pair is not a zero.
        if abs(cp/c-1) >= mp.mpf(".001") or rp*r <= 0 or ep*eta <= 0:
            raise ValueError("Left isolated root")
        if x is not None and abs(xp-x) >= mp.mpf(".01"):
            raise ValueError("Left log coordinate interval")
        result = [h, cp, rp, ep]
        if x is not None:
            result.append(xp)
        result.extend(mp.log(abs(y)) for y in (cp, rp, ep))
        return result

    prev = None
    for level in range(17):
        step = value*mp.mpf("5e-5")/2**level
        try:
            above, below = evaluate(step), evaluate(-step)
        except ValueError:
            prev = None
            continue
        dlog = mp.log((value+step)/(value-step))
        slopes = [(a-b)/(2*step if n < len(above)-3 else dlog)
                  for n, (a, b) in enumerate(zip(above, below))]
        error = max(abs(a/b-1) for a, b in zip(slopes, expected))
        if prev is not None:
            drift = max(abs((a-b)/ref) for a, b, ref in zip(slopes, prev, expected))
            if max(error, drift) <= mp.mpf("1e-6"):
                return level, error, drift
        prev = slopes
    pytest.fail(f"No converged same-branch difference for layer {i}, parameter {j}")


# The 500-digit, 5 s case is checked in scaled form by the native fixture.
# At 10 s the velocity gap is already about 1e-105 in relative units.
CHECKS = [case for case in cases() if case[2] != 5 and
          (case[3] != 0 or case[0] == 3 or (case[0] == 0 and not case[4]))]
CHECKS.extend((1, Model((SEDIMENT,)), t, G, G, .1365, 75) for t in (99, 101))


@pytest.mark.parametrize("code,m,period,gs,gw,seed,digits", CHECKS)
def test_independent_material_increments(code, m, period, gs, gw, seed, digits):
    with mp.workdps(digits):
        w = 2*mp.pi/mp.mpf(period)
        if code in (1, 2, 3):
            seed = mp.log((mp.mpf(gw)/(w*seed))**2-1)
        root = solve(m, w, gs, gw, seed, code != 0)
        for i, row in enumerate(sensitivities(m, w, gs, gw, root)):
            for j, target in enumerate(row):
                level, error, drift = differences(m, w, gs, gw, root, i, j, target)
                assert level >= 1 and max(error, drift) <= mp.mpf("1e-6")


def test_direct_solid_moments():
    # Reproduce the independent state and moment checks in the native test.
    with mp.workdps(75):
        m = Model((SEDIMENT,))
        w = 2*mp.pi/100
        k = w/mp.mpf(.137)
        _, _, rates, modes = forced(m, w, k, G, G)
        gen = solid_generator(SEDIMENT, w, k, G)
        bottom = modes[0]+modes[1]
        finite = mp.expm(gen*mp.mpf("2.6"))*bottom
        tail = sum((a*mp.exp(-q*mp.mpf("1.5")) for a, q in zip(modes, rates)), mp.zeros(4, 1))
        assert abs(finite[0]/(-2.3187351799562967)-1) < 1.e-9
        assert abs(tail[0]/(-.008438331002547105)-1) < 1.e-9
        # Limit phase or decay per panel, then double quadrature order.
        rate = max(k, *(abs(q) for q in mp.eig(gen, left=False, right=False)))
        n = int(mp.ceil(3*rate))
        dz = mp.mpf(3)/n
        moments = []
        for order in (40, 80):
            y = bottom
            total = mp.zeros(4)
            for _ in range(n):
                total += integrate_layer(gen, dz, y, order)
                y = mp.expm(gen*dz)*y
            moments.append(total)
        assert mp.norm(moments[0]-moments[1]) < mp.mpf("1e-50")*mp.norm(moments[1])
        assert abs(moments[1][0, 0]/6.292819913428785-1) < 1.e-9


def test_deep_dilatation():
    # Analytic modal product at depth and below it. Keep precision through
    # the small dilatation of the nearly coincident P and SV modes.
    with mp.workdps(90):
        m = Model(())
        _, _, rates, modes = forced(m, mp.mpf(.1), 1, G, G)
        vs, vp, rho = map(mp.mpf, m.halfspace)
        point = tail = 0
        for a, q in zip(modes, rates):
            for b, p in zip(modes, rates):
                def dil(y):
                    return (y[1]-2*rho*vs**2*y[2])/(rho*vp**2)
                product = 2*rho*vp*dil(a)*dil(b)*mp.exp(-1000*(p+q))
                point += product
                tail += product/(p+q)
        assert abs(mp.ldexp(mp.re(point), 2893)/.940301590716938-1) < 1.e-9
        assert abs(mp.ldexp(mp.re(tail), 2894)/.9406035195830134-1) < 1.e-9


def test_pressure_node_derivative():
    # Direct homogeneous determinant, even when both factors in the
    # pressure-normalized equation would be singular.
    with mp.workdps(90):
        m = Model((), water_depth=80.434340099127)
        w = mp.pi/50

        def secular(c, other):
            y = boundary(other, w, w/c, G)
            b = mp.expm(m.water_depth*fluid_generator(other, w, w/c, 0.))
            return mp.re(b[1, 0]*y[0]+b[1, 1]*y[1])

        c = mp.findroot(lambda v: secular(v, m), (4.1513, 4.15132))
        fc = mp.diff(lambda v: secular(v, m), c)
        for j, target in enumerate((.7947928532541817, .06753819151020972, 0.)):
            fm = mp.diff(lambda d: secular(c, perturb(m, 0, j, d)), 0)
            assert abs(-fm/fc-target) <= 1.e-9*c/m.halfspace[j]


@pytest.mark.parametrize("gs,depth,point,layer,tail", [
    (0., 350, 3.1445409807278628e-43, 2.7530663481953574e-43, 8.80477568855965e-43),
    (0., 600, 9.077007415188255e-73, 7.946979800940677e-73, 2.54157966787337e-72),
    (0., 1000, 4.9494777953757466e-120, 4.333300422255927e-120, 1.3858633750005384e-119),
    (1.e-15, 600, 1.6300633946006877e-69, 1.5159990396838235e-69, 9.64615336608912e-69),
    (G, 600, 1.4954337295694256e-43, 1.3928031648267986e-43, 8.997808380865662e-43),
])
def test_fast_decay_reference(gs, depth, point, layer, tail):
    """Resolve the small compressional component before summing the modes."""
    with mp.workdps(90):
        m = Model(())
        w = mp.pi/5
        k = w/4
        _, _, rates, modes = forced(m, w, k, gs, G)
        vs, vp, rho = map(mp.mpf, m.halfspace)

        def dil(y):
            return (y[1]-2*rho*vs**2*k*y[2])/(rho*vp**2)

        values = [0, 0, 0]
        for a, q in zip(modes, rates):
            for b, p in zip(modes, rates):
                v = 2*rho*vp*dil(a)*dil(b)*mp.exp(-depth*(q+p))
                values[0] += v
                values[1] += v*(-mp.expm1(-q-p))/(q+p)
                values[2] += v*mp.exp(-q-p)/(q+p)
        for actual, expected in zip(values, (point, layer, tail)):
            assert abs(actual/expected-1) < 1.e-9
