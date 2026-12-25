"""Independent checks for the fixed-frequency coupled VTI inventories.

Run with OPENBLAS_NUM_THREADS=1 from the repository root. The spectral
pencil approximates the entire column, including a clamped distant end.
It uses neither halfspace impedance nor a scalar dispersion equation.
"""
import numpy as np
from scipy.linalg import eigvals
from mpmath import mp

from solid_cowling_reference import fluid_generator
from vti_cowling_cases import cases
from vti_cowling_reference import generator, spectrum, derivatives, solve


def cutoff(m, w, gs):
    lo, hi = 0., 5.
    for _ in range(60):
        c = (lo+hi)/2
        if spectrum(m.halfspace, w, w/c, gs) in ("real", "repeated", "conjugate"):
            lo = c
        else:
            hi = c
    return lo


def pencil(m, w, gs, gw, degree, panels):
    """Lobatto collocation of dy/dz=G(k)y, z positive upwards."""
    n = degree
    x = np.cos(np.pi*np.arange(n+1)/n)
    b = (-1.)**np.arange(n+1)
    b[[0, -1]] *= 2
    d = np.outer(b, 1/b)/(np.subtract.outer(x, x)+np.eye(n+1))
    d -= np.diag(d.sum(axis=1))
    layers = [(None, m.water_depth), *m.layers]
    layers.extend((m.halfspace, 4.**i) for i in range(panels))
    size = (4*len(layers)-2)*(n+1)
    a, linear, quadratic = np.zeros((3, size, size))
    first = 0
    rows = []
    for p, h in layers:
        r = 4 if p else 2
        last = first+n*r

        def matrix(k):
            g = generator(p, w, k, gs) if p else fluid_generator(m, w, k, gw)
            return np.array(g.tolist(), dtype=float)

        g0, plus, minus = map(matrix, (0, 1, -1))
        a[first:last, first:last+r] = np.kron(2*d[:-1]/h, np.eye(r))
        block = np.s_[first:last, first:last]
        a[block] -= np.kron(np.eye(n), g0)
        linear[block] = -np.kron(np.eye(n), (plus-minus)/2)
        quadratic[block] = -np.kron(np.eye(n), (plus+minus)/2-g0)
        rows.extend(range(last, last+r))
        first = last+r

    # Surface t=0, continuous w,t and free shear, welded solids, clamped end.
    a[rows.pop(0), 1] = 1
    for j in range(2):
        a[rows.pop(0), [2*n+j, 2*n+2+j]] = [1, -1]
    a[rows.pop(0), 2*n+5] = 1
    for end in range(2*n+2+4*n, size-4, 4*(n+1)):
        for j in range(4):
            a[rows.pop(0), [end+j, end+4+j]] = [1, -1]
    a[rows, [-4, -2]] = 1
    # Introduce y=k Q x only for nonzero rows of the quadratic term.
    active = quadratic.any(axis=1)
    eye = np.eye(active.sum())
    lhs = np.block([[-a, np.zeros((size, len(eye)))], [0*quadratic[active], eye]])
    rhs = np.block([[linear, np.eye(size)[:, active]],
                    [quadratic[active], 0*eye]])
    k = eigvals(lhs, rhs)
    k = k[np.isfinite(k) & (k.real > w/cutoff(m, w, gs)) & (abs(k.imag) < 1.e-7*k.real)]
    return np.sort(w/k.real)


# At small speed the impedance grows as k with positive static inertia.
# The exiting ocean crossing cancels the gravity offset (order zero).
# Move the lower end towards zero and approach the cutoff from below.
INTERVALS = {
    "bare_horizontal": [(.13, .14), (4.1, 4.3)],
    "crust_horizontal": [(.13, .14), (3.8, 4.25)],
    "lower": [(.01, .03), (.0544, .0548), (.0548, .0552), (4.1, 4.3)],
}


def surface_det(a):
    # LU singularity detection can discard the shear row when the water
    # propagator is exponentially large. Normalize the traction row first.
    return (a[0, 0]*a[1, 1]-a[0, 1]*a[1, 0])/mp.norm(a[0, :])


def scan(m, w, gs, gw, end):
    from vti_cowling_reference import propagate, match, water

    def sample(c):
        k = w/mp.mpf(c)
        q, _ = propagate(m, w, k, gs)
        b = water(m, w, k, gw)
        a = match(q, b)
        dry = q[1, 0]*q[3, 1]-q[1, 1]*q[3, 0]
        return float(surface_det(a)), float(dry), float(b[1, 0]/mp.norm(b))

    grid = np.unique(np.r_[np.geomspace(.001, end-.000001, 210),
                           np.linspace(.05, .06, 31), float(gw/w),
                           end-np.power(10., -np.arange(2, 12))])
    data = {x: sample(x) for x in grid}
    for _ in range(3):
        grid = sorted(data)
        refine = set()
        for vals in np.array([data[c] for c in grid]).T:
            for i in np.where(vals[1:]*vals[:-1] <= 0)[0]:
                refine.add(i)
            slope = np.diff(vals)
            for i in np.where(slope[1:]*slope[:-1] < 0)[0]:
                refine.update((i, i+1))
        for i in refine:
            x = (grid[i]+grid[i+1])/2
            data[x] = sample(x)
    grid = sorted(data)
    return [(a, b) for a, b in zip(grid, grid[1:]) if data[a][0]*data[b][0] < 0]


def endpoints(m, w, gs, gw, end):
    """Check the limiting signs independently of counting in the solver."""
    from vti_cowling_reference import match, propagate, water, basis

    def negative(q, b):
        return surface_det(match(q, b)) < 0

    # As c -> 0 the static impedance of the top solid grows as k.
    # With gw>0 the growing water row, normalized by a positive scale,
    # approaches (rho*gw,-1). Its traction term dominates. One pressure
    # zero in the water cancels the gravity offset, leaving order zero.
    top = m.layers[0][0] if m.layers else m.halfspace
    q = basis(top, 0, 1, 0)
    z = mp.matrix([list(q[i, :]) for i in (1, 3)])*mp.matrix([list(q[i, :]) for i in (0, 2)])**-1
    assert min(mp.eigsy(z, eigvals_only=True)) > 0
    for c in (.001, .0005):
        k = w/c
        q, _ = propagate(m, w, k, gs)
        b = water(m, w, k, gw)
        dry = q[1, 0]*q[3, 1]-q[1, 1]*q[3, 0]
        assert dry > 0 and b[1, 0] > 0 and negative(q, b)

    # For these three halfspaces the cutoff is the first zero of the
    # constant coefficient (one decay rate vanishes). At a simple zero
    # the impedance is continuous in sqrt(cutoff-c) on the trapped side.
    a, _, _, l, _, rho = m.halfspace.stiffness()
    def constant(c):
        k = w/c
        return (rho*w*w-l*k*k)*(rho*w*w-a*k*k)-(rho*gs*k)**2
    limit = mp.findroot(constant, (end-.01, end+.01))
    assert abs(limit-end) < 1.e-12
    for gap in ("1e-11", "1e-20", "1e-30"):
        k = w/(limit-mp.mpf(gap))
        q, _ = propagate(m, w, k, gs)
        assert negative(q, water(m, w, k, gw))


def inventory(case):
    name, model, period, gs, gw, _ = case
    with mp.workdps(35):
        w = 2*mp.pi/period
        end = cutoff(model, w, gs)
        found = scan(model, w, gs, gw, end)
    roots = []
    with mp.workdps(75):
        w = 2*mp.pi/period
        endpoints(model, w, gs, gw, end)
        for a, b in found:
            c, _ = solve(model, w, gs, gw, (a, b))
            u, _ = derivatives(model, w, w/c, gs, gw)
            roots.append((float(c), int(mp.sign(u))))
    print(name, end, roots, flush=True)
    assert len(roots) == len(INTERVALS[name])
    for (a, b), (c, sign) in zip(INTERVALS[name], roots):
        assert a < c < b and sign == (-1 if a == .0544 else 1)
    # Singular pencils also give spurious high-k roots which move with
    # order. Require a one-to-one match across both meshes before checking
    # against the determinant. The loose matching window (1 ppm) is only
    # for identifying candidates, far below the closest separation (1%).
    meshes = []
    for mesh in [(15, 8), (20, 9)]:
        waves = pencil(model, float(w), gs, gw, *mesh)
        meshes.append(waves)
    common = np.isclose(meshes[0][:, None], meshes[1], rtol=1.e-6, atol=0.)
    assert common.sum() == len(roots)
    for waves, mask in zip(meshes, [common.any(axis=1), common.any(axis=0)]):
        np.testing.assert_allclose(waves[mask], [c for c, _ in roots], rtol=1.e-9, atol=0.)
        print(name, "nonconverging candidates", waves[~mask], flush=True)


def stability():
    """Follow a free-surface eigenvalue through zero at fixed low k."""
    from vti_cowling_reference import Solid

    k = mp.mpf(".01")
    p = Solid(7, 4, -3, 4, 1, 3)
    for density in (None, 4):
        def impedance(y, g):
            # y=omega^2/k^2 may be negative. Select decay independently
            # from the full generator even for imaginary frequency.
            w = k*mp.sqrt(y)
            rates, vectors = mp.eig(generator(p, w, k, g))
            cols = [i for i, rate in enumerate(rates) if rate.real > 0]
            assert len(cols) == 2
            q = mp.matrix([[vectors[r, i] for i in cols] for r in range(4)])
            if density:
                cover = Solid(7, 4, -3, 4, 1, density)
                q = mp.expm(10*generator(cover, w, k, g))*q
            z = mp.matrix([list(q[i, :]) for i in (1, 3)])
            z *= mp.matrix([list(q[i, :]) for i in (0, 2)])**-1
            return z.apply(mp.re)

        for gs in (.006, .0068, .008):
            z = impedance(0, gs)
            y = mp.findroot(lambda y: mp.det(impedance(y, gs)), (-.02, .02))
            negative = gs > (.0065 if density else .007)
            inertia = sum(e < 0 for e in mp.eigsy(z, eigvals_only=True))
            assert (y < 0) == negative and inertia == int(negative)


if __name__ == "__main__":
    with mp.workdps(45):
        stability()
    from multiprocessing import Pool
    with Pool(3) as pool:
        pool.map(inventory, [case for case in cases() if case[0] in INTERVALS])
