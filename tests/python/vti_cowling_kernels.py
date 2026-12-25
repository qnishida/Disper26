"""Independent derivatives for the internal VTI Cowling kernel driver.

Run python tests/python/vti_cowling_kernels.py from the repository root.
The layer derivatives differentiate the forced four-state problem. Point
derivatives insert the first variation of an infinitesimal transfer matrix.
No production energy, subspace or kernel functions are called.
"""
from dataclasses import replace
from multiprocessing import Pool

from mpmath import mp

from vti_cowling_cases import cases
from vti_cowling_reference import Solid, basis, forced, generator, solve, water


def coordinates(p, velocity):
    a, c, f, l, n, rho = p.stiffness()
    if velocity:
        return [rho, mp.sqrt(a/rho), mp.sqrt(c/rho), mp.sqrt(n/rho),
                mp.sqrt(l/rho), mp.mpf(p.eta())]
    return [a, c, f, l, n, rho]


def perturb(p, column, delta):
    velocity = column >= 6
    values = coordinates(p, velocity)
    values[column % 6] += delta
    return Solid.velocity(*values) if velocity else Solid(*values)


def change(model, layer, column, delta):
    if layer == len(model.layers):
        return replace(model, halfspace=perturb(model.halfspace, column, delta))
    layers = list(model.layers)
    p, h = layers[layer]
    layers[layer] = (perturb(p, column, delta), h)
    return replace(model, layers=tuple(layers))


def point(m, w, k, gs, layer, depth, column):
    p = (m.layers[layer][0] if layer < len(m.layers) else m.halfspace)
    q = basis(m.halfspace, w, k, gs)
    below = mp.eye(4)
    above = mp.eye(4)
    for i, (material, h) in enumerate(m.layers):
        g = generator(material, w, k, gs)
        if i < layer:
            above *= mp.expm(h*g)
        elif i == layer:
            above *= mp.expm(depth*g)
            below *= mp.expm((h-depth)*g)
        else:
            below *= mp.expm(h*g)
    if layer == len(m.layers):
        above *= mp.expm(depth*generator(p, w, k, gs))
    # Any nonsingular change of basis at the insertion depth cancels.
    v = below*q
    dg = mp.diff(lambda x: generator(perturb(p, column, x), w, k, gs), 0)

    def value(x):
        r = above*(v+x*dg*v)
        y = r[:, 0]*r[3, 1]-r[:, 1]*r[3, 0]
        return -y[0]/y[1]

    return mp.diff(value, 0)


def factors(m, w, c, gs, gw):
    k = w/c
    r = forced(m, w, k, gs)[0]

    def fluid(speed):
        b = water(m, w, w/speed, gw)
        return b[1, 1]/b[1, 0]

    rf = mp.diff(fluid, c)
    rs = mp.diff(lambda speed: forced(m, w, w/speed, gs)[0], c)
    dc = 1/(rf-rs)
    dx = -2*dc/c/(1-(c*w/gw)**2) if gw > w*c else 0
    return [dc, rf*dc, -k*(rf*dc-r*dc/c), dx]


def reference(index, digits):
    name, m, period, gs, gw, bracket = list(cases())[index]
    with mp.workdps(digits):
        w = 2*mp.pi/period
        c, _ = solve(m, w, gs, gw, bracket)
        k = w/c
        results = [factors(m, w, c, gs, gw)]
        for i in range(len(m.layers)+1):
            def response(d, j):
                return forced(change(m, i, j, d), w, k, gs)[0]
            results.append([mp.diff(lambda d: response(d, j), 0) for j in range(12)])
            depths = (0, m.layers[i][1]/2, m.layers[i][1]) if i < len(m.layers) else (0, 1)
            for depth in depths:
                row = [point(m, w, k, gs, i, depth, j) for j in range(12)]
                if i == 0 and depth == 0:
                    assert abs(row[3]) < mp.sqrt(mp.eps)
                    row[3] = 0
                results.append(row)
        return results


def verified(index):
    base = reference(index, 75)
    fine = reference(index, 100)
    with mp.workdps(75):
        for x, y in zip(base, fine):
            for a, b in zip(x, y):
                assert abs(a-b) <= abs(b)*mp.mpf("1e-11"), (index, a, b)
    return index, [[float(x) for x in r] for r in fine]


def tails():
    # Real, defective, conjugate and negative velocity-basis eta.
    print("""constexpr struct TailCase {
    double f, gs, point[6], integral[6];
} tails[] = {""")
    from solid_cowling_reference import Model
    for f, gs in ((-3., 0.), (-2., 0.), (0., 0.), (.5, 0.), (-3., .25), (0., .25)):
        p = Solid(7, 4, f, 4, 1, 3)
        m = Model((), p)
        with mp.workdps(100):
            # Finite insertion followed by a change to the entire tail.
            z = mp.mpf(4)
            split = Model(((p, z),), p)
            density = [point(m, 1, 1, gs, 0, z, j) for j in range(6)]
            def response(d, j):
                return forced(change(split, 1, j, d), 1, 1, gs)[0]
            integral = [mp.diff(lambda d: response(d, j), 0) for j in range(6)]
            print("    {"+str(f)+", "+str(gs)+", {"+", ".join(str(float(x)) for x in density)+"},")
            print("           {"+", ".join(str(float(x)) for x in integral)+"}},")
    print("};")


def near_isotropic():
    from numpy import nextafter
    from vti_cowling_cases import Model, material
    from vti_cowling_reference import qr
    print("""constexpr struct WeakCase {
    double a, gs, point;
} weak[] = {""")
    with mp.workdps(100):
        p = material((4.5, 8., 3.3), "iso")
        w = mp.mpf(float(2*mp.pi/10))
        k = w/4
        for end in (0., float("inf")):
            solid = replace(p, A=float(nextafter(p.A, end)), supplied_eta=None)
            for g in (0., 1.e-15):
                q, _ = qr(basis(solid, w, k, g))
                d = q.T*generator(solid, w, k, g)*q
                y = q*mp.expm(-600*d)*q.T*forced(Model((), solid), w, k, g)
                b = (y[1]+solid.F*k*y[2])/solid.C-k*y[2]
                print(f"    {{{solid.A}, {g}, {float(b*b)}}},")
    print("};")


def soft():
    from vti_cowling_cases import Model, material
    from vti_cowling_reference import qr

    print("""constexpr struct SoftCase {
    double vs, w, c, f, projection, deep;
} sediments[] = {""")
    with mp.workdps(100):
        for vs in (.05, .0001):
            p = material((vs, 1.5 if vs == .05 else 1., 1.9), "iso")
            w = mp.mpf(.8*vs)
            def response(dc, df, da):
                a, c, f, l, n, rho = p.stiffness()
                layer = Solid(a+da, c+dc, f+df, l, n, rho)
                m = Model(((layer, .5),), material((4.5, 8., 3.3), "iso"))
                return forced(m, w, 1, 0)[0]

            h = [mp.diff(func, 0) for func in (lambda x: response(x, 0, 0),
                 lambda x: response(0, x, 0), lambda x: response(x, x, x))]
            q, _ = qr(basis(p, w, 1, 0))
            d = q.T*generator(p, w, 1, 0)*q
            y = q*mp.expm(-120*d)*q.T*forced(Model((), p), w, 1, 0)
            h.append(((y[1]+p.F*y[2])/p.C-y[2])**2)
            print("    {"+", ".join(str(float(x)) for x in [vs, w, *h])+"},")
    print("};")


def emit():
    print("""// Generated by tests/python/vti_cowling_kernels.py.
// Model index in beds[], output factors per unit fixed-k derivative,
// then each layer integral followed by samples from its top down.
constexpr struct VtiKernelCase {
    int index;
    double factors[4], rows[15][12];
} kernels[] = {""")
    with Pool(4) as pool:
        for i, rows in pool.map(verified, (1, 5, 6, 9, 13, 14)):
            print("    {"+str(i)+", {"+", ".join(map(str, rows[0]))+"}, {")
            for row in rows[1:]:
                print("        {"+", ".join(map(str, row[:6]))+",")
                print("         "+", ".join(map(str, row[6:]))+"},")
            print("    }},")
    print("};")


if __name__ == "__main__":
    emit()
    tails()
    near_isotropic()
    soft()
