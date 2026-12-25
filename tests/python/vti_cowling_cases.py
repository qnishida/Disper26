"""Generate the VTI root manifest with independent precision and mesh checks.

Run python tests/python/vti_cowling_cases.py from the repository root.
"""
from dataclasses import replace
import json
import sys

from mpmath import mp

from solid_cowling_modes import CRUST, G, SEDIMENT, SOFT, STACK
from solid_cowling_reference import Model
from vti_cowling_reference import Solid, derivatives, fields, solve, forced


def material(row, variant):
    vs, vp, rho = row[:3]
    p = Solid.velocity(rho, vp, vp, vs, vs, 1.)
    if variant == "iso":
        return p
    if variant == "F":
        return replace(p, F=p.F*.96, supplied_eta=None)
    if variant == "N":
        return replace(p, N=p.N*1.06, supplied_eta=None)
    if variant == "vertical":
        return replace(p, C=p.C*1.05, L=p.L*1.03, supplied_eta=None)
    if variant != "horizontal":
        raise ValueError(variant)
    return replace(p, A=p.A*1.08, F=p.F*.96, N=p.N*1.06, supplied_eta=None)


def cases():
    def stack(rows, layer="iso", half="iso", h=3.):
        return Model(tuple((material(p, layer), p[3]) for p in rows),
                     material((4.5, 8., 3.3), half), water_depth=h)
    for variant in ("iso", "horizontal", "vertical", "F", "N"):
        yield "crust_"+variant, stack((CRUST,), variant), 100, G, G, (3.8, 4.25)
    for variant in ("horizontal", "vertical"):
        yield "bare_"+variant, stack((), half=variant), 100, G, G, (.13, .14)
        yield "sediment_"+variant, stack((SEDIMENT,), variant, variant), 100, G, G, (.12, .15)
    yield "stack", stack(STACK, "horizontal", "vertical"), 100, G, G, (.12, .15)
    for gs, gw, label in [(0., 0., "elastic"), (0., G, "water"), (G, 0., "solid")]:
        yield label, stack((CRUST,), "horizontal"), 100, gs, gw, (3.8, 4.25)
    for label, interval in [("lower", (.0544, .0548)), ("upper", (.0548, .0552))]:
        yield label, stack((SOFT,), half="horizontal", h=1.), 466.65, 0., G, interval


def reference(case, digits, order, refinement=1):
    _, m, period, gs, gw, interval = case
    with mp.workdps(digits):
        w = 2*mp.pi/period
        c, _ = solve(m, w, gs, gw, interval)
        k = w/c
        u, dc = derivatives(m, w, k, gs, gw)
        bed, (i1, i2, i3, wr) = fields(m, w, k, gs, gw, order, refinement)
        ratio = forced(m, w, k, gs)[0]
        errors = [i2/(w*w*i1)-1, i3/(c*i1*u)-1, c*c*k*wr/(w*w*i1*u*dc)-1,
                  bed[0]/(-bed[1]*ratio)-1]
        if max(map(abs, errors)) >= mp.mpf("1e-11"):
            raise ArithmeticError(str(errors))
        return dict(c=c, u=u, dc_dgs=dc, ratio=ratio, w=bed[0], t=bed[1], r=bed[2],
                    i1=i1, i2=i2, i3=i3, wr=wr)


def verified(case):
    base = reference(case, 75, 40)
    high = reference(case, 100, 40)
    quadrature = reference(case, 100, 80)
    fine = reference(case, 100, 80, 2)
    with mp.workdps(75):
        changes = [max(abs((a[key]-b[key])/b[key]) for key in high) for a, b in
                   ((base, high), (high, quadrature), (quadrature, fine))]
        if max(changes) >= mp.mpf("1e-11"):
            raise ArithmeticError("Unconverged reference for "+case[0])
    return case[0], {key: float(value) for key, value in fine.items()}, changes


if __name__ == "__main__":
    from multiprocessing import Pool

    roots = {}
    with Pool(4) as pool:
        for name, values, changes in pool.map(verified, cases()):
            print(name, *(mp.nstr(x, 6) for x in changes), file=sys.stderr)
            roots[name] = values
    print(json.dumps(roots, sort_keys=True, indent=2))
