"""Slow, independent perturbation checks. Run directly from the repository root."""
from dataclasses import replace
from multiprocessing import Pool

from mpmath import mp

from vti_cowling_kernels import change, coordinates, factors, perturb, point
from vti_cowling_cases import cases
from vti_cowling_reference import determinant, forced, solve


def differences(index, layer, column):
    """Re-solve both dispersion problems locally, including on the reverse branch."""
    name, m, period, gs, gw, interval = list(cases())[index]
    with mp.workdps(75):
        w = 2*mp.pi/period
        c, _ = solve(m, w, gs, gw, interval)
        k = w/c
        r = forced(m, w, k, gs)[0]
        h = mp.diff(lambda d: forced(change(m, layer, column, d), w, k, gs)[0], 0)
        dc, dr, de, dx = factors(m, w, c, gs, gw)
        p = m.halfspace if layer == len(m.layers) else m.layers[layer][0]
        param = coordinates(p, column >= 6)[column % 6]
        step = abs(param) or (mp.sqrt(p.A*p.C) if column == 2 else 1)
        dw = -mp.diff(lambda d: determinant(change(m, layer, column, d), w, k, gs, gw), 0)
        dw /= mp.diff(lambda freq: determinant(m, freq, k, gs, gw), w)
        target = [h, h*dc, h*dr, h*de, dw]
        if dx:
            target.append(h*dx)
        if param:
            target.extend([param*h*dc/c, param*h*dr/r, param*h*de/(-k*r)])

        def evaluate(delta):
            model = change(m, layer, column, delta)
            def residual(a, b):
                return determinant(model, a, b, gs, gw)
            speed = mp.findroot(lambda v: residual(w, w/v), (c, c*(1+mp.mpf("1e-8"))))
            freq = mp.findroot(lambda f: residual(f, k), (w, w*(1+mp.mpf("1e-8"))))
            if not interval[0] < speed < interval[1] or abs(freq/w-1) >= .001:
                raise ValueError("Left the isolated branch")
            q = w/speed
            ratio = forced(model, w, q, gs)[0]
            # A simple crossing has the sign of -F_k/F_omega.
            fk = mp.diff(lambda b: residual(w, b), q)
            fw = mp.diff(lambda a: residual(a, q), w)
            if mp.sign(-fk/fw) != (-1 if name == "lower" else 1) or ratio*r <= 0:
                raise ValueError("Unresolved orientation")
            result = [forced(model, w, k, gs)[0], speed, ratio, -q*ratio, freq]
            if dx:
                if gw <= w*speed:
                    raise ValueError("Left log coordinate")
                result.append(mp.log((gw/(w*speed))**2-1))
            if param:
                result.extend(mp.log(abs(v)) for v in (speed, ratio, -q*ratio))
            return result

        prev = extrapolated = None
        for level in range(17):
            delta = step*mp.mpf("5e-5")/2**level
            try:
                plus, minus = evaluate(delta), evaluate(-delta)
            except ValueError:
                prev = extrapolated = None
                continue
            slopes = [(x-y)/(mp.log((param+delta)/(param-delta)) if param and j >= len(target)-3
                              else 2*delta) for j, (x, y) in enumerate(zip(plus, minus))]
            if prev is not None:
                def converged(new, old):
                    return all(max(abs(x-ref), abs(x-y)) <= mp.mpf("1e-6")*abs(ref)
                               for x, y, ref in zip(new, old, target))
                if converged(slopes, prev):
                    return name, layer, column, level, 2
                # Near the fold the cubic response can dominate the
                # three-point stencil even at level 16. Compare successive
                # four-point centered stencils on the same valid samples.
                fourth = [(4*x-y)/3 for x, y in zip(slopes, prev)]
                if extrapolated is not None and converged(fourth, extrapolated):
                    return name, layer, column, level, 4
                extrapolated = fourth
            prev = slopes
        raise AssertionError((name, layer, column, slopes, target))


def thin(layer, bottom, column):
    """One-sided thin insertions at fixed total depth, including the bed."""
    _, m, period, gs, _, _ = list(cases())[1]
    with mp.workdps(60):
        w = 2*mp.pi/period
        k = w/4
        cover, height = m.layers[0]
        p = m.halfspace if layer else cover
        target = point(m, w, k, gs, layer, height if bottom else 0, column)
        value = coordinates(p, column >= 6)[column % 6]
        prev = None
        for level in range(17):
            width = mp.mpf("1e-5")/2**level
            delta = mp.mpf("5e-5")*abs(value)/2**level
            def response(d):
                insert = (perturb(p, column, d), width)
                if layer:
                    layers = (*m.layers, insert)
                else:
                    rest = (cover, height-width)
                    layers = (rest, insert) if bottom else (insert, rest)
                return forced(replace(m, layers=layers), w, k, gs)[0]
            slope = (response(delta)-response(-delta))/(2*delta*width)
            if prev is not None:
                if target == 0 and column == 3 and not layer and not bottom:
                    # s vanishes at the bed. Its mean square tends to zero
                    # quadratically, unlike an exactly null material axis.
                    if abs(slope) < abs(prev)/3 and abs(slope) < mp.mpf("1e-12"):
                        return level
                elif max(abs(slope-target), abs(slope-prev)) <= abs(target)*mp.mpf("1e-6"):
                    return level
            prev = slope
        raise AssertionError((layer, bottom, column, slope, target))


if __name__ == "__main__":
    with Pool(5) as pool:
        for case in ((1, 0), (1, 1), (5, 0), (13, 0), (13, 1), (14, 0)):
            print(pool.starmap(differences, [(*case, j) for j in range(12)]), flush=True)
        for side in ((0, False), (0, True), (1, False)):
            print(side, pool.starmap(thin, [(*side, j) for j in range(12)]), flush=True)
