"""Independent solid Cowling reference for small flat, isotropic P-SV stacks.

Depth is positive down, the state uses z positive up. Units are km, s and
g/cm^3. Use this direct high-precision solution away from dry pressure poles.
Use real wavenumbers and nonzero real or purely imaginary frequencies.
The direct exponentials and fixed quadrature are for short stacks.
No production propagation, branch selection or energy routines are used.
"""
from dataclasses import dataclass
from functools import lru_cache

from mpmath import mp


@dataclass(frozen=True)
class Model:
    layers: tuple  # top to bottom (Vs, Vp, density, thickness)
    halfspace: tuple = (4.5, 8., 3.3)
    water_depth: float = 3.
    water_speed: float = 1.5
    water_density: float = 1.03


def solid_generator(material, omega, k, gravity):
    """Upward generator for (w, t, r, s), with moving-interface tractions."""
    vs, vp, rho = map(mp.mpf, material[:3])
    c, mu = rho*vp**2, rho*vs**2
    f = c - 2*mu
    d, b, gamma = rho*omega**2, f*k/c, rho*gravity*k
    return mp.matrix([[0, 1/c, b, 0], [-d, 0, gamma, k],
                      [-k, 0, 0, 1/mu], [gamma, -b, (c-f*f/c)*k*k-d, 0]])


def fluid_generator(model, omega, k, gravity):
    rho, vp = mp.mpf(model.water_density), mp.mpf(model.water_speed)
    gravity = mp.mpf(gravity)
    b = k*k/(omega*omega)
    return mp.matrix([[gravity*b, (1/vp**2-b)/rho],
                      [rho*(gravity**2*b-omega**2), -gravity*b]])


def decaying_basis(material, omega, k, gravity):
    # A zero rate is a double eigenvalue. Roundoff can split it into an
    # apparently decaying/growing pair even in the high-precision eigensolve.
    # Check the constant term of the isotropic polynomial independently.
    vs, vp = map(mp.mpf, material[:2])
    k, gravity = mp.mpf(k), mp.mpf(gravity)
    omega = mp.convert(omega)
    w2 = omega**2
    if mp.im(w2):
        raise ValueError("Expected a real or purely imaginary frequency")
    shear = (k*vs)**2 - mp.re(w2)
    pressure = (k*vp)**2 - mp.re(w2)
    if shear <= 0 or shear*pressure <= (gravity*k)**2:
        raise ValueError("The halfspace must have two decaying modes")
    rates, vectors = mp.eig(solid_generator(material, omega, k, gravity))
    # Exclude roundoff in the real part of a purely oscillatory exponent.
    threshold = mp.sqrt(mp.eps)*max(map(abs, rates))
    keep = [i for i, q in enumerate(rates) if mp.re(q) > threshold]
    if len(keep) != 2:
        raise ValueError("The halfspace must have two decaying modes")
    return [rates[i] for i in keep], mp.matrix([[vectors[j, i] for i in keep] for j in range(4)])


def forced(model, omega, k, gs, gw):
    """Unit Lagrangian pressure at fixed k. Return residual, D/P and halfspace modes."""
    if omega == 0:
        raise ValueError("The fluid pressure solution requires a nonzero frequency")
    rates, basis = decaying_basis(model.halfspace, omega, k, gs)
    bed = basis
    for layer in reversed(model.layers):
        bed = mp.expm(layer[3]*solid_generator(layer, omega, k, gs))*bed
    weights = mp.lu_solve(mp.matrix([list(bed[1, :]), list(bed[3, :])]), mp.matrix([-1, 0]))
    y = bed*weights
    water = mp.expm(model.water_depth*fluid_generator(model, omega, k, gw))
    modes = [basis[:, i]*weights[i] for i in range(2)]
    residual = water[1, 0]*y[0] + water[1, 1]*y[1]
    return mp.re(residual), mp.re(y[0]), rates, modes


def mode(model, omega, seed, gs, gw):
    """Local solve near a supplied branch. Use at least 36 decimal digits."""
    # findroot verifies the squared residual. Leave the original 18 guard
    # digits and require at least 18 more for the 1e-9 residual check.
    if mp.dps < 36:
        raise ValueError("Insufficient precision for mode: use mp.workdps(36) or higher")

    def residual(c):
        return forced(model, omega, omega/c, gs, gw)[0]
    return mp.findroot(residual, (mp.mpf(seed), mp.mpf(seed)*mp.mpf("1.00000001")),
                       tol=mp.mpf(10)**(18-mp.dps))


def derivatives(model, omega, k, gs, gw):
    """Implicit group velocity and dc/dg_s at fixed frequency."""
    def f(w=omega, x=k, g=gs):
        return forced(model, w, x, g, gw)[0]
    fk = mp.diff(lambda x: f(x=x), k)
    fw = mp.diff(lambda w: f(w=w), omega)
    fg = mp.diff(lambda g: f(g=g), gs)
    return -fk/fw, omega*fg/(k*k*fk)


@lru_cache(None)
def _quadrature(precision, order):
    # Recompute the nodes if a caller changes working precision.
    with mp.workprec(precision):
        x, weight = mp.gauss_quadrature(order, "legendre")
        return tuple(zip(x, weight))


def integrate_layer(generator, height, bottom, order=40):
    """Integrate yy^T by direct Gauss-Legendre samples of the wavefield."""
    moment = mp.zeros(bottom.rows)
    half = mp.mpf(height)/2
    for x, weight in _quadrature(mp.prec, order):
        y = mp.expm(half*(x+1)*generator)*bottom
        moment += (half*weight)*y*y.T
    return moment


def energies(model, omega, k, gs, gw, *, parts=False, order=40):
    """Return I1, I2, I3 and the solid integral of rho*w*r, including its tail."""
    _, ratio, rates, modes = forced(model, omega, k, gs, gw)
    # The reconstructed field is real. Integrate every modal cross term.
    tail = mp.zeros(4)
    for a, q in zip(modes, rates):
        for b, p in zip(modes, rates):
            tail += (a*b.T)/(q+p)

    def solid_terms(material, m):
        vs, vp, rho = map(mp.mpf, material[:3])
        c, mu = rho*vp**2, rho*vs**2
        f = c-2*mu
        wr = rho*m[0, 2]
        horizontal = (c-f*f/c)*m[2, 2]
        return mp.matrix([rho*(m[0, 0]+m[2, 2]),
                          m[1, 1]/c+m[3, 3]/mu+k*k*horizontal+2*gs*k*wr,
                          horizontal+(m[0, 3]-f*m[1, 2]/c+gs*wr)/k, wr])

    total = solid_terms(model.halfspace, tail)
    tail_wr = total[3]
    bottom = modes[0]+modes[1]
    for layer in reversed(model.layers):
        gen = solid_generator(layer, omega, k, gs)
        total += solid_terms(layer, integrate_layer(gen, layer[3], bottom, order))
        bottom = mp.expm(layer[3]*gen)*bottom

    solid_i3 = total[2]
    gen = fluid_generator(model, omega, k, gw)
    m = integrate_layer(gen, model.water_depth, mp.matrix([ratio, -1]), order)
    rho, vp = mp.mpf(model.water_density), mp.mpf(model.water_speed)
    # Free slip at the bed. The fluid horizontal displacement follows
    # from the fluid momentum equation, independently of the solid r.
    row = mp.matrix([[rho*gw, -1]]) * (k/(rho*omega**2))
    rr = (row*m*row.T)[0]
    total[0] += rho*(m[0, 0]+rr)
    total[1] += m[1, 1]/(rho*vp**2)+2*rho*gw*k*(row*m)[0, 0]
    total[2] += rho*(omega/k)**2*rr
    values = tuple(map(mp.re, total))
    if parts:
        return values + (mp.re(solid_i3), mp.re(tail_wr))
    return values
