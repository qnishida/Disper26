"""Independent flat VTI Cowling reference. Run inside mp.workdps(75) or higher.

Solids use GPa, g/cm^3 and km. The state is (w,t,r,s), z positive upwards.
Model.layers contains (Solid, thickness) pairs from bed to halfspace.
"""
from dataclasses import dataclass
from itertools import combinations

from mpmath import mp

from solid_cowling_reference import fluid_generator, integrate_layer


@dataclass(frozen=True)
class Solid:
    A: float
    C: float
    F: float
    L: float
    N: float
    rho: float
    supplied_eta: float = None

    def stiffness(self):
        a, c, f, l, n, rho = p = tuple(map(mp.mpf, (
            self.A, self.C, self.F, self.L, self.N, self.rho)))
        if not (all(map(mp.isfinite, p)) and rho > 0 and c > 0 and a > n > 0
                and l >= mp.mpf(1.e-10) and c*(a-n) > f*f):
            raise ValueError("Invalid or unstable VTI solid")
        return p

    def eta(self):
        a, _, f, l, _, _ = self.stiffness()
        if self.supplied_eta is not None:
            # Compare in the original input arithmetic, including the
            # rounding in velocity(). A changed stiffness invalidates eta.
            if (not mp.isfinite(self.supplied_eta) or
                    self.F != self.supplied_eta*(self.A-2*self.L)):
                raise ValueError("Inconsistent supplied VTI eta")
            return self.supplied_eta
        return None if a == 2*l else f/(a-2*l)

    @classmethod
    def velocity(cls, rho, ph, pv, sh, sv, eta):
        if not all(mp.isfinite(v) and v > 0 for v in (rho, ph, pv, sh, sv)) or not mp.isfinite(eta):
            raise ValueError("Invalid VTI velocity coordinates")
        a, c, n, l = (rho*v*v for v in (ph, pv, sh, sv))
        solid = cls(a, c, eta*(a-2*l), l, n, rho, eta)
        solid.stiffness()
        return solid


def generator(p, w, k, gs):
    a, c, f, l, _, rho = p.stiffness()
    d, gamma, b = rho*w*w, rho*gs*k, f*k/c
    return mp.matrix([[0, 1/c, b, 0], [-d, 0, gamma, k],
                      [-k, 0, 0, 1/l], [gamma, -b, (a-f*f/c)*k*k-d, 0]])


def spectrum(p, w, k, gs):
    """Classify the squared-rate polynomial before any spectral iteration."""
    w, k, gs = map(mp.mpf, (w, k, gs))
    if not (k > 0 and w >= 0 and gs >= 0 and all(map(mp.isfinite, (w, k, gs)))):
        raise ValueError("Invalid frequency, wavenumber or gravity")
    # Extra precision keeps adjacent binary64 inputs distinct at double roots.
    with mp.workprec(max(640, 2*mp.prec)):
        a, c, f, l, _, rho = p.stiffness()
        x, z = rho*w*w-l*k*k, rho*w*w-a*k*k
        b = l*x+c*z+((f+l)*k)**2
        m = x*z-(rho*gs*k)**2
        disc = b*b-4*c*l*m
        if m == 0:
            return "zero"
        if m < 0:
            return "mixed"
        if disc < 0:
            return "conjugate"
        if b > 0:
            return "imaginary"
        return "repeated" if disc == 0 else "real"


def basis(p, w, k, gs):
    """Matrix sign by Newton iteration, also valid on a Jordan block."""
    if spectrum(p, w, k, gs) not in ("real", "repeated", "conjugate"):
        raise ValueError("Untrapped halfspace")
    x = generator(p, w, k, gs)
    eye = mp.eye(4)
    for _ in range(128):
        inv = x**-1
        scale = mp.sqrt(mp.norm(inv)/mp.norm(x))
        x = (scale*x+inv/scale)/2
        if mp.norm(x*x-eye) <= mp.sqrt(mp.eps):
            # One more quadratic step keeps the iteration error below
            # the step used for a one-sided derivative at zero gravity.
            x = (x+x**-1)/2
            break
    else:
        raise ArithmeticError("Unresolved matrix sign")
    project = (eye+x)/2
    # Orient by the displacement minor, independently of eigenvector signs.
    def minor(ij):
        i, j = ij
        return project[0, i]*project[2, j]-project[2, i]*project[0, j]
    pair = max(combinations(range(4), 2), key=lambda ij: abs(minor(ij)))
    if not minor(pair):
        raise ArithmeticError("Singular displacement chart")
    i, j = pair
    return mp.matrix([[project[r, i], mp.sign(minor(pair))*project[r, j]] for r in range(4)])


def qr(q):
    """Positive diagonal QR with reorthogonalization of the second column."""
    u, v = q[:, 0], q[:, 1]
    a = mp.norm(u)
    u /= a
    b = mp.fdot(u, v)
    v -= b*u
    delta = mp.fdot(u, v)
    v -= delta*u
    d = mp.norm(v)
    if d <= mp.sqrt(mp.eps)*mp.norm(q):
        raise ArithmeticError("Lost rank during propagation")
    return mp.matrix([[u[i], v[i]/d] for i in range(4)]), mp.matrix([[a, b+delta], [0, d]])


def propagate(model, w, k, gs, *, save=False, refinement=1):
    if not isinstance(refinement, int) or refinement < 1:
        raise ValueError("Expected a positive integer refinement")
    q, _ = qr(basis(model.halfspace, w, k, gs))
    slabs = []
    for p, h in reversed(model.layers):
        if not mp.isfinite(h) or h <= 0:
            raise ValueError("Invalid thickness")
        g = generator(p, w, k, gs)
        # Bound growth to eight e-foldings per QR step, leaving ample
        # precision for the weaker column even at the minimum 75 digits.
        square = g*g
        b = mp.fsum(square[i, i] for i in range(4))/2
        gap = mp.sqrt(b*b-4*mp.det(g))
        rate = mp.sqrt(max(abs(b+gap), abs(b-gap))/2)
        n = refinement*max(1, int(mp.ceil(h*rate/8)))
        dz = mp.mpf(h)/n
        e = mp.expm(dz*g)
        for _ in range(n):
            bottom = q
            q, r = qr(e*q)
            if save:
                slabs.append((p, g, dz, bottom, r))
    return q, slabs


def water(model, w, k, gw):
    if not all(mp.isfinite(v) and v > 0 for v in
               (w, model.water_depth, model.water_density, model.water_speed)):
        raise ValueError("Invalid water column or frequency")
    if not mp.isfinite(gw) or gw < 0:
        raise ValueError("Invalid water gravity")
    return mp.expm(model.water_depth*fluid_generator(model, w, k, gw))


def match(q, b):
    """First row is surface traction, second row is solid shear."""
    return mp.matrix([list(b[1, 0]*q[0, :]+b[1, 1]*q[1, :]), list(q[3, :])])


def determinant(model, w, k, gs, gw):
    q, _ = propagate(model, w, k, gs)
    a = match(q, water(model, w, k, gw))
    return a[0, 0]*a[1, 1]-a[0, 1]*a[1, 0]


def _pressure_weights(q):
    t = mp.matrix([list(q[1, :]), list(q[3, :])])
    return mp.lu_solve(t, mp.matrix([-1, 0]))


def forced(model, w, k, gs):
    q, _ = propagate(model, w, k, gs)
    return q*_pressure_weights(q)


def forced_moments(model, w, k, gs, order=40, refinement=1):
    """Solid I1, I2, I3 and rho*w*r integral at unit bed pressure."""
    q, slabs = propagate(model, w, k, gs, save=True, refinement=refinement)
    return _solid_moments(model, w, k, gs, q, slabs, _pressure_weights(q), order,
                          mp.zeros(4, 1))


def coefficients(q, b):
    """Choose a null vector at a root, including a vanishing shear row."""
    a = match(q, b)
    i = 0 if mp.norm(a[0, :]) > mp.norm(a[1, :]) else 1
    v = mp.matrix([a[i, 1], -a[i, 0]])
    if not mp.norm(v):
        raise ArithmeticError("Nonunique bed field")
    surface = b*(q*v)[:2, :]
    if not surface[0] or abs(surface[1]) > mp.mpf("1e-12")*abs(surface[0]):
        raise ArithmeticError("Invalid surface normalization or residual")
    if abs((q*v)[3]) > mp.mpf("1e-12")*mp.norm(q*v):
        raise ArithmeticError("Unresolved shear traction")
    return v/surface[0]


def solve(model, w, gs, gw, interval, *, log_t=False):
    """Local root in an independently supplied sign-changing interval."""
    if mp.dps < 75:
        raise ValueError("Use at least 75 digits")
    if log_t and gw <= 0:
        raise ValueError("Log coordinate requires water gravity")

    def c(z):
        return mp.mpf(gw)/(w*mp.sqrt(1+mp.exp(z))) if log_t else z

    def f(z):
        return determinant(model, w, w/c(z), gs, gw)

    lo, hi = map(mp.mpf, interval)
    left, right = f(lo), f(hi)
    if not lo < hi or left*right >= 0:
        raise ValueError("Expected a sign-changing interval")
    scale = max(abs(left), abs(right))
    # findroot checks a squared residual. Leave two decimal guard digits
    # for the explicit 1e-18 verification in the caller's precision.
    z = mp.findroot(lambda x: f(x)/scale, (lo, hi), solver="anderson",
                    tol=mp.mpf("1e-40"), maxsteps=80)
    if not lo < z < hi or abs(f(z)/scale) > mp.mpf("1e-18"):
        raise ArithmeticError("Unresolved local root")
    return c(z), z


def derivatives(model, w, k, gs, gw):
    """Signed U and dc/dgs from the homogeneous determinant."""
    def f(a=w, b=k, g=gs):
        return determinant(model, a, b, g, gw)
    fk = mp.diff(lambda b: f(b=b), k)
    fw = mp.diff(lambda a: f(a=a), w)
    fg = mp.diff(lambda g: f(g=g), gs, direction=1 if gs == 0 else 0)
    return -fk/fw, w*fg/(k*k*fk)


def fields(model, w, k, gs, gw, order=40, refinement=1):
    """Surface-normalized bed, full energy moments and solid gravity integral."""
    q, slabs = propagate(model, w, k, gs, save=True, refinement=refinement)
    weights = coefficients(q, water(model, w, k, gw))
    bed = q*weights
    m = integrate_layer(fluid_generator(model, w, k, gw), model.water_depth,
                        bed[:2, :], order)
    rho = mp.mpf(model.water_density)
    row = mp.matrix([[rho*gw, -1]])*(k/(rho*w*w))
    rr = (row*m*row.T)[0]
    total = mp.matrix([rho*(m[0, 0]+rr),
                       m[1, 1]/(rho*mp.mpf(model.water_speed)**2)+2*rho*gw*k*(row*m)[0],
                       rho*(w/k)**2*rr, 0])

    return bed, _solid_moments(model, w, k, gs, q, slabs, weights, order, total)


def _solid_moments(model, w, k, gs, q, slabs, weights, order, total):
    def solid(p, m):
        a, c, f, l, _, density = p.stiffness()
        h = (a-f*f/c)*m[2, 2]
        wr = density*m[0, 2]
        return mp.matrix([density*(m[0, 0]+m[2, 2]),
                          m[1, 1]/c+m[3, 3]/l+k*k*h+2*gs*k*wr,
                          h+(m[0, 3]-f*m[1, 2]/c+gs*wr)/k, wr])

    for p, g, dz, bottom, r in reversed(slabs):
        weights = mp.lu_solve(r, weights)
        total += solid(p, integrate_layer(g, dz, bottom*weights, order))
        q = bottom
    # Integrate the two-dimensional restriction via the Kronecker sum.
    # This works for conjugate and defective rates without dividing by gaps.
    p = model.halfspace
    d = q.T*generator(p, w, k, gs)*q
    op = mp.matrix(4)
    for i in range(4):
        for j in range(4):
            op[i, j] = (d[i//2, j//2]*(i%2 == j%2) +
                        d[i%2, j%2]*(i//2 == j//2))
    rhs = mp.matrix([weights[i//2]*weights[i%2] for i in range(4)])
    tail = mp.lu_solve(op, rhs)
    total += solid(p, q*mp.matrix([[tail[0], tail[1]], [tail[2], tail[3]]])*q.T)
    return total
