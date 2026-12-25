"""High-precision, whole-layer reduced delta action for flat P-SV tests.

Use mp.workdps(100) or higher. No root counting or production dispatch.
Lengths in km, time in s, stiffness in GPa. Upward z, minors 12,13,14,23,24.
"""
from mpmath import mp

from solid_cowling_reference import fluid_generator


def invariants(p, w, k, g):
    w, k, g = map(mp.mpf, (w, k, g))
    if not (w >= 0 and k > 0 and g >= 0 and all(map(mp.isfinite, (w, k, g)))):
        raise ValueError("Invalid solid parameters")
    a, c, f, l, _, rho = p.stiffness()
    d, gamma = rho*w*w, rho*g*k
    x, z, j = d-l*k*k, d-a*k*k, (f+l)*k
    b, determinant = l*x+c*z+j*j, x*z-gamma**2
    return x, z, j, gamma, b, determinant, b*b-4*c*l*determinant


def halfspace(p, w, k, g):
    """Positive decay sheet. A vanishing rate is excluded."""
    k = mp.mpf(k)
    _, c, f, l, _, _ = p.stiffness()
    x, z, j, gamma, b, det, disc = invariants(p, w, k, g)
    if not (x < 0 and z < 0 and det > 0 and (b <= 0 or disc < 0)):
        raise ValueError("Untrapped halfspace")
    product = mp.sqrt(det/(c*l))
    rate2 = (2*product-b/(c*l) if b <= 0 else
             -disc/(c*l*(2*c*l*product+b)))
    rate = mp.sqrt(rate2)
    den = c*l*rate2+j*j
    z11 = c*(l*rate*(c*product-x)+j*gamma)/den
    z22 = l*(c*rate*(l*product-z)-j*gamma)/den
    u, v = f*x-c*z, c*(l-f)
    cross = ((c*l*u*u-v*v*det)/(c*l*(u-v*product))
             if u*v < 0 else u+v*product)
    z12 = l*(c*rate*gamma+k*cross)/den
    return mp.matrix([[z11, z12], [z12, z22]])


def initial(z):
    return mp.matrix([z[0, 1], 1, z[1, 1], z[0, 0],
                      z[0, 0]*z[1, 1]-z[0, 1]**2])


def _series(u, v, j):
    # Reduce x**n modulo (x-u)**2-v. For radius <= 1 the remaining
    # tails after n are bounded by twice the next factorial majorants.
    r = abs(u)+mp.sqrt(abs(v))
    a, b, factorial = mp.one, mp.zero, mp.factorial(j)
    alpha, beta, n = 1/factorial, mp.zero, 0
    while True:
        n += 1
        factorial *= (2*n+j-1)*(2*n+j)
        a, b = u*a+v*b, a+u*b
        alpha += a/factorial
        beta += b/factorial
        if 2*(n+1)*r**n < mp.eps*factorial*(2*n+j+1)*(2*n+j+2):
            return alpha, beta


def _phi(x, sigma):
    """Both entire functions multiplied by exp(-sigma)."""
    if not x:
        return mp.exp(-sigma), mp.exp(-sigma)/2
    z = mp.sqrt(x)
    values = (mp.exp(z-sigma)*(-mp.expm1(-2*z))/(2*z),
              2*(mp.exp((z-sigma)/2)*(-mp.expm1(-z))/(2*z))**2)
    return values if mp.im(x) else tuple(map(mp.re, values))


def coefficients(u, v, node_product):
    gap = mp.sqrt(v)
    large = u+gap if u >= 0 else u-gap
    small = node_product/large if large else mp.zero
    sigma = max(abs(mp.sqrt(x).real) for x in (large, small))
    if abs(u)+abs(gap) <= 1:
        return sigma, [tuple(t*mp.exp(-sigma) for t in _series(u, v, j))
                       for j in (1, 2)]
    # The first correction is O(v) outside the unit disk. Use the
    # Hermite limit below working precision instead of unbounded extradps.
    if abs(v) < mp.eps:
        a, b = _phi(u, sigma)
        z = mp.sqrt(u)
        ch = mp.re(mp.exp(z-sigma)+mp.exp(-z-sigma))/2
        return sigma, [(a, (ch-a)/(2*u)), (b, (a/2-b)/u)]
    # Pay for digits lost to the divided difference at close large nodes.
    extra = max(0, int(mp.ceil(mp.log10(abs(large/gap)))))
    if extra > mp.dps:
        raise ArithmeticError("Insufficient precision for separated nodes")
    with mp.extradps(extra):
        delta = mp.sqrt(v) if u >= 0 else -mp.sqrt(v)
        # For close nodes recover both at the higher precision. The product
        # was rounded before extradps and would contaminate the difference.
        # Use the product only if subtraction can cancel a small node.
        other = u-delta if abs(delta) < abs(u)/2 else node_product/(u+delta)
        pairs = zip(_phi(u+delta, sigma), _phi(other, sigma))
        return sigma, [(((a+b)/2).real, ((a-b)/(2*delta)).real) for a, b in pairs]


class Layer:
    """One action per layer, with positive physical norm and logarithmic scale."""

    def __init__(self, p, w, k, g, h):
        w, k, h = map(mp.mpf, (w, k, h))
        if not mp.isfinite(h):
            raise ValueError("Invalid layer thickness")
        a, c, f, l, _, rho = p.stiffness()
        _, _, _, gamma, b, det, disc = invariants(p, w, k, g)
        self.u = -h*h*b/(c*l)
        v = 4*h**4*det/(c*l)
        self.sigma, self.weights = coefficients(self.u, v, h**4*disc/(c*l)**2)
        t = k*mp.sqrt(c*l)
        self.scale = mp.diag([1, t, 1, 1, 1/t])
        self.undo = mp.diag([1, 1/t, 1, 1, t])
        d, b, a = rho*w*w, f*k/c, (a-f*f/c)*k*k-rho*w*w

        def multiply(y):
            i, j, m, n, r = y
            return h*mp.matrix([gamma*j/t+k*m-b*n, t*(m/l+n/c),
                                -2*b*i+a*j/t+t*r/c, 2*k*i-d*j/t+t*r/l,
                                (-2*gamma*i-d*m+a*n)/t])
        self.multiply = multiply
        self.absolute = mp.matrix(5, 5)
        for i in range(5):
            self.absolute[:, i] = multiply(mp.eye(5)[:, i]).apply(abs)

    def apply(self, physical):
        y = self.scale*physical
        y1 = self.multiply(y)
        y2 = self.multiply(y1)
        w1 = self.multiply(y2-self.u*y)
        w2 = self.multiply(w1)
        (a, b), (c, d) = self.weights
        terms = [mp.exp(-self.sigma)*y, a*y1, c*y2, b*w1, d*w2]
        result = sum(terms, mp.zeros(5, 1))
        # Reserve 50 target digits plus 10 guard digits in the final
        # addition. This is not a forward error bound on the entire action.
        # Bound intermediate products without subtracting cancelling terms.
        x = y.apply(abs)
        x1 = self.absolute*x
        x2 = self.absolute*x1
        x3 = self.absolute*(x2+abs(self.u)*x)
        x4 = self.absolute*x3
        bound = mp.exp(-self.sigma)*x+abs(a)*x1+abs(c)*x2+abs(b)*x3+abs(d)*x4
        for scale in (mp.eye(5), self.undo):
            if mp.norm(scale*result) <= 10**60*mp.eps*mp.norm(scale*bound):
                raise ArithmeticError("Insufficient precision for cancellation")
        result = self.undo*result
        norm = mp.norm(result)
        return result/norm, self.sigma+mp.log(norm)


def bed(model, w, k, gs):
    y = initial(halfspace(model.halfspace, w, k, gs))
    log = mp.log(mp.norm(y))
    y /= mp.norm(y)
    for p, h in reversed(model.layers):
        if not 0 < mp.mpf(h) < mp.inf:
            raise ValueError("Invalid layer thickness")
        y, increment = Layer(p, w, k, gs, h).apply(y)
        log += increment
    return y, log


def secular(model, w, k, gs, gw):
    w, k, gw = map(mp.mpf, (w, k, gw))
    if not (w > 0 and 0 <= gw < mp.inf and 0 <= model.water_depth < mp.inf):
        raise ValueError("Invalid dynamic boundary parameters")
    y, _ = bed(model, w, k, gs)
    pair = mp.matrix([y[2], y[4]])
    if not mp.norm(pair):
        raise ArithmeticError("Degenerate bed pair")
    row = mp.matrix([0, 1])
    if model.water_depth:
        m = model.water_depth*fluid_generator(model, w, k, gw)
        x = -mp.det(m)
        z = mp.sqrt(x)
        sigma = abs(z.real)
        ch = (mp.exp(z-sigma)+mp.exp(-z-sigma))/2
        row = (ch*row+_phi(x, sigma)[0]*m[1, :].T).apply(mp.re)
    if not mp.norm(row):
        raise ArithmeticError("Unresolved water row")
    return mp.fdot(row, pair)/(mp.norm(row)*mp.norm(pair))
