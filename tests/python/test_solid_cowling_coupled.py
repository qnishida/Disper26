"""Independent local branch, fold, growth and gravity perturbation checks."""
from dataclasses import replace
from fractions import Fraction

from mpmath import mp
import numpy as np
import pytest

from solid_cowling_modes import CRUST, G, SEDIMENT, SOFT, STACK, reference
from solid_cowling_reference import (
    Model, decaying_basis, derivatives, energies, fluid_generator, forced, mode,
)

SOFT_MODEL = Model((SOFT,), water_depth=1.)


@pytest.mark.parametrize("layer,gw,seed", [(CRUST, 0., 4.05), (SEDIMENT, G, .1365)])
def test_complete_gravity_increment(layer, gw, seed):
    with mp.workdps(75):
        m = Model((layer,))
        w = 2*mp.pi/100
        c = mode(m, w, seed, 0., gw)
        k = w/c
        u, dc = derivatives(m, w, k, 0., gw)
        i1, _, _, wr, _, tail = energies(m, w, k, 0., gw, parts=True)
        kg = c*c*k*wr/(w*w*u*i1)
        assert abs(kg/dc-1) < 1.e-9
        if layer == CRUST:
            # In this model the omitted tail exceeds the net change.
            assert abs(tail) > abs(wr)
            assert float(1000*G*kg) == pytest.approx(-3.55527537336, rel=1.e-9)
        # One-sided increments at the boundary gs=0. Cancel successive
        # powers of the step by Richardson extrapolation at high precision.
        table = []
        for j in range(5):
            step = mp.mpf(G)/(64*2**j)
            perturbed = mode(m, w, c, step, gw)
            assert abs(perturbed/c-1) < mp.mpf(".001")
            row = [(perturbed-c)/step]
            if j:
                assert abs(row[0]-kg) < abs(table[-1][0]-kg)
            for n in range(1, j+1):
                row.append(row[-1]+(row[-1]-table[-1][n-1])/(2**n-1))
            table.append(row)
        assert abs(table[-1][-1]/kg-1) < 1.e-9


@pytest.mark.parametrize("gs,period,k0", [(0., 466.644090166577, .245691710239714),
                                        (G/100, 461.718551045577, .252188998625933)])
def test_frequency_maximum(gs, period, k0):
    with mp.workdps(75):
        def f(w, k):
            return forced(SOFT_MODEL, w, k, gs, G)[0]

        def fk(w, k):
            return mp.diff(lambda x: f(w, x), k)

        w, k = mp.findroot([f, fk], (2*mp.pi/period, k0), tol=mp.mpf("1e-55"))
        fw = mp.diff(lambda y: f(y, k), w)
        assert abs(2*mp.pi/w/period-1) < 1.e-9 and abs(k/k0-1) < 1.e-9
        assert abs(f(w, k)) < 1.e-9 and abs(fk(w, k)/fw) < 1.e-9
        assert -mp.diff(lambda x: f(w, x), k, 2)/fw < 0
        # Two real branches just below the maximum. The local extremum
        # moves through zero at the fold and loses the pair above it.
        for sign in (-1, 1):
            omega = w*(1+sign*mp.mpf("1.e-5"))
            middle = mp.findroot(lambda x: fk(omega, x), k)
            center = f(omega, middle)
            for side in (-1, 1):
                probe = middle*(1+side*mp.mpf(".01"))
                assert sign*center*f(omega, probe) > 0
                if sign < 0:
                    root = mp.findroot(lambda x: f(omega, x), (middle, probe))
                    u, _ = derivatives(SOFT_MODEL, omega, root, gs, G)
                    assert side*(root-middle) > 0 and side*u < 0


@pytest.mark.parametrize("speed,expected", [(1.5, .00705881223302863),
                                            (mp.inf, .00688038211370161)])
def test_growing_solution_at_fixed_k(speed, expected):
    # This is a separate imaginary-frequency problem with gs=0. A
    # negative real group velocity does not diagnose temporal growth.
    with mp.workdps(75):
        m = replace(SOFT_MODEL, water_speed=speed)
        k = mp.mpf(".70")

        def residual(sigma):
            return forced(m, 1j*sigma, k, 0., G)[0]

        sigma = mp.findroot(residual, (.00685, .0071))
        rates, _ = decaying_basis(m.halfspace, 1j*sigma, k, 0.)
        assert sigma > 0 and abs(sigma/expected-1) < 1.e-9
        assert abs(residual(sigma)) < 1.e-9 and all(mp.re(q) > 0 for q in rates)


@pytest.mark.parametrize("height,period,gs,seeds,maximum", [
    (3., 300., G/100, (.08, .09), .820340384002333),
    (3.575, 100., G, (.131, .134), .007469613295618795),
])
def test_loading_fold_with_solid_gravity(height, period, gs, seeds, maximum):
    with mp.workdps(75):
        m = Model(((*SOFT[:3], height),))
        w = 2*mp.pi/period

        def loading(c):
            k = w/c
            water = mp.expm(m.water_depth*fluid_generator(m, w, k, G))
            r = forced(m, w, k, gs, G)[1]
            return water[1, 1]/(water[1, 0]*r)

        c = mp.findroot(lambda x: mp.diff(loading, x), seeds)
        assert abs(loading(c)/maximum-1) < 1.e-9
        assert mp.diff(loading, c, 2) < 0
        if period == 100.:
            # The rigid-bed fluid response is finite here. The load
            # drops to zero as the solid pressure response diverges.
            assert loading(mp.mpf(".120")) < 0 < loading(mp.mpf(".122")) < maximum


@pytest.mark.parametrize("gs,seed", [(0., .0718), (G/100, .07239), (G, .08725)])
def test_soft_external_loading(gs, seed):
    # Independently sample the path back to zero load on a speed grid.
    # This finite check alone cannot exclude an arbitrarily narrow turn.
    with mp.workdps(75):
        w = 2*mp.pi/500

        def fluid(c):
            b = mp.expm(SOFT_MODEL.water_depth*fluid_generator(SOFT_MODEL, w, w/c, G))
            return b[1, 1]/b[1, 0]

        rigid = mp.findroot(fluid, (.096, .099))
        target = mode(SOFT_MODEL, w, seed, gs, G)
        loads = []
        for j in range(33):
            c = rigid+(target-rigid)*j/32
            r = forced(SOFT_MODEL, w, w/c, gs, G)[1]
            loads.append(fluid(c)/r)
        assert abs(loads[0]) < 1.e-9 and abs(loads[-1]-1) < 1.e-9
        assert all(left < right for left, right in zip(loads, loads[1:]))


def test_deep_external_coordinate():
    # About 419 decimal places are needed to resolve the velocity gap.
    with mp.workdps(500):
        m = Model(())
        w = 2*mp.pi/5
        critical = mp.mpf(G)/w

        def f(x):
            c = critical/mp.sqrt(1+mp.exp(x))
            b = mp.expm(m.water_depth*fluid_generator(m, w, w/c, G))
            r = forced(m, w, w/c, G, G)[1]
            return b[1, 1]/b[1, 0]-r

        x = mp.findroot(f, (-965, -964), tol=mp.mpf("1e-95"))
        assert abs(x+mp.mpf("964.776457051411")) < 1.e-10
        assert float(mp.exp(x)) == 0. and float(critical/mp.sqrt(1+mp.exp(x))) == float(critical)
        assert f(x-mp.mpf("1.e-5")) > 0 > f(x+mp.mpf("1.e-5"))


def test_narrow_loading_reversal():
    with mp.workdps(75):
        m = replace(SOFT_MODEL, water_depth=2.5)
        w, gs = 2*mp.pi/300, .11*G

        def load(c):
            b = mp.expm(m.water_depth*fluid_generator(m, w, w/c, G))
            return b[1, 1]/(b[1, 0]*forced(m, w, w/c, gs, G)[1])

        for seed, target, sign in [(.050598, .943771432488378, -1),
                                   (.045902, .943676075713578, 1)]:
            c = mp.findroot(lambda x: mp.diff(load, x), seed)
            assert abs(load(c)/target-1) < 1.e-9
            assert sign*mp.diff(load, c, 2) > 0
        assert mp.diff(load, mp.mpf(".048")) > 0
        c = mode(m, w, .02612, gs, G)
        assert abs(c/.026120459243055-1) < 1.e-9
        assert abs(load(c)-1) < 1.e-9


def test_close_root_pair():
    with mp.workdps(75):
        w = 2*mp.pi/mp.mpf("466.65")
        for seed, sign in [(.0132131163621474, 1), (.0545638941319905, -1),
                           (.0550419826147889, 1)]:
            c = mode(SOFT_MODEL, w, seed, 0., G)
            u, _ = derivatives(SOFT_MODEL, w, w/c, 0., G)
            assert abs(c/seed-1) < 1.e-9 and sign*u > 0


@pytest.mark.parametrize("gs,target,displacement", [
    (0., "-240.154286835224462661", "-1.94957342176e-58"),
    (G, "-240.154286835231756059", "-1.94957083333e-58"),
])
def test_ten_second_displacement(gs, target, displacement):
    # The relative speed gap is 2.52e-105. Recover both endpoints from
    # the full water matrix, independent of the scaled log-coordinate row.
    with mp.workdps(200):
        m = Model(())
        w = 2*mp.pi/10

        def bed(x):
            k = w*w*mp.sqrt(1+mp.exp(x))/G
            b = mp.expm(m.water_depth*fluid_generator(m, w, k, G))
            return b, forced(m, w, k, gs, G)[1]

        def residual(x):
            b, r = bed(x)
            return b[1, 1]/b[1, 0]-r

        x = mp.findroot(residual, (-241, -240), tol=mp.mpf("1e-75"))
        b, r = bed(x)
        pressure = 1/(b[0, 0]*r-b[0, 1])
        assert abs(x-mp.mpf(target)) < 1.e-12
        assert abs(pressure*r/mp.mpf(displacement)-1) < 1.e-9
        assert abs(pressure/b[1, 0]-1) < 1.e-9


@pytest.mark.parametrize("period,x,digits,ratio,pressure", [
    (10, -80, 170, -49.49542769911428, 2.568412892014025e15),
    (5, -800, 520, -49.4994472031012, 1.167681332438026e-140),
])
def test_localized_water_basis(period, x, digits, ratio, pressure):
    # Propagate the free-surface state down, without using a solid model.
    with mp.workdps(digits):
        m = Model(())
        w = 2*mp.pi/period
        k = w*w*mp.sqrt(1+mp.exp(x))/G
        b = mp.expm(-m.water_depth*fluid_generator(m, w, k, G))
        assert abs(-b[1, 0]/pressure-1) < 1.e-9
        assert abs(-b[0, 0]/b[1, 0]/ratio-1) < 1.e-9


@pytest.mark.parametrize("vs,vp,k,gs,product", [
    (3.75, 5., .00123456789, .011111111009999997, 6.4301153618649095e-15),
    (3.75, 5., .003456789, .031111101, 6.057025685992757e-14),
    (3.2, 5.8, .00123456789, .0068241124001720615, 5.397363187370715e-15),
])
def test_rational_cutoff(vs, vp, k, gs, product):
    # Use the binary64 speeds returned by the material, including for
    # the crust, where rounded stiffnesses shift the last trapped value.
    w, k = Fraction(3*k), Fraction(k)
    elastic = ((k*Fraction(vs))**2-w*w)*((k*Fraction(vp))**2-w*w)
    trapped = elastic-(Fraction(gs)*k)**2
    assert trapped > 0 > elastic-(Fraction(float(np.nextafter(gs, 1.)))*k)**2
    assert abs(float(trapped)**.5/(vs*vp)/product-1) < 1.e-12


@pytest.mark.parametrize("m,gs,target", [
    (Model(STACK), 0., .13655840710128953),
    (Model(STACK), G, .1365846737388772),
    (Model((), halfspace=(.145, .145*8/4.5, 3.3)), 0., .14384549566693655),
])
def test_stack_loading(m, gs, target):
    with mp.workdps(75):
        w = 2*mp.pi/100

        def fluid(c):
            b = mp.expm(m.water_depth*fluid_generator(m, w, w/c, G))
            return b[1, 1]/b[1, 0]

        rigid = mp.findroot(fluid, (.13, .14))
        c = mode(m, w, target, gs, G)
        assert abs(c/target-1) < 1.e-9
        assert (c < rigid) == bool(m.layers)
        loads = []
        for j in range(33):
            v = rigid+(c-rigid)*j/32
            loads.append(fluid(v)/forced(m, w, w/v, gs, G)[1])
        assert abs(loads[0]) < 1.e-9 and abs(loads[-1]-1) < 1.e-9
        assert all(a < b for a, b in zip(loads, loads[1:]))
        if m.layers:
            values = reference(m, 100., gs, G, .137)
            refined = energies(m, w, w/c, gs, G, parts=True, order=80)
            for a, b in zip((*values[4:8], values[9]), (*refined[:4], refined[5])):
                assert abs(a/b-1) < 1.e-9


@pytest.mark.parametrize("omega,k,gs,product,ww", [
    (.006188654745654536, .002523715335476118, .031199098790140153,
     5.151715729685949e-10, 267062.97150823232),
    (.014321802925303452, .003851935118476055, .006287178184549805,
     1.5687766605852208e-10, 2416559.0101043222),
])
def test_cutoff_tail(omega, k, gs, product, ww):
    # Both meshes use the same tail. Check it separately by summing
    # decaying mode products with (w,r)=(1,1/2) at the interface.
    with mp.workdps(75):
        q, v = decaying_basis((3.75, 5., 1.), mp.mpf(omega), mp.mpf(k), gs)
        coeff = mp.lu_solve(mp.matrix([list(v[0, :]), list(v[2, :])]), mp.matrix([1, .5]))
        a = [v[0, j]*coeff[j] for j in range(2)]
        moment = sum(a[i]*a[j]/(q[i]+q[j]) for i in range(2) for j in range(2))
        assert abs(moment/ww-1) < 1.e-9
        assert abs(q[0]*q[1]/product-1) < 1.e-9
