"""Independent checks before enabling any solid VTI Cowling implementation."""
from dataclasses import replace
import json
import math
from pathlib import Path

from mpmath import mp
import pytest
from numpy import nextafter

from solid_cowling_modes import CRUST, G
from solid_cowling_reference import Model, mode
from vti_cowling_cases import cases, material, reference
from vti_cowling_reference import (Solid, basis, coefficients, forced, generator,
                                   forced_moments, match, qr, solve, spectrum)


@pytest.fixture(autouse=True)
def precision():
    with mp.workdps(75):
        yield


def test_stability_and_singular_inverse():
    p = Solid(8., 4., 0., 4., 1., 2.)
    assert p.eta() is None and replace(p, F=1.).eta() is None
    for eta in (-1., 0., 2.):
        # This binary64 Vph squares to exactly 98, twice Vsv squared.
        singular = Solid.velocity(1., 9.899494936611665, 10., 1., 7., eta)
        assert singular.A == 2*singular.L and singular.F == 0
        assert singular.eta() == eta
        q = Solid.velocity(1., 2., 3., 1., 1., eta)
        assert q.eta() == eta and q.F == 2*eta
        with pytest.raises(ValueError, match="Inconsistent"):
            replace(q, F=q.F+.5).eta()
    for a in (nextafter(8., 0.), nextafter(8., 9.)):
        assert replace(p, A=a, F=1.).eta() == mp.mpf(1)/(a-8)
    stable = Solid(5., 4., 4., 1., nextafter(1., 0.), 1.)
    stable.stiffness()
    for bad in (replace(stable, N=1.), replace(stable, N=nextafter(1., 2.)),
                replace(stable, L=0.), replace(stable, L=1.e-12),
                replace(stable, rho=math.inf), replace(stable, F=math.nan)):
        with pytest.raises(ValueError):
            bad.stiffness()


@pytest.mark.parametrize("f,kind", [(-4.5, "real"), (-4., "real"), (-3., "real"),
                                    (-2., "repeated"), (0., "conjugate")])
def test_decay_projector(f, kind):
    p = Solid(7, 4, f, 4, 1, 3)
    assert spectrum(p, 1, 1, 0) == kind
    q, _ = qr(basis(p, 1, 1, 0))
    g = generator(p, 1, 1, 0)
    d = q.T*g*q
    assert mp.norm(g*q-q*d) < mp.mpf("1e-35")
    assert abs(mp.det(d)-mp.mpf(".5")) < mp.mpf("1e-35")
    assert abs(d[0, 0]+d[1, 1]-mp.sqrt(36-(f+4)**2)/4) < mp.mpf("1e-35")
    if kind == "repeated":
        assert mp.norm(d-mp.eye(2)/mp.sqrt(2)) > 0.1


def test_two_independent_repeated_modes():
    p = Solid(3, 8, -4, 4, .5, 2)
    q = basis(p, 1, 1, 0)
    assert mp.norm(generator(p, 1, 1, 0)*q-q/2) < mp.mpf("1e-35")


def test_adjacent_boundaries_and_empty_domain():
    p = Solid(7, 4, 2, 4, 1, 3)
    assert [spectrum(replace(p, F=x), 1, 1, 0)
            for x in (nextafter(2., 1.), 2., nextafter(2., 3.))] == [
                "conjugate", "imaginary", "imaginary"]
    assert [spectrum(replace(p, F=x), 1, 1, 0)
            for x in (nextafter(-2., -3.), -2., nextafter(-2., 0.))] == [
                "real", "repeated", "conjugate"]
    s = replace(p, F=-3.)
    k, g = 3/256, 1/128
    assert [spectrum(s, k, k, x)
            for x in (nextafter(g, 0.), g, nextafter(g, 1.))] == [
                "real", "zero", "mixed"]
    for args in [(p, 1, 1, 0), (s, k, k, g), (s, 0, 1/256, g),
                 (replace(p, F=4), 0, 3/512, 5/512)]:
        with pytest.raises(ValueError, match="Untrapped"):
            basis(*args)


def test_pressure_node_and_rank():
    b = mp.eye(2)
    q = mp.matrix([[1, 0], [0, 0], [0, 0], [0, 1]])
    assert mp.det(match(q, b)) == 0
    assert (q*coefficients(q, b))[0] == 1
    q[3, 1] = 0
    with pytest.raises(ArithmeticError, match="Nonunique"):
        coefficients(q, b)
    q[1, 1] = 1
    assert (q*coefficients(q, b))[0] == 1
    with pytest.raises(ArithmeticError, match="shear"):
        coefficients(mp.matrix([[1, 0], [0, 2], [0, 0], [1, 0]]), b)


def test_thick_extension():
    p = Solid(7, 4, -2, 4, 1, 3)
    a = Model((), p)
    b = Model(((p, 1000),), p)
    assert mp.norm(forced(a, 1, 1, 0)-forced(b, 1, 1, 0)) < mp.mpf("1e-11")


ROOTS = json.loads((Path(__file__).parents[1]/"fixtures"/"vti_cowling_roots.json").read_text())


@pytest.mark.parametrize("case", list(cases()), ids=lambda case: case[0])
def test_frozen_reference(case):
    values = reference(case, 75, 40)
    for key, target in ROOTS[case[0]].items():
        assert abs(values[key]/target-1) < mp.mpf("1e-11"), key
    if case[0] == "crust_iso":
        c = mode(Model((CRUST,)), mp.pi/50, 4.05, G, G)
        assert abs(values["c"]/c-1) < mp.mpf("1e-11")
    if case[0] == "stack":
        w = 2*mp.pi/case[2]
        moments = forced_moments(case[1], w, w/values["c"], case[3])
        assert abs(moments[3]*values["t"]**2/values["wr"]-1) < mp.mpf("1e-11")


def test_null_direction_and_signed_pair():
    assert ROOTS["crust_N"] == ROOTS["crust_iso"]
    assert ROOTS["lower"]["c"] < ROOTS["upper"]["c"]
    assert ROOTS["lower"]["u"] < 0 < ROOTS["upper"]["u"]


@pytest.mark.parametrize("period,digits,x,expected", [
    (10, 160, -240, "-240.154286912128475634334"),
    (5, 500, -965, "-964.776457070633784427369"),
])
def test_deep_coordinate(period, digits, x, expected):
    m = Model((), material((4.5, 8., 3.3), "horizontal"))
    with mp.workdps(digits):
        _, z = solve(m, 2*mp.pi/period, G, G, (x-1, x+1), log_t=True)
        assert abs(z-mp.mpf(expected)) < mp.mpf("1e-14")
