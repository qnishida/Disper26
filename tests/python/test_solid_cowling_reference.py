"""Independent checks of flat isotropic P-SV propagation with background gravity."""

from mpmath import mp
import pytest

import disper26 as api
import disper26py as dp

from solid_cowling_reference import (
    Model, decaying_basis, derivatives, energies, fluid_generator, forced, mode,
)


CRUST = Model(((3.2, 5.8, 2.7, 20.),))
SEDIMENT = Model(((.3, 2., 1.9, 3.),))
SOFT = Model(((.05, 1.6, 1.9, 3.),), water_depth=1.)
G = .00980665


@pytest.mark.parametrize("model,period,seed,gs,gw,direction", [
    (CRUST, 100, 4.05, 0, 0, 1),
    (CRUST, 100, 4.05, G, 0, 1),
    (SEDIMENT, 100, .13649, 0, G, 1),
    (SEDIMENT, 100, .13652, G, G, 1),
    (SOFT, 500, .07180, 0, G, 1),
    (SOFT, 500, .03800, 0, G, -1),
    (SOFT, 500, .01251, 0, G, 1),
    (SOFT, 500, .08725, G, G, 1),
])
def test_solid_cowling_energy_and_pressure(model, period, seed, gs, gw, direction):
    with mp.workdps(75):
        omega = 2*mp.pi/period
        c = mode(model, omega, seed, gs, gw)
        k = omega/c
        _, r, _, _ = forced(model, omega, k, gs, gw)
        water = mp.expm(model.water_depth*fluid_generator(model, omega, k, gw))
        u, dc_dg = derivatives(model, omega, k, gs, gw)
        i1, i2, i3, wr = energies(model, omega, k, gs, gw)
        flux_velocity = i3/(c*i1)
        # Check a relative error even for very small solid contributions.
        # Use the same tolerance as the coupled high-precision reference tests.
        assert r < 0 and direction*u > 0
        assert abs(r*water[1, 0]/water[1, 1]-1) < 1.e-9
        assert abs(i2/(omega**2*i1)-1) < 1.e-9
        assert abs(flux_velocity/u-1) < 1.e-9
        kg = c*c*k*wr/(omega**2*flux_velocity*i1)
        assert abs(kg/dc_dg-1) < 1.e-9

        if gs == 0:
            check_elastic_limit(model, period, seed, gw, c, r, u)


def check_elastic_limit(model, period, seed, gw, c, r, u):
    vs, vp, rho, h = model.layers[0]
    if gw:
        iso = dp.create_isotropic_parameters
        ocean = dp.create_fluid_parameters(model.water_speed, model.water_density, gw)
        args = [ocean, iso(vs, vp, rho)], [model.water_depth, h], iso(*model.halfspace)
        omega = float(2*mp.pi/period)
        group = dp.compute_group_velocity_ad(*args, omega, float(c), "Rayleigh")
        assert group == pytest.approx(float(u), rel=1.e-9)
        if model == SOFT:
            roots = dp.search_roots(*args, omega, .01, .08, 300, "Rayleigh")
            assert len(roots) == 3
            root = min(roots, key=lambda v: abs(v-seed))
            assert root == pytest.approx(float(c), rel=1.e-9)
            # Only the upper branch follows the rigid ocean in the three-root case.
            if root != roots[-1]:
                return
        actual = dp.compliance.compute_kernels_variational_layer_cake(
            *args, omega, branch="external_gravity")
        assert actual["phase_velocity"] == pytest.approx(float(c), rel=1.e-9)
        assert actual["dp_ratio"] == pytest.approx(float(r), rel=1.e-9)
    else:
        iso = api.create_isotropic_parameters
        ocean = api.create_fluid_parameters(model.water_speed, model.water_density)
        stack = api.create_layer_cake_model(
            [ocean, iso(vs, vp, rho)], [model.water_depth, h], iso(*model.halfspace))
        actual = api.compute_dispersion(stack, period=period, outputs=("group_velocity",))
        assert actual.phase_velocity == pytest.approx(float(c), rel=1.e-9)
        assert actual.group_velocity == pytest.approx(float(u), rel=1.e-9)


def test_solid_gravity_changes_trapping_below_shear_speed():
    with mp.workdps(50):
        # The static gravity term dominates at long wavelengths.
        omega, k = mp.mpf("0.0004"), mp.mpf("0.0001")
        assert omega/k < CRUST.halfspace[0]
        forced(CRUST, omega, k, 0, G)
        with pytest.raises(ValueError, match="two decaying modes"):
            forced(CRUST, omega, k, G, G)


@pytest.mark.parametrize("digits", [50, 75])
def test_exact_solid_gravity_cutoff(digits):
    with mp.workdps(digits):
        # (Vs^2 - 3^2)(Vp^2 - 3^2) = 81 exactly.
        material = (3.75, 5., 1.)
        k = mp.mpf(2)**-10 + mp.mpf(2)**-35
        gc = 9*k
        ulp = mp.mpf(2)**-59  # Binary64 spacing at gc.
        rates, _ = decaying_basis(material, 3*k, k, gc-ulp)
        assert all(mp.re(q) > 0 for q in rates)
        for gravity in (gc, gc+ulp):
            with pytest.raises(ValueError, match="two decaying modes"):
                decaying_basis(material, 3*k, k, gravity)
        # The growing branch uses a purely imaginary frequency.
        rates, _ = decaying_basis(material, 3j*k, k, gc)
        assert all(mp.re(q) > 0 for q in rates)


def test_reference_mode_requires_sufficient_precision():
    with mp.workdps(15):
        with pytest.raises(ValueError, match="precision"):
            mode(CRUST, 2*mp.pi/100, 4.05, G, 0)
    with mp.workdps(36):
        w = 2*mp.pi/100
        c = mode(CRUST, w, 4.05, G, 0)
        assert abs(forced(CRUST, w, w/c, G, 0)[0]) < 1.e-9


def test_reference_frequency_domain():
    with mp.workdps(50):
        k = mp.mpf("0.125")
        with pytest.raises(ValueError, match="nonzero frequency"):
            forced(CRUST, 0, k, 0, 0)
        with pytest.raises(ValueError, match="real or purely imaginary"):
            decaying_basis(CRUST.halfspace, (1+1j)*k, k, 0)
        with pytest.raises(ValueError, match="two decaying modes"):
            decaying_basis(CRUST.halfspace, CRUST.halfspace[0]*k, k, 0)
