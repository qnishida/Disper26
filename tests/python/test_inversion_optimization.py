"""Branch, projection and worker-lifetime checks for public inversion."""
from pathlib import Path
import sys

import numpy as np
import pytest

import disper26py as raw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inversion"))
from disper26_inv.data import DatasetSpec, Datum
from disper26_inv.depth_hessian import depth_backend_config, make_depth_backend
from disper26_inv.derivatives import basis_node_jacobian
from disper26_inv.engine import BranchError, ForwardEngine
from disper26_inv.landing import LMOptimizer
from disper26_inv.model import ForwardGridModel, GridRefinementPolicy, InterfaceShiftBasis, InversionBasis
from disper26_inv.pipeline import run_phase1
from disper26_inv.priors import PriorCovariance


def problem(geometry="flat"):
    vs = [3., 3.55, 4.04, 4.25, 4.55]
    vp = [5.4, 6.3, 7.2, 7.6, 8.22]
    model = ForwardGridModel(
        [0., 18., 18., 43., 43.], [2.55, 2.75, 3.05, 3.18, 3.35],
        vp, vp, vs, vs, np.ones(5), [False, True, False, True, False],
        refinement_policy=GridRefinementPolicy(geometry),
    )
    basis = InterfaceShiftBasis(InversionBasis(model, [0., 43.], ("vsv", "vsh")), 1)
    data = DatasetSpec([Datum("Love", 0, 22.), Datum("Rayleigh", 0, 26.), Datum("Love", 0, 26.)])
    return model, basis, data


def optimizer(basis, data, processes=1, **kwargs):
    return LMOptimizer(
        ForwardEngine(**kwargs), basis, data, [3.8, 3.7, 3.85], np.full(len(data), .05),
        PriorCovariance(basis), processes=processes, engine_kwargs=kwargs, max_iter=3,
    )


@pytest.mark.parametrize("steps", [0, 4])
def test_landing_matches_propagation_ad_on_accepted_prefix(monkeypatch, steps):
    _, basis, data = problem()
    # A level-zero-only solve must confirm the mode on its own coarse mesh.
    options = dict(max_steps=steps, scan_level=min(steps, 1))
    lm = optimizer(basis, data, **options)
    dm = np.array([.002, -.001, .003, .001, .25])
    model = basis.m_to_forward_model(dm)
    reference = ForwardEngine(**options)
    expected = []
    for datum in data.data:
        sol, kernels = reference.phase_velocity_with_kernels(model, datum)
        expected.append(lm._depth_backend.gradient_row(model, kernels, sol))

    def unexpected(*args, **kwargs):
        pytest.fail("an eligible flat trace should not require propagation AD")

    monkeypatch.setattr(lm.engine, "_kernels_at_solution", unexpected)
    c, jac, failures = lm._predict(dm, None, True)
    assert not failures
    np.testing.assert_allclose(jac, expected, rtol=1e-8, atol=1e-10)
    assert lm.engine.counters["kernels"] == len(data)
    monkeypatch.setattr(lm.engine, "_landing_gradient", unexpected)
    _, row, failures = lm._predict(dm, c, False)
    assert row is None and not failures
    assert lm.engine.counters["kernels"] == len(data)


def test_guarded_and_spherical_models_retain_ad():
    model, basis, data = problem("spherical_ba97")
    lm = optimizer(basis, data, max_steps=2)
    expected = []
    for datum in data.data:
        solution, kernels = lm.engine.phase_velocity_with_kernels(model, datum)
        expected.append(lm._depth_backend.gradient_row(model, kernels, solution))
    _, jac, failures = lm._predict(np.zeros(basis.n_params), None, True)
    assert not failures
    np.testing.assert_array_equal(jac, expected)

    # Buried propagation, plus thick segments relative to the wavelength.
    vs = [5., 5., 2., 2., 3.5, 3.5, 4.5]
    vp = [9., 9., 3.8, 3.8, 6.2, 6.2, 8.]
    model = ForwardGridModel(
        [0., 3., 3., 18., 18., 38., 38.], [3.5, 3.5, 2.3, 2.3, 2.7, 2.7, 3.3],
        vp, vp, vs, vs, np.ones(7), [False, True, False, True, False, True, False],
    )
    datum = Datum("Rayleigh", 2, 1.5)
    engine = ForwardEngine(max_steps=2)
    solution = engine.phase_velocity(model, datum, minimum_trace_level=2)
    assert engine._landing_gradient(model, datum, solution) is None
    basis = InterfaceShiftBasis(InversionBasis(model, [0., 38.], ("vsv",)), 1)
    backend = make_depth_backend(engine, depth_backend_config(basis), basis=basis)
    ref = backend.interface_hessian_row(model, datum, solution.c, solution)
    candidate = backend.interface_hessian_row(
        model, datum, solution.c, solution, material_basis=basis_node_jacobian(model, basis)
    )
    assert ref.valid and candidate.valid
    np.testing.assert_array_equal(candidate.column, ref.column)


@pytest.mark.parametrize("pair", [1, 3])
@pytest.mark.parametrize("wave", ["Rayleigh", "Love"])
def test_projected_depth_row_matches_full_pullback(pair, wave, monkeypatch):
    model, _, _ = problem()
    # 18 material directions plus the interface. The last block is partial.
    basis = InterfaceShiftBasis(InversionBasis(model, [0., 20., 43.]), pair)
    datum = Datum(wave, 0, 26.)
    engine = ForwardEngine(max_steps=3)
    backend = make_depth_backend(engine, depth_backend_config(basis), basis=basis)
    solution = engine.phase_velocity(model, datum)
    ref = backend.interface_hessian_row(model, datum, solution.c, solution)
    assert ref.valid
    monkeypatch.setattr(raw, "compute_interface_hessian_row_variational_ad_grid_extrapolated",
                        lambda *a, **kw: pytest.fail("unexpected full row"))
    candidate = backend.interface_hessian_row(
        model, datum, solution.c, solution, material_basis=basis_node_jacobian(model, basis)
    )
    assert candidate.valid
    np.testing.assert_allclose(candidate.column, ref.column, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("wave", ["Rayleigh", "Love"])
def test_depth_row_material_and_depth_directions(wave):
    model, basis, _ = problem()
    engine = ForwardEngine(max_steps=4)
    backend = make_depth_backend(engine, depth_backend_config(basis), basis=basis)
    datum = Datum(wave, 0, 26.)
    sol = engine.phase_velocity(model, datum)
    row = backend.interface_hessian_row(
        model, datum, sol.c, sol, material_basis=basis_node_jacobian(model, basis)
    )
    assert row.valid

    def depth_derivative(dm):
        varied = basis.m_to_forward_model(dm)
        s, kernels = engine.phase_velocity_with_kernels(varied, datum, c_hint=sol.c)
        assert s.level == sol.level and s.confirmation["accepted"]
        return backend.gradient_row(varied, kernels, s)[-1]

    for step in (1e-4, 5e-5):
        fd = np.array([(depth_derivative(v) - depth_derivative(-v)) / (2 * step)
                       for v in step * np.eye(basis.n_params)])
        assert np.linalg.norm(row.column - fd) / np.linalg.norm(fd) < 5e-3


def test_phase1_one_solve_per_datum_and_order(monkeypatch, tmp_path):
    model, basis, data = problem()
    calls = []
    original = ForwardEngine.phase_velocity

    def record(self, model, datum, **kwargs):
        solution = original(self, model, datum, **kwargs)
        calls.append((datum, solution))
        return solution

    monkeypatch.setattr(ForwardEngine, "phase_velocity", record)
    kwargs = dict(engine_kwargs=dict(max_steps=2, hessian_max_levels=4), ad_kernel_every=2)
    result = run_phase1(model, basis, data, cache_dir=tmp_path, **kwargs)
    assert [d for d, _ in calls] == [data.data[2], data.data[0], data.data[1]]
    for datum, sol in calls:
        assert len(sol.romberg_roots) == 5 and sol.level <= 2
        assert sol.confirmation["accepted"]
        assert result.c0[data.data.index(datum)] == sol.c
    assert np.isnan(result.consistency).tolist() == [False, True, False]
    parallel = run_phase1(model, basis, data, processes=2, **kwargs)
    for key in ("c0", "J", "H", "consistency"):
        np.testing.assert_array_equal(getattr(parallel, key), getattr(result, key))
    assert parallel.meta["root_trace"] == result.meta["root_trace"]
    run_phase1(model, basis, data, cache_dir=tmp_path, **kwargs)
    assert len(calls) == len(data)
    model.vsh[0] += .01
    run_phase1(model, basis, data, cache_dir=tmp_path, **kwargs)
    assert len(calls) == 2 * len(data)
    kwargs["engine_kwargs"]["root_tolerance"] = 1e-12
    run_phase1(model, basis, data, cache_dir=tmp_path, **kwargs)
    assert len(calls) == 3 * len(data)


def test_one_pool_per_landing_and_release_on_failure(monkeypatch):
    _, basis, data = problem()
    x = np.zeros(basis.n_params)
    serial = optimizer(basis, data, max_steps=3).run(x)
    lm = optimizer(basis, data, processes=2, max_steps=3)
    pools = []
    new_pool = lm._new_pool

    def record_pool():
        pool = new_pool()
        pools.append(pool)
        return pool

    monkeypatch.setattr(lm, "_new_pool", record_pool)
    parallel = lm.run(x)
    assert len(pools) == 1 and lm._pool is None
    assert serial.history and serial.history == parallel.history
    assert (serial.termination_reason, serial.mode_failures, serial.misfit) == (
        parallel.termination_reason, parallel.mode_failures, parallel.misfit)
    for key in ("c_pred", "dm", "J"):
        np.testing.assert_array_equal(getattr(serial, key), getattr(parallel, key))

    def lost(*args, **kwargs):
        raise BranchError("lost branch")

    monkeypatch.setattr(ForwardEngine, "phase_velocity", lost)
    with pytest.raises(BranchError, match="seed point infeasible.*L0_22s.*R0_26s"):
        lm.run(x)
    assert len(pools) == 2 and lm._pool is None
    assert all(not worker.is_alive() for pool in pools for worker in pool._pool)
