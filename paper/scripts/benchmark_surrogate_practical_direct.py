#!/usr/bin/env python3
"""Benchmark the Section 7 direct dispersion calculations at practical tolerances.

The PREM models extend to a spherical depth of 2371 km (2965.46 km after
Earth flattening). The C++ curve API computes the fundamental mode and first
overtone for Rayleigh (p=0) and Love (p=3) waves at 10 frequencies from
0.0075 to 0.0300 Hz. The benchmark uses relative tolerances of 1e-5 and 1e-4
with a 1e-12 reference and compares verification modes using one or eight workers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import numpy as np

PUBLIC_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PUBLIC_ROOT), str(PUBLIC_ROOT / "inversion")]

import disper26 as api
from disper26_inv.long_period_taylor import PRIMARY_FREQUENCY_HZ, PRIMARY_TARGETS
from disper26_inv.long_period_taylor_manifest import LongPeriodTaylorPriorManifest
from disper26_inv.prem import load_prem_flat
from disper26_inv.priors import PriorCovariance
from disper26_inv.shallow import shallow_basis

EXPONENTS = {"rayleigh": 2.0, "love": 5.0}
PERIODS = [1.0 / float(f) for f in PRIMARY_FREQUENCY_HZ]
# Monotonic decreasing-period (or increasing-period) order for C++ curve tracking.
# PRIMARY_FREQUENCY_HZ is increasing (0.0075 -> 0.0300 Hz), so PERIODS is decreasing (133.3 -> 33.3 s).


def build_api_grid_model(inv_model) -> api.Model:
    """Convert an inversion ForwardModel (stiffness GRID) to disper26.Model."""
    mats = []
    for i in range(inv_model.n_nodes):
        mats.append(
            api.create_velocity_vti_parameters(
                float(inv_model.rho[i]),
                float(inv_model.vph[i]),
                float(inv_model.vpv[i]),
                float(inv_model.vsh[i]),
                float(inv_model.vsv[i]),
                float(inv_model.eta[i]),
            )
        )
    return api.create_grid_model(
        [float(d) for d in inv_model.depths], mats, interpolation="stiffness"
    )


def load_models(cohort_path: Path, n_models: int = 8):
    """Build reference and perturbed Section 7 models for Rayleigh (p=0) and Love (p=3)."""
    with np.load(cohort_path, allow_pickle=False) as src:
        mask = src["target_maximum_anomaly"] <= 0.08 + 2e-12
        delta_m = src["delta_m"][mask][:n_models]

    models = {}
    ref_models = {}
    for wave in ("rayleigh", "love"):
        ref = load_prem_flat(
            max_depth_km=2400.0,
            max_spacing_km=15.0,
            density_exponent=EXPONENTS[wave],
        )
        basis = shallow_basis(ref)
        ref_models[wave] = build_api_grid_model(ref)
        models[wave] = [build_api_grid_model(basis.m_to_forward_model(dm)) for dm in delta_m]
    return ref_models, models, delta_m


def make_options(tolerance: float, max_steps: int, mode_policy: str, c_guess: float | None = None):
    if mode_policy == "verified":
        return api.Options(
            max_steps=max_steps,
            tolerance=tolerance,
            method="mode_order",
            predictor="auto",
        )
    if mode_policy == "continuation_recover":
        return api.Options(
            max_steps=max_steps,
            tolerance=tolerance,
            method="continuation_recover",
            predictor="auto",
        )
    if mode_policy == "continuation_unchecked":
        opts = api.Options(
            max_steps=max_steps,
            tolerance=tolerance,
            method="continuation",
            predictor="auto",
        )
        if c_guess is not None:
            opts.c_guess = float(c_guess)
        return opts
    raise ValueError(f"Unknown mode_policy: {mode_policy}")


def eval_curve(model: api.Model, wave: str, mode: int, opts: api.Options, ctx: api.DispersionContext):
    res = api.compute_dispersion_curve(
        model,
        periods=PERIODS,
        wave=wave.capitalize(),
        mode=mode,
        outputs=("phase_velocity",),
        options=opts,
        context=ctx,
    )
    vals = np.array([s.phase_velocity for s in res.solutions], dtype=float)
    levels = [s.diagnostics.accepted_level for s in res.solutions]
    mc_evals = sum(s.diagnostics.mode_count_evaluations for s in res.solutions)
    return vals, levels, mc_evals


def time_fn(fn, repeats: int = 5):
    fn()  # warmup
    samples = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        samples.append(time.perf_counter() - t0)
    return {
        "minimum_seconds": min(samples),
        "median_seconds": statistics.median(samples),
        "samples_seconds": samples,
    }, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PUBLIC_ROOT / "paper/results/surrogate_practical_benchmark",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--batch-size", type=int, choices=(8,), default=8,
        help="Use eight models to match the recorded surrogate batch timings.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cohort_path = PUBLIC_ROOT / "paper/data/plan_l_v2/development/split_rayleigh.npz"
    ref_models, batch_models, _ = load_models(cohort_path, n_models=args.batch_size)

    # First compute tight verified 1e-12 reference curves on model 0 and batch to check accuracy.
    ctx_ref = api.create_dispersion_context()
    ref_curves = {}
    ref_c0_first = {}
    for wave, mode in PRIMARY_TARGETS:
        opts_ref = api.Options(max_steps=6, tolerance=1e-12, method="standard", verify_mode=True)
        # Reference model first period c_guess for unchecked continuation
        ref_vals, _, _ = eval_curve(ref_models[wave], wave, mode, opts_ref, ctx_ref)
        ref_c0_first[(wave, mode)] = float(ref_vals[0])
        batch_ref = [eval_curve(m, wave, mode, opts_ref, ctx_ref)[0] for m in batch_models[wave]]
        ref_curves[(wave, mode)] = np.stack(batch_ref, axis=0)

    configs = [
        ("level1_1e-5_verified", 1e-5, 1, "verified"),
        ("level1_1e-5_init_recover", 1e-5, 1, "continuation_recover"),
        ("level1_1e-5_unchecked", 1e-5, 1, "continuation_unchecked"),
        ("level0_1e-4_verified", 1e-4, 0, "verified"),
        ("level0_1e-4_init_recover", 1e-4, 0, "continuation_recover"),
        ("level0_1e-4_unchecked", 1e-4, 0, "continuation_unchecked"),
    ]

    # Measure pure-NumPy quadratic form cost (10 frequencies, 18 parameters) to separate
    # arithmetic cost from Python wrapper overhead (~321-409 us in Section 7.2).
    rng = np.random.default_rng(0)
    g_arr = rng.standard_normal((10, 18))
    H_arr = rng.standard_normal((10, 18, 18))
    dm1 = rng.standard_normal(18)
    dm8 = rng.standard_normal((8, 18))
    def numpy_scalar():
        return 1.0 + g_arr @ dm1 + 0.5 * np.einsum("i,fij,j->f", dm1, H_arr, dm1)
    def numpy_batch8():
        return 1.0 + dm8 @ g_arr.T + 0.5 * np.einsum("bi,fij,bj->bf", dm8, H_arr, dm8)
    numpy_scalar(); numpy_batch8()
    t0 = time.perf_counter()
    for _ in range(2000): numpy_scalar()
    numpy_scalar_us = (time.perf_counter() - t0) / 2000 * 1e6
    t0 = time.perf_counter()
    for _ in range(2000): numpy_batch8()
    numpy_batch8_us = (time.perf_counter() - t0) / 2000 * 1e6
    print(f"pure_numpy_taylor: scalar={numpy_scalar_us:.2f} us, batch8={numpy_batch8_us:.2f} us", flush=True)

    # Reference recorded surrogate & build metrics from Section 7 (plan_l_eft_p0_p3):
    surrogate_scalar_ms = {
        ("rayleigh", 0): 0.3214289899915457,
        ("rayleigh", 1): 0.327839981764555,
        ("love", 0): 0.39032893255352974,
        ("love", 1): 0.4088887944817543,
    }
    surrogate_batch8_ms = {
        ("rayleigh", 0): 1.7039449885487556,
        ("rayleigh", 1): 1.6857229638844728,
        ("love", 0): 1.775162061676383,
        ("love", 1): 1.8163318745791912,
    }
    build_8proc_s = 92.74908282607794
    surrogate_total_scalar_s = sum(surrogate_scalar_ms.values()) * 1e-3
    surrogate_total_batch8_s = sum(surrogate_batch8_ms.values()) * 1e-3

    results = {}
    for label, tol, max_steps, policy in configs:
        ctx = api.create_dispersion_context()
        per_curve = {}
        scalar_total_min = 0.0
        scalar_total_med = 0.0
        max_rel_err_all = 0.0

        for wave, mode in PRIMARY_TARGETS:
            c_hint = ref_c0_first[(wave, mode)] if policy == "continuation_unchecked" else None
            opts = make_options(tol, max_steps, policy, c_guess=c_hint)
            t_scalar, (vals0, lvls0, mc0) = time_fn(
                lambda m=batch_models[wave][0], w=wave, md=mode, o=opts: eval_curve(m, w, md, o, ctx),
                repeats=args.repeats,
            )
            # Check accuracy across all 8 models in batch
            batch_vals = []
            for m in batch_models[wave]:
                v, _, _ = eval_curve(m, wave, mode, opts, ctx)
                batch_vals.append(v)
            batch_vals = np.stack(batch_vals, axis=0)
            rel_err = float(np.max(np.abs(batch_vals - ref_curves[(wave, mode)]) / ref_curves[(wave, mode)]))
            max_rel_err_all = max(max_rel_err_all, rel_err)

            key = f"{wave}{mode}"
            surr_s = surrogate_scalar_ms[(wave, mode)] * 1e-3
            per_curve[key] = {
                "scalar_min_ms": t_scalar["minimum_seconds"] * 1e3,
                "scalar_median_ms": t_scalar["median_seconds"] * 1e3,
                "accepted_levels_model0": lvls0,
                "mode_count_evals_model0": mc0,
                "max_relative_error_vs_1e-12": rel_err,
                "speedup_vs_surrogate_scalar_min": t_scalar["minimum_seconds"] / surr_s,
                "speedup_vs_surrogate_scalar_median": t_scalar["median_seconds"] / surr_s,
            }
            scalar_total_min += t_scalar["minimum_seconds"]
            scalar_total_med += t_scalar["median_seconds"]

        # Measure 1-worker batch-8 and 8-thread batch-8 (all 4 curves per model, GIL released!)
        def run_batch_1worker():
            c_local = api.create_dispersion_context()
            for idx in range(args.batch_size):
                for wave, mode in PRIMARY_TARGETS:
                    c_hint = ref_c0_first[(wave, mode)] if policy == "continuation_unchecked" else None
                    opts = make_options(tol, max_steps, policy, c_guess=c_hint)
                    eval_curve(batch_models[wave][idx], wave, mode, opts, c_local)

        def run_one_model_thread(idx: int):
            c_local = api.create_dispersion_context()
            for wave, mode in PRIMARY_TARGETS:
                c_hint = ref_c0_first[(wave, mode)] if policy == "continuation_unchecked" else None
                opts = make_options(tol, max_steps, policy, c_guess=c_hint)
                eval_curve(batch_models[wave][idx], wave, mode, opts, c_local)

        t_b1, _ = time_fn(run_batch_1worker, repeats=args.repeats)
        with ThreadPoolExecutor(max_workers=8) as pool:
            t_b8, _ = time_fn(
                lambda: list(pool.map(run_one_model_thread, range(args.batch_size))),
                repeats=args.repeats,
            )

        per_model_1w_min = t_b1["minimum_seconds"] / args.batch_size
        per_model_1w_med = t_b1["median_seconds"] / args.batch_size
        per_model_8w_min = t_b8["minimum_seconds"] / args.batch_size
        per_model_8w_med = t_b8["median_seconds"] / args.batch_size

        # Same-resource break-even: 8-worker build (92.75 s) vs 8-worker direct per-model time
        breakeven_8w_min = build_8proc_s / max(1e-12, per_model_8w_min - surrogate_total_batch8_s / args.batch_size)
        breakeven_8w_med = build_8proc_s / max(1e-12, per_model_8w_med - surrogate_total_batch8_s / args.batch_size)
        # Equivalent 1-worker CPU-time break-even: (8 * 92.75 s) / (1-worker direct time)
        breakeven_cpu_min = (8.0 * build_8proc_s) / max(1e-12, per_model_1w_min - surrogate_total_scalar_s)

        results[label] = {
            "tolerance": tol,
            "max_steps": max_steps,
            "mode_policy": policy,
            "max_relative_error_vs_1e-12": max_rel_err_all,
            "curves": per_curve,
            "all4_scalar_min_ms": scalar_total_min * 1e3,
            "all4_scalar_median_ms": scalar_total_med * 1e3,
            "batch8_1worker_min_ms": t_b1["minimum_seconds"] * 1e3,
            "batch8_1worker_median_ms": t_b1["median_seconds"] * 1e3,
            "batch8_8threads_min_ms": t_b8["minimum_seconds"] * 1e3,
            "batch8_8threads_median_ms": t_b8["median_seconds"] * 1e3,
            "per_model_8threads_min_ms": per_model_8w_min * 1e3,
            "per_model_8threads_median_ms": per_model_8w_med * 1e3,
            "parallel_speedup_8threads_vs_1worker": t_b1["median_seconds"] / t_b8["median_seconds"],
            "batch8_speedup_vs_surrogate_1worker_min": t_b1["minimum_seconds"] / surrogate_total_batch8_s,
            "batch8_speedup_vs_surrogate_8threads_min": t_b8["minimum_seconds"] / surrogate_total_batch8_s,
            "breakeven_models_same_resource_8workers_min": breakeven_8w_min,
            "breakeven_models_same_resource_8workers_median": breakeven_8w_med,
            "breakeven_models_cpu_time_min": breakeven_cpu_min,
        }
        print(
            f"{label}: all4_1w={scalar_total_min*1e3:.2f}ms "
            f"all4_8t_per_model={per_model_8w_min*1e3:.2f}ms "
            f"max_rel_err={max_rel_err_all:.2e} "
            f"breakeven(8w)={breakeven_8w_min:.0f}",
            flush=True,
        )

    report = {
        "role": "Section 7.2 practical-tolerance direct C++ curve API benchmark",
        "model": ("PREM to a spherical depth of 2371 km (2965.46 km after Earth flattening), "
                  "Rayleigh p=0, Love p=3, 10 frequencies 0.0075-0.0300 Hz, modes 0 & 1"),
        "frequencies_hz": list(PRIMARY_FREQUENCY_HZ),
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "reference_timing_report": "plan_l_eft_p0_p3/plan_l_v2_benchmark_report.json",
        "reference_timing_report_sha256": "29a360e82ef3a04ba18521d0618d7fa9efb801ca2959c7dd171112cdc79ec420",
        "reference_surrogate_build_8proc_seconds": build_8proc_s,
        "reference_surrogate_scalar_ms": {f"{w}{m}": v for (w, m), v in surrogate_scalar_ms.items()},
        "reference_surrogate_batch8_ms": {f"{w}{m}": v for (w, m), v in surrogate_batch8_ms.items()},
        "pure_numpy_taylor_scalar_us": numpy_scalar_us,
        "pure_numpy_taylor_batch8_us": numpy_batch8_us,
        "legacy_1e-9_same_resource_8proc_breakeven": build_8proc_s / ((1.887219 + 2.011339 + 0.426466 + 0.516151) / 8.0),
        "configs": results,
    }
    out_file = out_dir / "benchmark_results.json"
    out_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
