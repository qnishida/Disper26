"""Diagnostic branch only. Compare the buried-waveguide roots across builds."""
import math
import platform
import sys
import warnings

import numpy as np
import pytest

import disper26 as d26
import disper26.lowlevel as low
import disper26py as raw
from test_acoustic_warnings import CASES, reference, stack


def neighbors(center):
    """Walk binary64 values without rounding the increment to decimal."""
    values = [center]
    for _ in range(16):
        values.insert(0, float(np.nextafter(values[0], -np.inf)))
        values.append(float(np.nextafter(values[-1], np.inf)))
    return enumerate(values, -16)


def test_bed_rounding_probe(capsys):
    case = CASES[3]
    period, mode = case[4:6]
    c_ref, u_ref = reference(case)
    args = (*stack(case, low), 2*math.pi/period)
    model = d26.create_layer_cake_model(*stack(case, d26))

    def residual(c):
        return raw.compute_dispersion_value(*args, c, "Rayleigh")

    def counts(c, delta):
        return [low.compute_mode_count(*args, v) for v in (c-delta, c+delta)]

    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        s = d26.compute_dispersion(model, period=period, mode=mode,
                                   outputs=("phase_velocity", "group_velocity", "hv_ratio"))
    diag = s.diagnostics
    c, u = s.phase_velocity, s.group_velocity
    with capsys.disabled():
        print("\nBED platform", platform.machine(), sys.version.split()[0], d26.__version__)
        print("BED reference", c_ref, c_ref.hex(), u_ref, "omega", args[-1].hex())
        print("BED status", diag.status, s.warning_reason, diag.missing_reason,
              "verified", diag.mode_verified, diag.level_mode_verified)
        print("BED warnings", [(w.category.__name__, str(w.message)) for w in emitted])
        print("BED outputs", diag.availability, diag.convergence_by_quantity)
        print("BED solution", c, c.hex(), u, s.hv_ratio, "stored ppm", s.bed_residual_ppm,
              "width", s.root_bracket_width)
        if math.isfinite(c):
            print("BED errors", c-c_ref, (u-u_ref)/u_ref, "signed ppm", residual(c),
                  "saved count", d26.compute_mode_count(s))
            for delta in (1e-8, 1e-11):
                print("BED counts", delta, "reference", counts(c_ref, delta),
                      "returned", counts(c, delta))
        try:
            strict = d26.compute_dispersion(model, period=period, mode=mode,
                                            options=d26.Options(strict=True))
        except d26.Error as error:
            print("BED strict", error.code, str(error))
        else:
            print("BED strict", strict.diagnostics.status, strict.phase_velocity.hex(),
                  residual(strict.phase_velocity))
        print("BED columns: ulp c_hex c signed_ppm count group_speed hv dc relative_du")
        for offset, v in neighbors(c_ref):
            group = low.compute_group_velocity_ad(*args, v, "Rayleigh")
            hv = low.compute_hv_ratio(*args, v, "Rayleigh")
            print("BED row", offset, v.hex(), v, residual(v), low.compute_mode_count(*args, v),
                  group, hv, v-c_ref, (group-u_ref)/u_ref)
        print("BED end", flush=True)

    # Keep the existing independent speed and mode checks for either outcome.
    assert diag.mode_verified and diag.level_mode_verified == [True]
    assert abs(c-c_ref) <= 1e-12
    assert u == pytest.approx(u_ref, rel=1e-9)
    for delta in (1e-8, 1e-11):
        assert counts(c, delta) == [mode, mode+1]
    if diag.status == "ok":
        assert not emitted and not s.warning_reason
        assert abs(residual(c)) <= 0.1
        assert math.isfinite(s.hv_ratio) and diag.availability["hv_ratio"] == "computed"
    else:
        assert diag.status == "warning" and s.warning_reason == "bed_residual_exceeded"
        assert any(issubclass(w.category, d26.ConvergenceWarning) and
                   "bed residual" in str(w.message) for w in emitted)
        assert s.bed_residual_ppm == abs(residual(c)) > 0.1
        assert math.isnan(s.hv_ratio) and diag.availability["hv_ratio"] == "missing"
