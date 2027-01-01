"""Surface-wave dispersion with owned models and reusable mode solutions.

Use km, s, g/cm³, and GPa. The fundamental mode is ``mode=0``. Select a
GRID interpolation explicitly; computing derivatives never changes the model.
The low-level, backwards-compatible functions remain in ``disper26py``.
"""
from __future__ import annotations

from typing import Optional, Sequence, Union
import warnings

import numpy as np
from disper26py import __version__, _api

Material = _api.Material
Geometry = _api.Geometry
EftInfo = _api.EftInfo
Options = _api.Options
DispersionContext = _api.DispersionContext
create_dispersion_context = _api.create_dispersion_context
Model = _api.Model
ModeSolution = _api.ModeSolution
CowlingRayleighResult = _api.CowlingRayleighResult
DispersionCurve = _api.DispersionCurve
Parameter = _api.Parameter
DerivativeResult = _api.DerivativeResult
Diagnostics = _api.Diagnostics
LoveNormalizationDiagnostics = _api.LoveNormalizationDiagnostics
Eigenfunctions = _api.Eigenfunctions
EnergyIntegrals = _api.EnergyIntegrals
FrequencyCurvature = _api.FrequencyCurvature
GravityCorrection = _api.GravityCorrection
GravityPhaseCorrection = _api.GravityPhaseCorrection
Capability = _api.Capability
Error = _api.Error

create_isotropic_parameters = _api.create_isotropic_parameters
create_fluid_parameters = _api.create_fluid_parameters
create_velocity_vti_parameters = _api.create_velocity_vti_parameters


class ConvergenceWarning(RuntimeWarning):
    """A requested quantity was returned with a convergence warning."""


def _checked(result):
    diagnostic = result.diagnostics
    if diagnostic.status == "warning":
        warnings.warn("; ".join(diagnostic.messages) or "Convergence was not reached",
                      ConvergenceWarning, stacklevel=3)
    return result


def _options(options: Optional[Options]) -> Options:
    if options is not None:
        return options
    return Options()


def create_model(depths: Sequence[float], *, kind: str,
                 vs: Optional[Sequence[float]] = None, vp: Optional[Sequence[float]] = None,
                 rho: Optional[Sequence[float]] = None,
                 vph: Optional[Sequence[float]] = None, vpv: Optional[Sequence[float]] = None,
                 vsh: Optional[Sequence[float]] = None, vsv: Optional[Sequence[float]] = None,
                 eta: Optional[Sequence[float]] = None,
                 A: Optional[Sequence[float]] = None, C: Optional[Sequence[float]] = None,
                 F: Optional[Sequence[float]] = None, L: Optional[Sequence[float]] = None,
                 N: Optional[Sequence[float]] = None, interpolation: Optional[str] = None,
                 geometry: Optional[Geometry] = None, name: str = "") -> Model:
    """Copy depth/material arrays into a Layer-cake or GRID model.

    Supply exactly one complete set: vs/vp/rho, vph/vpv/vsh/vsv/eta/rho,
    or A/C/F/L/N/rho. Every array is 1D and matches depths in length.
    Layer-cake depths are strictly increasing layer tops; the last point starts
    the halfspace. GRID duplicate depths specify shallow/deep interface sides.
    GRID requires interpolation='stiffness' or 'velocity'; layer-cake forbids it.
    Use kind="layer_cake" for new code. Legacy kind="pancake" remains accepted
    and retains that spelling in Model.kind, including after transformations.
    Geometry defaults to flat. An unflattened spherical model may serve both
    waves. The solver selects the effective EFT at each solve.
    """
    fields = {}
    for key, value in (("vs", vs), ("vp", vp), ("rho", rho), ("vph", vph),
                       ("vpv", vpv), ("vsh", vsh), ("vsv", vsv), ("eta", eta),
                       ("A", A), ("C", C), ("F", F), ("L", L), ("N", N)):
        if value is not None:
            array = np.asarray(value, dtype=float)
            if array.ndim != 1:
                raise ValueError(f"{key} must be a 1D array")
            fields[key] = array
    depths = np.asarray(depths, dtype=float)
    if depths.ndim != 1:
        raise ValueError("depths must be a 1D array")
    return _api.create_model(depths, kind, fields, interpolation, geometry or Geometry(), name)


def create_layer_cake_model(layers: Sequence[Material], thicknesses: Sequence[float],
                         halfspace: Material, *, geometry: Optional[Geometry] = None,
                         name: str = "") -> Model:
    """Copy finite-layer materials/thicknesses and the explicit halfspace.

    All thicknesses are in km. Changing input lists afterwards does not alter
    the model. Geometry defaults to a flat model.
    """
    return _api.create_layer_cake_model(layers, thicknesses, halfspace,
                                     geometry or Geometry(), name)


def create_pancake_model(layers: Sequence[Material], thicknesses: Sequence[float],
                         halfspace: Material, *, geometry: Optional[Geometry] = None,
                         name: str = "") -> Model:
    """Deprecated alias. Use create_layer_cake_model.

    Retains kind="pancake" for legacy callers.
    Copy finite-layer materials/thicknesses and the explicit halfspace.

    All thicknesses are in km. Changing input lists afterwards does not alter
    the model. Geometry defaults to a flat model.
    """
    return _api.create_pancake_model(layers, thicknesses, halfspace,
                                     geometry or Geometry(), name)


def create_grid_model(depths: Sequence[float], materials: Optional[Sequence[Material]] = None,
                      *, interpolation: str, vs: Optional[Sequence[float]] = None,
                      vp: Optional[Sequence[float]] = None,
                      rho: Optional[Sequence[float]] = None,
                      geometry: Optional[Geometry] = None, name: str = "") -> Model:
    """Copy a GRID model with explicit ``stiffness`` or ``velocity`` interpolation.

    Supply materials, or the three isotropic arrays vs, vp, rho. Duplicate
    depths describe the shallow/deep sides of a discontinuity. The last node
    supplies the halfspace. Input velocities are km/s and density is g/cm³.
    """
    has_isotropic = any(value is not None for value in (vs, vp, rho))
    if materials is not None and has_isotropic:
        raise ValueError("Supply materials or vs/vp/rho, not both")
    if materials is None:
        if not all(value is not None for value in (vs, vp, rho)):
            raise ValueError("Supply materials or all three arrays vs, vp, rho")
        arrays = [np.asarray(value, dtype=float) for value in (vs, vp, rho)]
        if any(a.ndim != 1 or len(a) != len(depths) for a in arrays):
            raise ValueError("vs, vp, and rho must be 1D arrays matching depths")
        return create_model(depths, kind="grid", vs=vs, vp=vp, rho=rho,
                            interpolation=interpolation, geometry=geometry, name=name)
    return _api.create_grid_model(depths, materials, interpolation, geometry or Geometry(), name)


def compute_dispersion(model: Model, *, period: float, wave: str = "Rayleigh",
                        mode: int = 0, outputs: Sequence[str] = ("phase_velocity",),
                        options: Optional[Options] = None,
                        context: Optional[DispersionContext] = None) -> ModeSolution:
    """Solve one mode at a period in seconds.

    With spherical_ba97, the default solid density exponent is 2 for Rayleigh
    and 5 for Love. See solution.eft for the applied exponents. A spherical
    layer-cake model is flattened once per solve without GRID refinement.
    A context reuses scratch capacity across calls.

    Select phase_velocity, group_velocity and/or hv_ratio. The signed H/V
    ratio y3/y1 is negative for retrograde motion with k>0, z upward and
    ux=i*y3*exp(i(kx-omega*t)). Reading a property performs no calculation.

    Check diagnostics.status ("ok", "warning" or "missing") and warning_reason.
    Inspect diagnostics.availability and diagnostics.convergence_by_quantity
    for each output. Unrequested optional values are None. Missing values
    can be NaN.

    With warning_reason="bed_residual_exceeded", the mode index is verified
    but phase and group speed accuracy is uncertain. Requested H/V is missing.
    Group velocity can be NaN. A finite value passed only a stability check
    across the root interval. Eigenfunctions, energy integrals, derivatives
    and gravity corrections reject this solution.

    Options(strict=True) requires convergence for each requested quantity
    and raises an error if the final residual check fails. Group velocity
    and Rayleigh H/V lack independent error estimates, so requesting either
    fails in strict mode for both layer-cake and GRID models.

    Mode verification is separate. Plain unchecked continuation selects
    a nearby root using c_guess. See compute_dispersion_curve for overrides.
    """
    if context is None:
        return _checked(_api.compute_dispersion(model, period, wave, mode, outputs, _options(options)))
    return _checked(_api.compute_dispersion(model, period, wave, mode, outputs, _options(options), context))


def compute_dispersion_cowling_rayleigh(model: Model, *, period: float, reference_mode: int = 0,
                                        gravity: float = 9.80665e-3, region: str = "solid") -> CowlingRayleighResult:
    """Solve for Rayleigh phase and signed group speeds (km/s) at one period (s).

    Supply a gravity-free flat layer-cake model, optionally with a uniform
    ocean. Downward gravity (km/s²) acts on the solids including the halfspace
    ("solid"), water ("fluid") or both ("all"). The wave calculation always
    includes all layers, even where gravity is zero.
    On land "fluid" applies zero gravity and records a diagnostic message.

    Only the gravity-free reference_mode (zero-based) has a verified index.
    A local match does not establish branch continuity across calls.
    If diagnostics.status is "missing", the reference phase speed, both
    direct speeds and the residual are NaN. Inspect diagnostics.missing_reason
    for the cause. The wave may still exist.
    """
    return _checked(_api.compute_dispersion_cowling_rayleigh(
        model, period, reference_mode, gravity, region))


def compute_dispersion_curve(model: Model, *, periods: Sequence[float], wave: str = "Rayleigh",
                              mode: int = 0, outputs: Sequence[str] = ("phase_velocity",),
                              options: Optional[Options] = None,
                              context: Optional[DispersionContext] = None) -> DispersionCurve:
    """Return solutions in input order, including repeated periods.

    A shared context serializes calls. Use one context per worker for parallelism.
    Mode means phase-velocity order, not eigenfunction tracking across periods.
    By default, tracking starts at the longest period. c_range overrides
    c_guess for the initial search.

    The method sets the default frequency of mode index checks. Neither
    c_range nor on_violation changes this frequency.

    - "standard" (default) and "mode_order" check every period at every
      level used. Both reject verify_mode=False.
    - "continuation" skips mode counts by default. Supply c_guess near the
      desired root.
    - "continuation_recover" checks the index at initialization and recovery
      on each level by default.

    For both continuation methods, verify_mode=None or False keeps these
    defaults. verify_mode=True checks every root.

    Use verify or verify_mode, never both. Explicit verify overrides the
    default for all methods. "every" checks all periods, "endpoints" checks
    the ends of each valid segment and "none" skips routine checks.

    Setting verify (even "none") or c_range enables on_violation="fallback"
    by default. This recovery counts modes. Choose "error" to raise
    tracking_violation or "missing" to mark affected periods as missing.
    If an endpoint check fails, this includes every period after the last
    verified point through the failed endpoint.
    For unchecked continuation without counts, omit verify, verify_mode,
    c_range and on_violation.

    strict=True keeps the same verification frequency but raises for missing
    solutions even with on_violation="missing". An extra seabed residual
    check using only normal displacement and traction can trigger a new
    search. Inspect each solution's diagnostics and
    warning_reason as described in compute_dispersion. A seabed warning
    starts a new segment at the next period.

    At each segment start, predictor="auto" may compute group velocity for the
    next period. On GRID, this extra calculation is limited to level 0 when
    checking every period, and to levels 0 and 1 otherwise. Setting
    predictor="history" disables it.
    """
    if context is None:
        result = _api.compute_dispersion_curve(model, periods, wave, mode, outputs, _options(options))
    else:
        result = _api.compute_dispersion_curve(model, periods, wave, mode, outputs, _options(options), context)
    for solution in result.solutions:
        _checked(solution)
    return result


def compute_mode_count(solution: ModeSolution, *, level: int = -1) -> int:
    """Count once at a saved root; -1 selects the last generated GRID level.

    Uses the unextrapolated root and its matching mesh. Does not rerun root
    finding, verify other levels/periods, or change solution diagnostics.
    """
    return _api.compute_mode_count(solution, level)


def compute_love_normalization_diagnostics(
    solution: ModeSolution, *, level: int = -1
) -> LoveNormalizationDiagnostics:
    """Inspect evanescent intervals at one saved Love root, without solving or counting.

    The last stored mesh is used by default. Risk flags describe amplification
    in one-sided propagation, not the error after stabilization. Paths refer to
    the phase evaluator, analytical energy and variational derivatives.
    """
    return _api.compute_love_normalization_diagnostics(solution, level)


def compute_kernels(solution: ModeSolution, *, basis: str,
                    outputs: Sequence[str] = ("phase_velocity",),
                    options: Optional[Options] = None) -> DerivativeResult:
    """Compute gradients on the solution model; parameters describe every axis.

    The isotropic bases are velocity_iso (Vs, Vp, Rho) and stiffness_iso
    (Lambda, Mu, Rho). VTI bases are velocity_vti, log_velocity_vti and
    stiffness_vti. The aliases isotropic and stiffness select velocity_iso and
    stiffness_vti, respectively. Derivative options use per-call defaults,
    and the solution retains its root settings.

    On a solid GRID with method="standard", phase alone on a stiffness
    grid can refine through max_levels. Joint phase and group gradients
    and phase alone on a velocity grid use the accepted dispersion levels
    regardless of max_levels. Inspect diagnostics.convergence_by_quantity
    before comparing requests. Strict mode requires a converged status.
    For phase alone on a stiffness grid, max_levels=0 uses the initial
    relative error of 1.0 because there is no pair of levels to compare.
    """
    return _checked(_api.compute_kernels(solution, basis, outputs, _options(options)))


def compute_hessian(solution: ModeSolution, *, basis: str,
                    options: Optional[Options] = None) -> DerivativeResult:
    """Compute the phase-velocity Hessian in the explicit parameter basis."""
    return _checked(_api.compute_hessian(solution, basis, _options(options)))


def compute_hessian_reduced(solution: ModeSolution, projection: np.ndarray, *,
                            options: Optional[Options] = None) -> DerivativeResult:
    """Use the reduced algorithm for a (stiffness-axis, reduced-axis) projection.

    The projection can be C-contiguous, Fortran-contiguous, or a strided view.
    Rows use the stiffness parameter order reported by compute_kernels.
    """
    return _checked(_api.compute_hessian_reduced(solution, projection, _options(options)))


def compute_interface_kernels(solution: ModeSolution, *,
                              options: Optional[Options] = None) -> DerivativeResult:
    """Return the phase-velocity gradient for each interface depth (km, positive down).

    In a spherical Layer-cake the gradient includes the motion of adjacent
    material sampling points and the halfspace top.
    In a stiffness GRID the two interface nodes move together at fixed input
    node properties. Spherical geometry differentiates through internal EFT
    in physical depth. A flat model, including one flattened explicitly,
    returns derivatives in flat depth.
    """
    return _checked(_api.compute_interface_kernels(solution, _options(options)))


def compute_interface_hessian_row(solution: ModeSolution, *, interface_index: int,
                                  basis: str, options: Optional[Options] = None) -> DerivativeResult:
    """Return one phase-velocity Hessian row for an all-solid stiffness GRID.

    interface_index counts discontinuities from zero. Columns correspond to
    node materials in the requested basis, followed by all interface depths.
    Depths use the same coordinates as compute_interface_kernels.
    """
    return _checked(_api.compute_interface_hessian_row(
        solution, interface_index, basis, _options(options)))


def compute_eigenfunctions(solution: ModeSolution, *, num_sub_layers: int = 10) -> Eigenfunctions:
    """Return depth, complex component arrays, fluid flags and diagnostics."""
    return _checked(_api.compute_eigenfunctions(solution, num_sub_layers))


def compute_energy_integrals(solution: ModeSolution, *,
                             options: Optional[Options] = None) -> EnergyIntegrals:
    """Return named I1, I2, I3, phase_velocity and group_velocity fields."""
    return _checked(_api.compute_energy_integrals(solution, _options(options)))


def compute_frequency_curvature(solution: ModeSolution, *,
                                options: Optional[Options] = None) -> FrequencyCurvature:
    """Compute frequency derivatives, whose field names specify angular frequency."""
    return _checked(_api.compute_frequency_curvature(solution, _options(options)))


def compute_gravity_correction(solution: ModeSolution, *, gravity: float = 9.80665e-3,
                               region: str = "solid", num_sub_layers: int = 40,
                               domega_relative: float = 5e-3) -> GravityCorrection:
    """Evaluate the supported perturbative gravity correction; gravity is km/s²."""
    return _checked(_api.compute_gravity_correction(
        solution, gravity, region, num_sub_layers, domega_relative))


def compute_gravity_phase_correction(solution: ModeSolution, *, gravity: float = 9.80665e-3,
                                     region: str = "solid") -> GravityPhaseCorrection:
    """Compute the analytical first-order phase shift for a flat Rayleigh layer-cake solution.

    Start with a gravity-free reference. The returned speeds are those of the
    reference at its saved root. Add delta_c (km/s) to predict the phase speed
    with downward gravity (km/s²) in the selected region. "solid" includes
    the halfspace. "fluid" and "all" select the water and full stack.

    All regions return the same integrated coefficients in seconds. For
    layerwise gravity, use np.dot(result.layer_coefficients, g_layers) +
    result.halfspace_coefficient * g_halfspace at the same model, mode and
    frequency. No Earth-flattening correction is applied to gravity.
    """
    return _checked(_api.compute_gravity_phase_correction(solution, gravity, region))


def earth_flattening_transformation(model: Model, *, wave: Optional[str] = None) -> Model:
    """Flatten a spherical model once and retain its transformation metadata.

    Specify Rayleigh or Love for a wave-dependent policy. A supplied wave
    binds the returned model to that wave. A fixed exponent needs no wave.
    Layer-cake uses the spherical midpoint and the top of the halfspace.
    For a stiffness GRID the returned model interpolates the transformed
    nodes linearly in flat depth. Pass the original spherical model to the
    solver to interpolate in physical depth and apply EFT inside each interval.
    """
    return _api.earth_flattening_transformation(model, wave)


def apply_cps_spherical_correction(
    solution: Union[ModeSolution, DispersionCurve],
) -> Union[ModeSolution, DispersionCurve]:
    """Return a new CPS-corrected solution or curve with consistent derivatives.

    Requires spherical_cps provenance. Phase and group speeds become c/F and
    U*F with F = sqrt(1 + (alpha*c/(omega*R))**2), alpha = 0.5 for Rayleigh
    and 1.5 for Love. Kernels and phase Hessians follow the same map.
    Roots, eigenfunctions, H/V and energy integrals I1, I2, I3 remain flat.
    """
    return _api.apply_cps_spherical_correction(solution)


def apply_mineos_physical_dispersion(reference_model: Model, qkappa: Sequence[float],
                                    qmu: Sequence[float], *, reference_period: float,
                                    period: float) -> Model:
    """Return a new period-corrected model, including the halfspace."""
    return _api.apply_mineos_physical_dispersion(reference_model, qkappa, qmu,
                                               reference_period, period)


def get_capabilities(model: Model, *, wave: str = "Rayleigh") -> Sequence[Capability]:
    """Inspect supported operations/bases/methods and reasons for restrictions."""
    return tuple(_api.get_capabilities(model, wave))


from ._prem import load_prem_flat, load_prem_spherical

__all__ = [
    "Material", "EftInfo", "Geometry", "Options", "Model", "ModeSolution", "DispersionCurve",
    "CowlingRayleighResult", "compute_dispersion_cowling_rayleigh",
    "Parameter", "DerivativeResult", "Diagnostics", "Eigenfunctions", "EnergyIntegrals",
    "LoveNormalizationDiagnostics", "compute_love_normalization_diagnostics",
    "FrequencyCurvature", "GravityCorrection", "GravityPhaseCorrection", "Capability", "Error", "ConvergenceWarning",
    "create_isotropic_parameters", "create_fluid_parameters", "create_velocity_vti_parameters",
    "DispersionContext", "create_dispersion_context",
    "create_model", "create_layer_cake_model", "create_pancake_model", "create_grid_model", "compute_dispersion", "compute_dispersion_curve", "compute_mode_count",
    "compute_kernels", "compute_hessian", "compute_hessian_reduced", "compute_interface_kernels",
    "compute_interface_hessian_row", "compute_eigenfunctions", "compute_energy_integrals",
    "compute_frequency_curvature", "compute_gravity_correction", "compute_gravity_phase_correction",
    "earth_flattening_transformation",
    "apply_cps_spherical_correction", "apply_mineos_physical_dispersion", "get_capabilities",
    "load_prem_flat", "load_prem_spherical",
]
