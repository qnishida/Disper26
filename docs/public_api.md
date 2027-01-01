# Shared public API

[Japanese edition](../docs_jp/public_api.md)

The high-level Python API (`disper26`) covers the full workflow from building
a model and solving dispersion to computing sensitivities and Hessians. It also
handles interface derivatives with internal Earth flattening on a spherical
stiffness GRID. The examples use `import disper26 as d26`. See the
[practice guide](../examples/README.md).

For explicit layers and roots, use [`disper26.lowlevel`](lowlevel_api.md)
and its `psv`, `sh` and `compliance` modules. The full `disper26py`
extension also provides method-specific derivatives and refinement controls.
Installing the `disper26py` distribution provides all of these imports.

The high-level Python API shares its C++ implementation with `disper26::api`
in C++, `api_c.h` in C and `disper26_api` in Fortran. For low-level Fortran
calls see [`disper26_lowlevel`](#fortran-lowlevel).

## From a model to a solution and its derivatives

```python
import disper26 as d26

model = d26.create_model(
    [0.0, 10.0], kind="layer_cake",
    vs=[3.0, 4.5], vp=[5.2, 8.0], rho=[2.5, 3.3],
)
solution = d26.compute_dispersion(
    model, period=5.0, wave="Rayleigh", mode=0,
    outputs=("phase_velocity", "group_velocity", "hv_ratio"),
)
kernels = d26.compute_kernels(solution, basis="velocity_iso")
hessian = d26.compute_hessian(solution, basis="velocity_iso")
print(solution.phase_velocity, solution.group_velocity)
print([(p.entity, p.index, p.name, p.active) for p in kernels.parameters])
print(kernels.gradient, hessian.hessian.shape)
```

Use km, s, g/cm³ and GPa. Specify frequency by the period in seconds.
Frequency-curvature derivatives use angular frequency ω as indicated by their
field names. Gravitational acceleration is in km/s². All languages use
`mode=0` for the fundamental mode.

The model copies its inputs into an immutable snapshot. The solution holds
the model, wave type, period, mode, options and accepted roots for subsequent
derivatives. Accessing a property reads the stored result.

```python
grid = d26.create_model(
    [0.0, 10.0, 30.0], kind="grid", interpolation="stiffness",
    vs=[3.0, 3.4, 4.5], vp=[5.2, 6.0, 8.0], rho=[2.5, 2.8, 3.3],
)
curve = d26.compute_dispersion_curve(grid, periods=[8.0, 5.0, 8.0])
assert curve.phase_velocity[0] == curve.phase_velocity[2]
print(curve.periods)  # Preserves the input order and repeated periods.
```

GRID requires `interpolation="stiffness"` or `"velocity"`. These choices
define different models even for identical node values. A pair of nodes at
the same depth represents the two sides of a discontinuity. The last node
defines the half-space. For the depth used in interpolation and inversion,
see [choosing depth coordinates for a stiffness GRID](#grid-depth-coordinates).

The curve solver sorts and deduplicates periods
internally and restores input order. With this GRID and the default refinement
limit, the examples can emit `ConvergenceWarning`. Inspect the solution
`diagnostics` for the accepted level and estimated error. At each period,
`mode` indexes roots
in phase-velocity order. This ordering does not track eigenfunction identity.

For a [uniform ocean with internal Cowling gravity](mode_counting.md#uniform-cowling-ocean),
the index includes the external gravity wave. In the 3 km ocean example at
100 s this gives `mode=0` for the gravity wave and `mode=1` for the first
Rayleigh wave. For that Rayleigh wave the [direct Cowling solver](#direct-cowling-rayleigh-dispersion)
uses `reference_mode=0` because it numbers the gravity-free roots.
The direct solver leaves `diagnostics.mode_verified` false even at zero gravity.

For the ordinary solver, set fluid gravity with `d26.Material`. For example,
use `K = 1.03 * 1.5**2` and
`water = d26.Material(1.03, K, K, K, 0., 0., gravity=0.00980665)`.
Pass `water` in `layers` for `d26.create_layer_cake_model` or in `materials`
for `d26.create_grid_model`.
For the direct solver, use gravity-free water and pass gravity to the solve.
For a flat GRID with a uniform ocean and isotropic solids, both stiffness
and velocity interpolation preserve the prescribed fluid gravity. Use
duplicate depths at the seabed to separate the water and solid nodes.
For signed seabed D/P and its solid sensitivities use the
[experimental `disper26.lowlevel.compliance` module](lowlevel_api.md#seabed-compliance).

### Numerical options

| Option | Default | Use |
|---|---|---|
| `max_steps` / `tolerance` | 5 / 1e-10 | GRID phase and curve refinement (levels 0 through `max_steps`), and frequency curvature |
| `max_levels` / `derivative_tolerance` | 5 / 1e-6 | GRID derivative refinement and error checks, depending on the [kernel request](#grid-kernel-levels) |
| `root_tolerance` | 1e-12 | Root searches on individual meshes |
| `num_sub_layers` | 10 | Within-layer sampling for operations taking this option |
| `backend` | `"dual"` | Variational AD Hessians also support `"vector"` and `"vector_dyn"` |
| `integration` | `"auto"` | Automatic, analytical or trapezoidal quadrature |

For the layer-cake Love Hessian, `integration="trapezoidal"` uses
`num_sub_layers`. Earlier builds used 200 regardless of the option.
Use 200 explicitly to reproduce those trapezoidal calculations.

### Mode selection and tracking

The table assumes that you omit `verify`, `verify_mode`, `c_range` and `on_violation`.

| `Options.method` | When the solver checks the mode index |
|---|---|
| `standard` (default) or `mode_order` | At every period and every level used |
| `continuation_recover` | At each level's initial search and during recovery from local tracking failure |
| `continuation` | Follows the nearby root with zero internal counts, including initialization and recovery, under the default tracking options |

For `continuation`, supply `c_guess` near the desired root. The mode label
remains unverified. With `continuation_recover`, initialization and recovery
can each require multiple counts. The solver skips routine checks at
intermediate periods and at the last period.

Choose at most one verification option.

- `verify_mode=True` checks every root. For both continuation methods,
  `None` or `False` keeps the behavior in the table. The other two methods,
  `standard` and `mode_order`, use the same search and reject `verify_mode=False`.
- `verify` overrides the check frequency for any method. For a single period,
  `verify="endpoints"` checks every level used because that period is an endpoint.

Only roots actually checked have `level_mode_verified=True`.

`predictor="history"` uses up to three recent points at the same level and
information across levels. `"auto"` reuses group velocity U at the same level.
Even when U is omitted from the output, auto can compute it at startup to
predict the next period. Tracking can restart after a missing solution or
a seabed warning. At each start, the usual group speed calculation adds
one AD evaluation for a layer-cake model.
For GRID with checks at every period, it adds one at level 0. Other GRID
tracking methods add at most two, at levels 0 and 1. No extra evaluation is
needed for a single period, with no next distinct period, or for a frequency
change exceeding 25%. A requested U output shares the evaluation.
Where the Rayleigh solver uses the fluid-gravity energy integral for U,
the calculation does not contribute to `predictor_ad_evaluations`.

Unchecked auto tracking uses the prediction error to size its local search.
From level 2 it also considers the adaptive cross-level search used by the
low-level GRID curve. It prefers the direct Brent search when the cross-level
change satisfies that criterion. Otherwise it chooses the narrower estimated
interval. The returned root includes its residual for the acceptance check.

To check one stored root, call `compute_mode_count(solution, level=-1)` in
Python or C++. Each call runs the integer counter once on the stored mesh
and the root before extrapolation. For GRID, select a stored level or use
`-1` for the last generated level. Layer-cake models accept `0` or `-1`.
The C and Fortran names are `d26_api_compute_mode_count` and
`compute_mode_count`, respectively. Refinement levels and returned mode
indices are zero-based in every language. An unavailable level raises an error.
A mismatch neither triggers a search nor changes the solution's `mode`,
`mode_verified` or `level_mode_verified`. The check applies to that one root.
Rounding at the root can shift the count. Before inferring a change of mode,
use [`disper26.lowlevel.compute_mode_count`](lowlevel_api.md#lowlevel-roots)
on both sides of the root if you can reproduce the same layer mesh.
For a high-level check, solve again with `verify="every"`, including for GRID.

```python
periods = [5.0, 5.2, 5.4]
curve = d26.compute_dispersion_curve(
    grid, periods=periods,
    options=d26.Options(method="continuation", c_guess=3.0))
longest_mode = d26.compute_mode_count(curve.solutions[-1])
shortest_coarse_mode = d26.compute_mode_count(curve.solutions[0], level=0)
```

By default, internal tracking proceeds from longest to shortest period.
`c_guess` therefore applies at the longest period. `Options(start="short")`
selects the reverse direction. In the example, `[-1]` selects the last
*input* period. Both counters in this example return `0`. Derivative
calculations check stored roots separately.

For Love waves, Python and C++ also provide
`compute_love_normalization_diagnostics(solution, level=-1)`. It inspects
the same saved root and mesh as the counter. It performs no root search,
residual evaluation or mode count. The solver does no extra scan unless
you call this function.

| Field | Meaning |
| --- | --- |
| `level` | Stored mesh inspected, before extrapolation |
| `max_exponent` | Largest sum of $\nu h$ over a contiguous evanescent interval |
| `max_phase_exponent` | Same maximum restricted to intervals with a propagating layer below |
| `phase_risk`, `derivative_risk` | Possible loss of half the significand when shooting upward through an upper or internal evanescent interval |
| `energy_risk` | Same exposure for one-sided energy reconstruction, including the bottom interval |
| `phase_path` | `upward` |
| `energy_path` | `two_ended` if any finite layer uses both endpoints for analytical moments, otherwise `top_state` |
| `derivative_path` | `matched_cap` or `scaled_upward` for the analytical weak form |

The flags estimate amplification before stabilization. For an exponent
$x$, the threshold is $\epsilon\exp(2x)\geq\sqrt{\epsilon}$ with binary64
machine epsilon. A deeply decaying tail can set `energy_risk` even when
the [stabilized integrals](eigen_function.md#love-wave-reconstruction) are
accurate. The flags neither measure the error nor verify the mode. The path
fields describe the indicated methods on this mesh. They do not record
separate calls with trapezoidal integration or direct propagation AD.

When checking a root, auto uses the coarser root at the same period from
level 1 onward. At level 0, auto can compute U on its first step even for
phase-only output. It uses `dc/dω=(c/ω)(1-c/U)` for frequency changes up to
25%, with history or a coarser level available as alternatives.
`predictor="group_velocity"` allows AD evaluation and shares it with a
requested U output. An unrequested public group velocity remains `None`.
If local tracking fails, plain `continuation` searches within ±20% of the
prediction and chooses the nearest root. Recovery and fully verified
methods return to a mode-ordered search. With default tracking controls, an
empty unchecked search raises `root_not_found`.

`solution.mode` always stores the requested index. Ordinary tracked points
in `continuation_recover` may carry an unverified index. Only a solution
checked at all used levels has `diagnostics.mode_verified=True`. Consult
`level_mode_verified` for individual levels. A partial recovery verifies
only the recovered levels. These flags are independent of convergence, and
`strict=True` leaves the verification frequency unchanged. A stricter
residual check can trigger the selected recovery policy.

In `solution.diagnostics`, inspect `predictors`, `fallback_reasons`, `fallback_count` and
`mode_count_evaluations` for the search history. `predictor_ad_evaluations`
counts AD used for auto startup and explicit group-velocity prediction,
including evaluations shared with a requested U. Before computing kernels, Hessians, eigenfunctions, energy integrals, gravity corrections
or frequency curvature from an unverified solution, the API checks
each stored level root. A mismatch raises an error with code `mode_mismatch` in Python and C++. Successful checks
are shared internally. Their status is reported on the derived result.

Python and C++ expose tracking options directly. Fortran uses
`computation_options`. In C, initialize the additional `d26_api_tracking_options`
with `d26_api_default_tracking_options` and pass it alongside the existing
`d26_api_options` to `d26_api_compute_dispersion_ex` or
`d26_api_compute_dispersion_curve_ex`. A NULL context allocates a fresh workspace.
Empty `verify` and `on_violation` strings and `verify_mode=-1` leave the option
unspecified. Low-level `disper26py` batch functions share the numerical
kernels but have their own search options and defaults. A shared-API curve
reuses meshes and tracking state within one call. See `DispersionContext`
below for workspace reuse across calls.

### Starting period, velocity range and verification frequency

| Option | Setting | Default |
|---|---|---|
| `start` | `"long"` starts at the longest period, `"short"` at the shortest | `"long"` |
| `c_range` | Initial phase-velocity interval `(lo, hi)` in km/s | Unspecified |
| `verify` | `"none"` skips routine index checks, `"endpoints"` checks the ends of each valid segment, `"every"` checks every period | Method-specific |
| `on_violation` | `"fallback"` searches for the requested index, `"error"` raises, `"missing"` reports a missing value | `"fallback"` when `verify` or `c_range` is set |

```python
options = d26.Options(
    start="long", c_range=(2.8, 4.2),
    verify="endpoints", on_violation="fallback")
curve = d26.compute_dispersion_curve(model, periods=[2., 5., 10., 20.], options=options)
```

This example computes 20, 10, 5 and 2 s and returns results at 2, 5, 10 and
20 s. Repeated periods are computed once. At the first valid period,
`c_range` takes precedence over `c_guess` for a layer-cake model and at
every generated GRID level. If an overtone is
absent at the longest period, the interval applies at the first period where
it exists. Bounds must be finite and positive with `lo < hi`. The search caps
the upper bound at $0.9995\,V_{SV}$ for Rayleigh waves and $0.9995\,V_{SH}$
for Love waves, using the S-wave speeds of the half-space. An empty clipped
range is an input error.
A verified initial range enclosing just the requested index and a finite
sign change of the secular function permits a direct Brent solve. Tangencies
or residual problems use the narrow-interval search.

`verify` overrides the verification frequency for any method. You cannot
combine it with `verify_mode`. If you set `verify` or `c_range`, the default
response to a tracking violation is `on_violation="fallback"`. Recovery
counts modes to find the requested index. Use `on_violation="error"` to
raise `tracking_violation` instead.

With `verify="none"`, the initial search scans `c_range` if supplied.
Without a range, it tries a local search first. If that fails at startup,
it scans within ±20% of the prediction, clipped to the allowed speeds.
Either scan must detect exactly one root to accept it. A scan can miss
nearby roots and cannot verify the index. The same range scan applies to
`method="continuation"` with `c_range` and no verification options.
To keep `continuation` free of internal counts, omit `verify`, `verify_mode`,
`c_range` and `on_violation`.

`endpoints` checks each level's unextrapolated root at the first and last
period of each valid segment. On an endpoint mismatch, automatic recovery
recomputes from the previous verified point with a check at every period.
The `missing` policy marks that interval missing. Endpoint checks can miss
a jump to another branch and back. Use `every` when an inversion requires
a verified index at every period.

If the count at the upper search limit establishes that the requested mode
is absent, the default returns `NaN`, sets `diagnostics.status="missing"`
and `missing_reason="mode_not_found"`, and continues. A tracking violation
handled as missing gives `missing_reason="tracking_violation"`. Requested U
and H/V are also missing. Unrequested quantities and Love H/V remain `None`.
Tracking restarts after a gap and excludes missing points from the predictor
history. Strict mode raises for missing results. Invalid input and unsupported
conditions always raise. With a missing solution, `compute_mode_count` and
derived calculations raise `missing_solution`. For a stored root of another
mode, `compute_mode_count` returns the measured index. Kernels, Hessians,
eigenfunctions, energy integrals, frequency curvature and gravity corrections
raise `mode_mismatch`.

### Model arrays

`create_model` requires `kind`, depths and material arrays. Layer-cake depths
start at zero and increase strictly. Each depth marks the top of a constant
layer, thicknesses are depth differences and the last depth starts the
half-space. A single point describes a homogeneous half-space and supports
`compute_dispersion(..., wave="Rayleigh", mode=0)`. Omit `interpolation`
for layer-cake models. GRID needs at least two nondecreasing depths starting
at zero, with at most two entries at a discontinuity. A positive GRID node spacing must be at least 1e-12 km.

Supply exactly one complete set of material arrays: `vs/vp/rho`,
`vph/vpv/vsh/vsv/eta/rho` or `A/C/F/L/N/rho`. Arrays must be finite,
one-dimensional and match the length of the depths. The caller provides
the order and all values. An isotropic fluid has `vs=0`. GRID interpolation
is independent of this input parameterization. The immutable model and
derivative axes follow the same contract as the object-based constructors
`create_layer_cake_model` and `create_grid_model`. Layer-cake metadata expose
`thicknesses` and a separate `halfspace`.

In a VTI solid, `vpv` ($V_{PV}$) and `vph` ($V_{PH}$) are the P-wave speeds
for vertical and horizontal propagation, respectively. For horizontal propagation,
`vsv` ($V_{SV}=\sqrt{c_{44}/\rho}$) is the vertically polarized S-wave speed
and `vsh` ($V_{SH}=\sqrt{c_{66}/\rho}$) is the horizontally polarized S-wave speed.

The canonical kind is `layer_cake`. The legacy `kind="pancake"` and
`create_pancake_model` preserve their arguments and defaults. All languages
preserve the construction spelling in model metadata, solutions, flattening
and Q corrections. Both names use the same solver.

## Results and diagnostics

For each `ModeSolution`, read the diagnostics in this order.

1. Read `diagnostics.status` and `diagnostics.messages`, even when the status
   is `"ok"`. For `"missing"`, check `diagnostics.missing_reason`. A GRID
   refinement that misses its tolerance gives `"warning"`. For a warning,
   check `solution.warning_reason` for a [seabed warning](#seabed-residual-warnings).
2. Look up each quantity in `diagnostics.availability`, for example
   `diagnostics.availability["group_velocity"]`. `"computed"` means a value
   was calculated. `"missing"` can give `NaN`. In Python, `"not_requested"`
   and `"not_applicable"` give `None`.
3. Inspect `diagnostics.convergence_by_quantity`. A failed check gives
   `"not_converged"`. A quantity without an independent estimate can be
   `"not_evaluated"`. For a layer-cake phase speed, `"converged"` records
   successful root finding without an independent speed error estimate.
4. Check `diagnostics.mode_verified` separately. It concerns the phase-speed
   order of the root. Use `verify="every"` to check every period, even
   when `strict=True`.

Python argument type errors and unknown keywords raise `TypeError`. Python wrapper checks on array shapes and values can raise `ValueError`. The shared model and solver API raises `disper26.Error` with a machine-readable `code`.

| Item | Contract |
|---|---|
| Output selection | `outputs` selects optional quantities. Phase velocity is always present. U and H/V are opt-in. |
| Unrequested or inapplicable output | Python uses `None`, C++ uses `std::optional`. Love H/V is inapplicable. |
| Numerical zero | Use the output status and active mask to distinguish a computed zero from an uncomputed or fixed component. |
| Gradient | Access e.g. `gradients["phase_velocity"]`. Python's `gradient` is the phase-velocity gradient. |
| Parameter axis | Each entry in `parameters` has `name, entity, index, unit, active`. |
| Fixed parameter | GRID fluid nodes have `active=False` and zero derivatives. |
| Hessian | Second derivatives of phase velocity. Python returns a 2-D array. C++/C return column-major data and shape. |
| Diagnostics | Method, convergence status, accepted level, error estimate and output status. |
| Ownership | Python receives array copies. C handles are reference-counted. Fortran manages ownership through assignment and finalization. |

By default, an extrapolation that misses its tolerance returns a result and
diagnostics, with a Python `ConvergenceWarning`. `Options(strict=True)`
raises if a requested quantity is missing, fails to converge or has
`convergence="not_evaluated"` (as for some Hessians).
For layer-cake phase velocity, passing strict mode confirms the root search
and applicable residual checks. There is no independent speed error estimate.

For `compute_dispersion` and each solution from `compute_dispersion_curve`,
`relative_error` estimates the phase-velocity extrapolation error.
Check `convergence_by_quantity` for each observable. On both layer-cake
and GRID models, requesting U or Rayleigh H/V leaves
the overall `diagnostics.convergence` at `"not_evaluated"` if phase velocity
converged. Strict mode then raises `disper26.Error` with code `not_converged`.

Derived calculations use their own defaults unless you pass options to
that call. Root tracking uses the mode and root tolerance stored in the solution and generates additional
levels only as needed.

### Seabed residual warnings

For ordinary Rayleigh waves under a uniform, gravity-free ocean, the
[seabed residual](fluid_layers.md#matching-a-uniform-acoustic-ocean-at-the-seabed)
uses horizontal motion on the solid side to stabilize its scale. Its
magnitude in ppm does not estimate the speed error. Near a vertical
displacement node the rounded speed can fall on either side of a count
jump. A count at that speed alone can give the next index even when
the interval confirms the requested mode. H/V can also be unreliable
with `status="ok"`. Solid eigenfunction amplitudes can become very large when
normalized to unit vertical displacement at the sea surface. Check amplitude
and sensitivity estimates separately before using them near a node.

Even with `strict=False`, the weighted residual threshold for an ordinary
root on each mesh is 0.1 ppm. With `Options(strict=True)`, the solver also
checks the mismatch using only normal displacement and traction. Both residuals
must be finite and at most 0.1 ppm in magnitude on each mesh before prediction
or GRID extrapolation.

In strict mode the response depends on the search stage.

- **Verified initialization.** If `c_range` isolates the requested mode,
  failure on either residual triggers one more search in mode order under
  every `on_violation` policy. The same rule applies to a verified GRID root
  initialized from a coarser mesh at a level with no period history.
- **Prediction with period history or an unchecked initial range.** A policy
  with recovery retries once and checks the new root. With
  `on_violation="error"` or `"missing"`, these failures raise `tracking_violation`.
- **Final residual check.** A root that fails this check raises `not_converged`.
- **Plain unchecked continuation.** This search never counts modes. If it
  finds no candidate, it raises `root_not_found` before the residual check.

For a Rayleigh layer model with a uniform, gravity-free ocean and elastic
solids, a mode trapped below a fast solid layer can couple very weakly to
the bed. Rounding its speed can then produce a large weighted mismatch.
Only after a counted search fails the residual check does the high-level
solver recheck the sign change and the mode counts on both sides.
This recovery is unavailable for unchecked searches, raw scans, GRID
and direct Cowling.

| Result | Interpretation |
| --- | --- |
| `diagnostics.status == "warning"` and `solution.warning_reason == "bed_residual_exceeded"` | The count changes from the requested mode to the next. `mode_verified` is true, but phase velocity has `convergence="not_converged"`. Python issues `ConvergenceWarning`. |
| `diagnostics.missing_reason == "bed_interval_unverified"` | The solver could not confirm an isolated interval. Requested values are NaN. A mode outside the search window retains `mode_not_found`. |
| `Options(strict=True)` | A counted search that fails the bed residual check raises `not_converged` without attempting this recovery. |

For a bed warning, the solver saves the lower endpoint so that
`compute_mode_count(solution)` returns the requested index. The solution
reports the absolute weighted residual `solution.bed_residual_ppm` there
and the interval width `solution.root_bracket_width` in flat-model km/s, before any spherical correction.
The width is at most the tighter of `root_tolerance` and $10^{-12}$ km/s.
The interval brackets a sign change in the computed function. It cannot
account for roundoff in evaluating that function. Neither the width nor the
residual bounds the physical speed error. For other
solutions the reason is empty and both numbers are NaN. C and Fortran
expose the same keys through `d26_api_solution_info` and `%info`.

When requested, signed group velocity is returned only if its two AD
evaluations agree across the interval to $10^{-9}$ relative plus 64 times
binary64 machine epsilon in km/s. This is a stability check. Otherwise
group velocity is NaN. Requested H/V is always NaN for this warning.
In `diagnostics.availability`, these NaN values have status `"missing"`.
In Python, unrequested group velocity and H/V are `None` with status
`"not_requested"`. Eigenfunctions, energy integrals, sensitivities, Hessians,
frequency curvature and gravity corrections reject the solution with
`bed_residual_exceeded`. A curve starts a fresh tracking segment after
this point and never uses the warned velocity as a predictor.

### Signed Rayleigh ellipticity

`hv_ratio` is the signed ratio epsilon = y3/y1, and `d_HV` and the
`hv_ratio` gradient contain derivatives of that signed quantity. This is a
semantic change from the former amplitude-only value; API names and shapes
are unchanged, including deprecated aliases and the C/Fortran interfaces.
With z upward, exp(i(k*x-omega*t)), u_z=y1*exp(...) and
u_x=i*y3*exp(...), epsilon < 0 is retrograde and epsilon > 0 is prograde
for propagation in positive x. The eigenfunction arrays `ur` and `uz`
store y3 and y1, respectively; the horizontal phase factor i is implicit.

Both layer-cake (`layer_cake`) and GRID models evaluate the solid free surface,
or the solid side of the seabed when surface fluid layers are present.
Zero shear traction gives $\epsilon=-Y_{12}/Y_{14}$ wherever $Y_{14}\ne 0$.
This also corrects the former seabed amplitude, which used a free-surface
normal-traction relation under fluid loading. GRID values and gradients are
extrapolated while signed. A uniform layer perturbation corresponds to
varying both endpoints of its constant GRID segment; sum their node
sensitivities to compare with the layer sensitivity.

For an amplitude observable use E = abs(epsilon). Away from epsilon=0,
dE/dp = sign(epsilon)*d(epsilon)/dp, not abs(d(epsilon)/dp).
Across a smooth zero crossing predict abs(epsilon + gradient @ delta_p).
The signed ratio is differentiable at a horizontal-displacement zero;
the amplitude and normalized sensitivity (p/epsilon)*d(epsilon)/dp are not
regular there. A vertical-displacement zero is a pole of the ratio: values
and sensitivities are undefined. A nonfinite requested dispersion value raises
`numerical_failure` in the shared API.
The existing Love-wave and unrequested-output availability rules still apply.

Use a non-gravitating reference for the general material and interface
derivatives. The [low-level compliance module](lowlevel_api.md#seabed-compliance)
also supports solid material kernels for an external gravity wave with
Cowling gravity in a fixed ocean.

## Derivative coordinates and supported operations

Specify `basis` independently of model interpolation.

| Basis | Axis order at each layer or node |
|---|---|
| `stiffness_vti` | A, C, F, L, N, Rho |
| `stiffness_iso` | Lambda, Mu, Rho |
| `velocity_iso` | Vs, Vp, Rho (isotropic models only) |
| `velocity_vti` | rho, vph, vpv, vsh, vsv, eta |
| `log_velocity_vti` | Natural logs of the same six quantities. Active coordinates must be positive. |

The two `_iso` bases require an isotropic reference and preserve isotropy during
perturbation. `stiffness_iso` uses the Lamé parameters $\lambda$ and $\mu$
(GPa). Its density derivative holds $\lambda$ and $\mu$ fixed, while
`velocity_iso` holds both wave speeds fixed.
On the same isotropic solution, use `compute_kernels(solution, basis="velocity_iso")`
to vary Vs and Vp or `basis="velocity_vti"` to vary $V_{PH}$, $V_{PV}$,
$V_{SH}$ and $V_{SV}$ independently. `isotropic` and `stiffness` remain aliases
for `velocity_iso` and `stiffness_vti`. Results echo the requested spelling.

At A = 2L, supply VTI velocity arrays with explicit eta to select the VTI
reference coordinates. Isotropic velocity arrays select eta = 1. Stiffness
alone cannot determine eta at this point. On a velocity-interpolated GRID,
independent VTI stiffness gradients require an invertible velocity map.

The half-space uses `entity="halfspace"`. Hessians in velocity or log
coordinates include `Jᵀ H J` and the gradient contracted with the second
derivative of the material map. `compute_hessian_reduced(solution, projection)`
takes a **linear** stiffness-by-reduced projection. It omits nonlinear map
curvature and computes directly in the reduced basis.

For repeated material Hessians, `Options(backend="vector")` processes up
to 16 derivative directions per pass. The default remains `"dual"`.
Use the same backend when comparing different models or mesh levels.

### GRID kernel levels

For solid GRID models, `compute_kernels` selects the calculation by
`outputs` and interpolation. The table assumes `method="standard"` and
omits H/V. The accepted dispersion trace runs from level 0 through
`solution.diagnostics.accepted_level`.

| Requested gradients | Interpolation | Levels used | Error estimate |
|---|---|---|---|
| Phase only | Stiffness | Up to `max_levels`, extending the root cache if needed | Change between adjacent gradients before extrapolation |
| Phase only | Velocity | Accepted dispersion trace | Change between successive extrapolated gradients |
| Phase and group | Either | Accepted dispersion trace | Same check for each gradient |
| Group only | Either | Accepted dispersion trace | `not_evaluated` |

For phase alone on a stiffness GRID, refinement can stop when the change
falls below `derivative_tolerance` or starts increasing. Rayleigh uses
trapezoidal layer integrals here and analytical phase integrals in the
joint calculation. Adding group velocity can therefore change the phase
gradient on coarse meshes and the convergence decision even on fine meshes.
For this phase-only path, `max_levels=0` leaves `relative_error` at its
initial value of 1.0. A tolerance of 1.0 or larger can therefore pass
strict mode without a comparison between levels.

For calculations on the accepted trace, `max_levels` neither extends nor
truncates it, even if a previous call cached finer roots. The extrapolation
check uses `derivative_tolerance` only to assess the result. It compares
gradients in the native interpolation coordinates before basis conversion.
`relative_error` is the largest relative change across requested gradients.
Inspect `convergence_by_quantity` for individual results.

Check `diagnostics.method` for the selected path. For Rayleigh waves,
the joint and velocity-grid phase calculations use the established
AD path for the entire trace if either condition holds on any mesh.

- A layer with `Vsv >= c` lies above one with `Vsv < c`.
- A layer is thicker than half the shorter of the shear and horizontal
  wavelengths, `0.5 * period * min(Vsv, c)`.

Here `Vsv = sqrt(L / rho)` and `c` is the phase speed on that mesh.
The flat interface Hessian row uses the same safeguard. It preserves
the original mesh and cannot correct errors from under-resolved layers.
Use `method="ad"` to request propagation AD explicitly for material kernels.

An unmet tolerance gives `not_converged` and a Python `ConvergenceWarning`.
For kernels that use the accepted trace, a single level or an AD fallback gives
`not_evaluated` without a convergence warning. With `strict=True` both
states raise `Error` with code `not_converged`. A joint request can succeed
in strict mode even when the same group gradient requested alone has no
error estimate.

### Supported operations

| Operation | Models |
|---|---|
| Dispersion, curves, kernels | Layer-cake, stiffness GRID, velocity GRID |
| Full material Hessian | Layer-cake, stiffness GRID |
| Reduced material Hessian | Stiffness GRID |
| `compute_interface_kernels` | All-solid layer-cake or stiffness GRID, flat or spherical |
| `compute_interface_hessian_row` | All-solid stiffness GRID (flat or spherical) |
| `compute_eigenfunctions`, `compute_energy_integrals`, `compute_frequency_curvature` | Models with a stored solution. GRID wavefields and integrals use the accepted mesh. |
| `compute_gravity_phase_correction` | Analytical Rayleigh phase shift, including the halfspace, for a flat gravity-free layer-cake reference. C++ and Python only. |
| `compute_gravity_correction` | Sampled Rayleigh phase and group shifts for the same class of reference models. All four languages. |
| [`compute_dispersion_cowling_rayleigh`](#direct-cowling-rayleigh-dispersion) | Direct Rayleigh phase and signed group speeds on land or under a uniform ocean. Flat layer-cake models, C++ and Python. |

Moving a stiffness GRID interface shifts both coincident nodes together, holding
each node's **material values in the input coordinates** fixed.
`compute_interface_kernels` returns the phase-velocity gradient with respect to
each interface depth. The columns of `compute_interface_hessian_row` correspond
to the requested node-material coordinates followed by every interface depth.
Flat GRID defaults to `variational` for the gradient and `variational_ad` for
the Hessian row. All spherical GRID policies default to `ad` for both operations.
See [choosing depth coordinates for a stiffness GRID](#grid-depth-coordinates).

For a contiguous surface fluid stack over solid material, `compute_energy_integrals` with Rayleigh `integration="auto"` uses analytical integrals. The low-level point-based `compute_energy_integrals_analytical_rayleigh` accepts solid models only.

GRID frequency curvature has its own Romberg stopping criterion, so the phase
velocity it returns may differ from that of the original solution. Love mode
searches exclude models with fluid. `get_capabilities(model, wave=...)` reports
support and its reasons. Unavailable methods report `unsupported`. Invalid arguments, including incompatible bases and repeated transformations, report `invalid_argument`. C and Fortran report errors through status codes.
The shared API rejects material and interface derivatives for Cowling-gravity
models because the AD paths omit gravity terms. The usual workflow uses a
non-gravitating solution and a separate Kg correction.

`Options(method="standard")` selects the default. Support for explicit `ad`,
`variational` and `variational_ad` depends on the operation. Use the low-level
API for checks such as fixed-level full AD on a GRID.

## Transformations and PREM

<a id="eft-policies"></a>

### Selecting an Earth flattening transform (EFT)

`Geometry()` still means flat Earth. For spherical inputs, `Geometry("spherical_ba97")`
selects the wave-dependent prescription in the [Disper26 paper, Sections 2.3
and 7.1](https://arxiv.org/abs/2612.05744). Long-period waves sample greater
depths, where the choice of density scaling has a larger effect on impedance.
The former common exponent can bias long-period Rayleigh speeds low. Changing
the preset can also change group speeds, kernels, Hessians and inversion results.

For radius $r=R-d$ use $x=r/R$. The API uses positive downward flat depth
$z_f=R\ln(R/r)$, reversing the vertical sign in Eq. (10). In solids, Eq. (11)
gives $M_f=x^p M_s$ for each of $A,C,F,L,N$ and $\rho_f=x^q\rho_s$, with
$q=p+2$. Thus velocities scale by $1/x$. In the three presets below,
`flattening_exponent` is $e=-p$, so $q=2-e$. A finite override, **including
zero**, wins for either wave. In fluids these presets preserve density and
use $C_f=x^{-2}C_s$.

The `spherical_cps` preset uses the solid density exponents from
Computer Programs in Seismology (CPS).

| Geometry | Rayleigh $(p,q,e)$ | Love $(p,q,e)$ |
|---|---|---|
| `spherical_ba97` | 0, 2, 0 | 3, 5, −3 |
| `spherical_cps` | 0.275, 2.275, −0.275 | 3, 5, −3 |
| `spherical_ba97_legacy` | 2, 4, −2 | 2, 4, −2 |

Use `spherical_ba97_legacy` or set `flattening_exponent=-2.0` to reproduce
the former BA97 default. The separate `spherical_experimental_density`
convention reads the exponent directly as $q$ and retains its original scaling,
including its treatment of fluids.

Pass the same spherical model to `compute_dispersion` or
`compute_dispersion_curve` for either wave. The model keeps the requested
policy. Each solution records the resolved policy, wave, radius, $e,p,q$,
`explicit_exponent`, `flattened`, `cps_corrected` and `correction_factor`
in `solution.eft`. On `model.eft`, unresolved exponents are NaN.
`flattened` indicates that the input nodes or layers were explicitly flattened.

For explicit conversion, use `earth_flattening_transformation(model, wave="Love")`.
Omitting the wave on a wave-dependent preset without an override is an error.
A fixed exponent or Legacy allows omission, producing a model for either wave.
Specifying a wave binds the result to that wave. The shared API rejects a
different wave or a second EFT.

### Optional CPS velocity correction

`spherical_cps` selects the [CPS solid density scaling](https://www.eas.slu.edu/eqc/eqc_cps/TUTORIAL/SPHERICITY/)
(see also [Biswas, 1972](https://doi.org/10.1007/BF00875629)).
All presets return the flat dispersion root by default. For a CPS solution
or curve, explicitly request the additional output correction once.
The original object stays unchanged.

```python
import disper26 as d26

earth = d26.load_prem_spherical(geometry=d26.Geometry("spherical_cps"))
solution = d26.compute_dispersion(
    earth, period=100., wave="Rayleigh", outputs=("phase_velocity", "group_velocity")
)
corrected = d26.apply_cps_spherical_correction(solution)
print(solution.eft.q, solution.phase_velocity, corrected.phase_velocity)
print(corrected.eft.correction_factor, corrected.group_velocity)
kernels = d26.compute_kernels(corrected, basis="stiffness", options=d26.Options(max_levels=8))
```

In the [CPS 3.30 source archive](https://rbherrmann.github.io/ComputerProgramsSeismology/NP330.Oct-12-2026.tgz),
`sdisp96.f` (`sphere`) maps the density. The velocity conversion in
`sregn96.f` (`sprayl`) and `slegn96.f` (`splove`) uses $\alpha=0.5$
for Rayleigh and $1.5$ for Love. Compatibility covers these solid exponents
and the optional velocity map. CPS uses different fluid scaling and samples
its half-space as a temporary 1 km layer. Those differences can affect comparisons.

At fixed angular frequency $\omega$ and radius $R$, the speed map and
its material and interface derivatives are

$$
b=\left(\frac{\alpha}{\omega R}\right)^2,\quad F=\sqrt{1+bc_f^2},\qquad
c_s=c_f/F,\qquad U_s=F U_f.
$$

$$
\begin{aligned}
g_{c_s}&=F^{-3}g_{c_f},\\
g_{U_s}&=F g_{U_f}+(b c_f U_f/F)g_{c_f},\\
H_{c_s}&=F^{-3}H_{c_f}-3 b c_f F^{-5}g_{c_f}g_{c_f}^{\mathsf T}.
\end{aligned}
$$

The phase rule applies to full and reduced Hessians and GRID interface rows.
Frequency derivatives follow $k_s^2=k_f^2+(\alpha/R)^2$. Tracking, root guesses,
mode counts, eigenfunctions, H/V, integrals $I_1,I_2,I_3$ and refinement
diagnostics stay in the flat system. Energy and curvature results map their
own reported speeds at their respective roots. Use the original solution for
the separate gravity correction where supported. Low-level routines and
inversion use flat roots throughout.

<a id="grid-depth-coordinates"></a>

### Choosing depth coordinates for a stiffness GRID

Choose the depth in which you assume piecewise-linear stiffness and density and in which you intend to move an interface.
Write $d$ for physical depth below the spherical surface and $z$ for flattened depth. Both are in km, positive downward. The planet radius is $R$.

| Intended use | Model input | Coordinates for forward modelling and inversion |
|---|---|---|
| Work entirely in flat coordinates | Supply flat nodes. `Geometry("flat")` is the default. | Stiffness and density are piecewise linear in $z$. The interface gradient is $\partial c/\partial z$. |
| Work entirely in spherical model coordinates, with internal Earth flattening (EFT) | Supply spherical nodes with a [spherical geometry](#eft-policies) such as `Geometry("spherical_ba97")`. | Stiffness and density are piecewise linear in $d$. MCMC proposals, the interface gradient $\partial c/\partial d$ and the Hessian use spherical model variables. |
| Compute in flat coordinates and use spherical coordinates for input and reporting | Apply `earth_flattening_transformation` once to the spherical reference nodes and use the returned flat model. | As in the first row, proposals, gradients and Hessians use flat variables. Convert inferred nodes or individual posterior samples back to spherical coordinates for display. |

For example, to predict the effect of moving an interface 1 km deeper at fixed spherical node properties, pass the spherical model directly.
The solver subdivides each interval uniformly in $z$, maps each sublayer midpoint back to $d$, interpolates stiffness and density there and applies EFT at that radius. The half-space uses the radius at its top.

Moving the interface changes sublayer thicknesses, interpolation weights and material scaling. To compute the interface gradient and Hessian row, the solver differentiates these changes and the dispersion root at each refinement level before extrapolation.
Phase-velocity-only MCMC with direct solves evaluates the forward EFT for each proposal and skips interface derivatives.

This all-solid, non-gravitating example starts from the same spherical nodes and evaluates the derivatives in each model's own depth coordinate.

```python
import disper26 as d26

spherical = d26.create_grid_model(
    [0., 18., 18., 55.], vs=[3., 3.55, 4.04, 4.55],
    vp=[5.4, 6.3, 7.2, 8.22], rho=[2.55, 2.75, 3.05, 3.35],
    interpolation="stiffness", geometry=d26.Geometry("spherical_ba97"),
)
flat = d26.earth_flattening_transformation(spherical, wave="Rayleigh")
for model in (spherical, flat):
    solution = d26.compute_dispersion(model, period=26., options=d26.Options(max_steps=8))
    gradient = d26.compute_interface_kernels(solution)
    row = d26.compute_interface_hessian_row(solution, interface_index=0, basis="stiffness_vti")
    print(model.geometry.kind, solution.phase_velocity, gradient.gradient[0], row.hessian[0, -1])
```

The last column gives $\partial^2 c/\partial d^2$ and $\partial^2 c/\partial z^2$, respectively. The phase velocities in the second column are 3.872741 and 3.872796 km/s. The flat model interpolates linearly in $z$ between transformed nodes. Because $z=R\log(R/(R-d))$ is nonlinear in $d$ and material scaling depends on radius, the two models generally have different profiles between nodes.

**To report a flat result in spherical coordinates**, convert each inferred depth with $d=R(1-e^{-z/R})$. To report node properties, undo the original EFT material scaling at each inferred radius $R-d$. Use the computed phase velocity $c$ directly.
`earth_flattening_transformation` maps spherical models to flat models, records the transformation history and rejects a second application.

**To express a flat model's Taylor expansion in spherical variables**, let $y=T(x)$ map spherical node depths and material values $x$ to flat values $y$.
With $J=\partial y/\partial x$, the gradient is $g_x=J^\top g_y$ and the Hessian is $H_x=J^\top H_y J+\sum_i (g_y)_i\nabla_x^2 T_i$.
This chain rule gives derivatives of the preflattened model. For a surrogate with linear interpolation in physical depth, compute derivatives directly from the spherical model.

### Layer-cake, Q correction and PREM

The solver automatically builds one flat layer per spherical layer. It maps
the boundary depths, samples the material scales at each spherical midpoint
and uses the top of the homogeneous half-space. There is no subdivision or
Romberg extrapolation in this Layer-cake approximation. An explicit EFT gives
the same speeds. Direct spherical inputs return material kernels and Hessians
in the original coordinates. The interface gradient includes changes in flat
depth, both adjacent sampling radii and the half-space radius where applicable.
Explicitly flattened inputs give derivatives in flat coordinates.
The existing restriction of interface Hessian rows to stiffness GRID remains.

Q describes physical dispersion of the material. EFT is a geometric mapping
independent of Q. For a direct spherical solve, apply Q to the spherical
reference model at the desired period before solving.

`apply_mineos_physical_dispersion` accepts Q arrays including the half-space
(layer count + 1 for layer-cake, node count for GRID). It stores the target
and reference periods. A corrected model is valid only at its target period
and rejects another correction. For a curve, correct the original model
independently at each period.

In Python, for the bundled PREM data, `load_prem_spherical` returns spherical nodes for
internal EFT and `load_prem_flat` returns nodes flattened once for a flat solve.
Both extend the upper crust to the surface. Their keyword-only controls include
`max_depth_km=500.0` and `max_spacing_km=10.0`. The spherical loader
defaults to the paper policy. Use `load_prem_flat(wave="Rayleigh")` for
a single wave. Set `geometry=` for a different spherical policy at radius
6371 km, or `density_exponent=-2.275` to reproduce the **old PREM loader**.
This historical direct $q$ is distinct from both Legacy BA97 and CPS.
Specifying both options is an error. The mantle-side node at the core boundary (2,891 km in bundled PREM)
can supply the halfspace. A deeper cutoff raises `ValueError`.

The inversion PREM loaders accept `refinement_policy=GridRefinementPolicy("spherical_cps")`
in place of `geometry=`. Use spherical nodes for joint Rayleigh and Love
inversion. The `shallow_reference` validation fixture retains its historical
direct $q=-2.275$. Rebuild spherical inversion caches after changing the EFT.

### Gravity correction

Start from a gravity-free Rayleigh solution on a flat layer-cake model.
Both corrections reject a solution with CPS speed corrections already applied.
The first-order shifts estimate `delta_c = c(g) − c(0)` and, where available,
`delta_u = U(g) − U(0)`. Add a shift to the reference prediction or subtract
it from an observation. Both functions take a finite, nonnegative downward
acceleration (`gravity=9.80665e-3` km/s²) constant over the selected region
(`"solid"` by default, `"fluid"` or `"all"`).

#### Analytical phase shift

In C++ and Python, `compute_gravity_phase_correction` returns a
`GravityPhaseCorrection`. It uses the saved mode at one frequency. It reuses
the reference group speed when available and otherwise computes it by AD at
that root. `phase_velocity` and `group_velocity` are reference speeds in km/s.
Only `delta_c` is a correction. The input solution is unchanged.

```python
import numpy as np
import disper26 as d26

water = d26.create_fluid_parameters(1.5, 1.03)
crust = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
mantle = d26.create_isotropic_parameters(4.5, 8.0, 3.3)
model = d26.create_layer_cake_model([water, crust], [3.0, 20.0], mantle)
ref = d26.compute_dispersion(model, period=100.0)
kg = d26.compute_gravity_phase_correction(ref, region="all")
c_uniform = kg.phase_velocity + kg.delta_c

g_layers = np.array([0.00980, 0.00981])
g_halfspace = 0.00990
delta_profile = (np.dot(kg.layer_coefficients, g_layers)
                 + kg.halfspace_coefficient * g_halfspace)
c_profile = kg.phase_velocity + delta_profile
```

The C++ call is `disper26::api::compute_gravity_phase_correction(ref, 9.80665e-3, "all")`.
The result records `gravity` and `region`. All integrated coefficients are in
seconds and independent of those two arguments. Reuse them only for the
same model, mode and frequency.

| Field | Contribution |
|---|---|
| `layer_coefficients` | One value per finite input layer, top to bottom. Python returns a NumPy copy. |
| `fluid_coefficient` | All fluid layers, zero on land |
| `solid_layers_coefficient` | Finite solid layers |
| `halfspace_coefficient` | The decaying solid tail integrated to infinite depth |
| `solid_coefficient` | Finite solids plus the halfspace, used for `"solid"` |
| `total_coefficient` | Fluid plus all solids, used for `"all"` |

The example assigns a separate constant acceleration to each layer and one
to the halfspace. The coefficients already include depth integration.
Do not multiply by thickness again. After an explicit Earth-flattening
transformation, supply accelerations in the flat coordinates. The operation
does not transform gravity. Spherical models, GRID models and solutions
with the CPS spherical correction applied are unsupported.

`get_capabilities` lists `gravity_phase_correction` with method `analytical`
in these two interfaces. The [energy consistency check](energy_integral.md#analytical-phase-sensitivity)
compares the energy and reference group speeds at the saved root. It can
fail in very slow sediments or when the root is imprecise, even for a
verified mode. A failure raises `numerical_failure` without switching methods.
If you used a loose `root_tolerance`, recompute the reference solution with
a tighter tolerance before retrying.

Passing this check does not guarantee the relative accuracy of individual
layer or halfspace coefficients. The result carries `convergence="not_evaluated"`.
The error of the linear approximation is unknown. Self-gravity is outside
the model.

#### Sampled phase and group shifts

`compute_gravity_correction` uses `num_sub_layers=40` subdivisions per layer
and a relative angular-frequency step of `domega_relative=0.005` by default.
These are arguments to this call, independent of `Options.num_sub_layers`.
Check convergence by varying both parameters on the target model, even
when using the defaults. The result
reports the original velocities and `delta_c` and `delta_u` separately.
The sampled [gravity integral](energy_integral.md#rayleigh-gravity-post-correction)
ends at the top of the halfspace. For `region="solid"` or `"all"`, extend the stack
with identical halfspace material until both corrections converge over the
period range of interest.

### Direct Cowling Rayleigh dispersion

For a single period, C++ and Python can solve the dispersion equation with background
gravity in the selected media. Use this operation when you need both speeds
from the loaded equation. The usual workflow with an ordinary solution and
an optional [first-order shift](#gravity-correction) remains available.
Do not add a gravity shift to the direct speeds.

```cpp
#include <disper26/api.hpp>
#include <iostream>

int main() {
    using namespace disper26::api;
    const auto crust = create_isotropic_parameters(3.2, 5.8, 2.7);
    const auto mantle = create_isotropic_parameters(4.5, 8.0, 3.3);
    const auto land = create_layer_cake_model({crust}, {20.0}, mantle);
    const auto r = compute_dispersion_cowling_rayleigh(land, 100.0);
    if (r.diagnostics.status == "ok")
        std::cout << r.phase_velocity << " " << r.group_velocity << "\n";
    else
        std::cerr << r.diagnostics.missing_reason << "\n";
}
```

Arguments after `model` and `period` (s) default to `reference_mode=0`,
`gravity=9.80665e-3` km/s² downward and `region="solid"`. The region selects
where gravity acts. All layers remain in the wave calculation.

| Region | Where gravity acts under a uniform ocean | Where gravity acts on land |
|---|---|---|
| `"solid"` | All solids including the halfspace | All solids |
| `"fluid"` | All water layers only | Nowhere, with a warning in `diagnostics.messages` |
| `"all"` | Water and all solids | Same as `"solid"` |

Python takes keyword-only arguments after `model`. The same loop can
evaluate sea and land sites with gravity applied only to the water.

```python
import disper26 as d26

water = d26.create_fluid_parameters(1.5, 1.03)
crust = d26.create_isotropic_parameters(3.2, 5.8, 2.7)
mantle = d26.create_isotropic_parameters(4.5, 8.0, 3.3)
sea = d26.create_layer_cake_model([water, crust], [3.0, 20.0], mantle)
land = d26.create_layer_cake_model([crust], [20.0], mantle)

for model in (sea, land):
    r = d26.compute_dispersion_cowling_rayleigh(model, period=100.0, region="fluid")
    if r.diagnostics.status == "ok":
        print(r.phase_velocity, r.group_velocity)
    else:
        print(r.diagnostics.missing_reason)
    print(r.diagnostics.messages)
```

At sea the water loads the gravity-free solid. On land the call solves
the dry free-surface problem with zero gravity. The result retains the
requested `gravity` and `region`. The dry warning stays in the messages.
A successful call keeps `status="ok"` and raises no `ConvergenceWarning`.
An unresolved root still gives `"missing"`. To measure the fluid effect, subtract
a second direct solution at zero gravity only when both calls succeed.
Each region requires its own solve. The direct shifts need not add up.

The function uses a private copy of a gravity-free flat layer-cake model
with `gravity_internal_scale=1` and `gravity_surface_scale=0` (the defaults).
Other scales raise `unsupported`. A single `gravity` applies throughout
the selected region, so the direct solver cannot represent variation with depth.
It accepts a bare solid halfspace, isotropic
and stable VTI solids, and one or more identical acoustic water layers at
the top. The direct propagator uses one [whole-layer update](compound_matrix.md#3-whole-layer-cowling-propagation)
per finite solid, without subdivision or retry. The preceding gravity-free
mode count can use internal substeps.

Flatten spherical models explicitly for Rayleigh waves and supply gravity
in the flat coordinates. Check water uniformity **after** flattening.
Initially identical water layers can acquire different properties at
different depths. Both speeds refer to the flat model, even for
`spherical_cps`. The direct solver applies no CPS speed correction and
`apply_cps_spherical_correction` cannot take a `CowlingRayleighResult`.
A Q-corrected model retains its period restriction. Self-gravity and
the external gravity wave are outside this operation.

`CowlingRayleighResult` records `period`, `reference_mode`, `gravity` and
`region` as supplied. It cannot serve as a saved `ModeSolution` for subsequent
operations.

- The zero-based `reference_mode` identifies the **gravity-free** root.
  On success, `reference_phase_velocity` and `reference_mode_verified`
  describe that root. The local search checks neighboring ordinary modes.
  It cannot verify the loaded mode number or track a branch across calls.
  Even at zero applied gravity, `diagnostics.mode_verified` stays false.
- `phase_velocity` and signed `group_velocity` are in km/s. The C++ example
  gives about 4.05484 and 3.98238 km/s. `residual` is the absolute normalized
  secular value. `local_evaluations` counts determinant trials and excludes
  the ordinary lookup and final differentiation. The reference search
  does not populate `diagnostics.mode_count_evaluations`. Its default
  zero gives no measure of the search cost. Diagnostics report
  `method="cowling_local"` and `convergence="not_evaluated"`. The residual
  does not estimate speed error.
- For `status="missing"` all three speeds and the residual are NaN, both
  verification flags are false and the trial count is retained. Inspect
  `diagnostics.messages` and `diagnostics.missing_reason`.

| Missing reason | Interpretation |
|---|---|
| `reference_not_found` | No ordinary mode found below the search cap |
| `reference_unverified`, `neighbor_unverified` | The ordinary target or a neighbor could not be verified |
| `window_untrapped` | The upper edge of the search interval reaches the halfspace trapping limit, even if the root itself could remain trapped |
| `no_local_crossing` | No crossing was found in the local interval |
| `ambiguous_match` | The search could not form a usable interval or isolate a single crossing. One possible cause is a reference speed at or below the water critical speed $g_{\mathrm{fluid}}/\omega$. |
| `precision_unresolved` | A propagation, residual or derivative check failed |

These outcomes leave the existence of a physical wave at finite gravity
open. Very slow layers and closely spaced branches can defeat the local
match. See [numerical limits](compound_matrix.md#32-numerical-limits).
Materials with nonzero gravity, unstable VTI solids and water with nonacoustic
stiffnesses raise `Error` with code `invalid_argument`.
Unsupported models such as GRID, spherical geometry,
buried fluids and stratified water raise `unsupported`. Unexpected numerical
failures raise `numerical_failure`. For example, an extremely small positive
gravity can fall below the normal floating-point range during halfspace
scaling. Use `gravity=0` for an unloaded calculation.

In C++ and Python, `get_capabilities` lists `dispersion_cowling_rayleigh`
with method `cowling_local`. A supported model passes the structural
checks. The call can still return `missing` for a particular period,
reference mode or gravity. C and Fortran omit this operation.

## C++, C and Fortran

### Native EFT calls

- C++ uses `Geometry{"spherical_cps"}`, `earth_flattening_transformation(model, "Love")`
  and `apply_cps_spherical_correction(solution)`. The last function also takes
  a `DispersionCurve`. Inspect `model.data().eft` and `solution.eft()`.
- In C, initialize `d26_api_geometry g` with `d26_api_default_geometry(&g)`.
  Set `g.kind` to `D26_API_SPHERICAL_BA97`, `D26_API_SPHERICAL_CPS` or
  `D26_API_SPHERICAL_BA97_LEGACY`. Keep `g.flattening_exponent` at NaN for the
  preset. A zero-initialized field fixes $e=0$. Use
  `d26_api_earth_flattening_transformation_for_wave` for wave-specific nodes
  or layers. The original function accepts wave-independent settings.
  `d26_api_apply_cps_spherical_correction` and
  `d26_api_apply_cps_spherical_correction_curve` return new handles.
  `d26_api_model_info` and `d26_api_solution_info` expose `eft.policy` and
  `eft.wave` as strings and the remaining `eft.*` fields as scalars.
- In Fortran, set `geometry%kind='spherical_cps'` on a `model_geometry`
  and leave `geometry%flattening_exponent` unallocated for the preset.
  Use `call earth_flattening_transformation(earth,flat,status,wave='Love')`
  and `call apply_cps_spherical_correction(input,output,status)` for a solution
  or curve. Obtain `eft.q` with `call solution%info(info,status)` followed
  by `call info%scalar('eft.q',q,status)`. Check the status after each call.

### Native examples

Build and run the two-layer C11 and Fortran examples using the [installation guide](install.md#install-and-use-the-native-libraries).

For C++, include `<disper26/api.hpp>`. Projects using `add_subdirectory` can link the in-tree CMake target `disper26::api`.
The public header has no Eigen or Python dependency. The target can be
used independently of the legacy `disper26_lib`.

```cpp
#include <disper26/api.hpp>
int main() {
    namespace d26 = disper26::api;
    d26::MaterialArrays parameters;
    parameters.vs = std::vector<double>{3.0, 4.5};
    parameters.vp = std::vector<double>{5.2, 8.0};
    parameters.rho = std::vector<double>{2.5, 3.3};
    auto model = d26::create_model({0.0, 10.0}, "layer_cake", parameters);
    auto solution = d26::compute_dispersion(model, 5.0);
    auto kernels = d26::compute_kernels(solution, "velocity_iso");
    return kernels.parameters.empty();
}
```

In C, use `d26_api_*` from `api_c.h`. `d26_api_create_model` accepts depths
and a column-major component-by-point matrix. Its three input parameterization
names and component orders are Vs,Vp,Rho
for `isotropic`, rho,vph,vpv,vsh,vsv,eta for `velocity_vti` and A,C,F,L,N,Rho
for `stiffness`. Pass NULL for layer-cake interpolation. Enumerate result
fields and query their sizes before copying them. Complex data use separate
real and imaginary arrays. Errors use a caller-owned buffer. After a successful
call, inspect diagnostics for numerical convergence.

In Fortran, `use disper26_api` and link `disper26::fortran`. Models, solutions
and results are derived types. Pass `status` to each operation. Fortran
arrays, curve solutions, parameters, interfaces and nodes are one-based.
Modes, refinement levels and raw field keys such as `capability.0.operation`
are zero-based in every language. Copy Fortran handles and enclosing types by
assignment. For an allocatable copy, allocate the destination and then assign
to it. Sourced allocation (`allocate(copy, source=original)`) bypasses the
handle's reference-counted assignment. For example, call
`create_model(depths, "layer_cake", model_out, status, vs=vs, vp=vp, rho=rho)`.
For GRID add `interpolation="stiffness"` or `"velocity"`. See
[the Fortran API test](../tests/test_api_fortran.f90) for assignment and lifetime.

<a id="fortran-lowlevel"></a>

### Low-level Fortran calls

With the same CMake target, `use disper26_lowlevel` gives access to the
flat-model procedures also available through `use disper26`. Both modules
share `physical_parameters`, the root search, group velocity, H/V, GRID
dispersion routines and integer status codes. The high-level API uses
`material` and `api_status`. To use both constructors, rename the low-level
function locally and keep the high-level subroutine name.

```fortran
use disper26_api, only: material, api_status, create_isotropic_parameters
use disper26_lowlevel, only: c_double, physical_parameters, make_layer => create_isotropic_parameters
implicit none
type(material) :: solid
type(api_status) :: status
type(physical_parameters) :: layer
layer = make_layer(3.2_c_double, 5.8_c_double, 2.6_c_double)
call create_isotropic_parameters(3.2_c_double, 5.8_c_double, 2.6_c_double, solid, status)
```

The [mixed-import test](../tests/test_fortran_lowlevel.f90) shows how to pass
layers between both low-level paths and check a root search in rad/s.

## Implementation and verification

`api_backend.hpp` contains the computational adapters formerly in the Python
bindings. The [core headers](../src/core/) prepare models, retain solution
data, verify saved roots and manage diagnostics. `api_impl.hpp` and
`api_related_impl.hpp` dispatch operations to the [P-SV](../src/psv/) and
[SH](../src/sh/) solvers. The [sampled correction](../src/gravity/correction.hpp)
and [analytical phase shift](../src/gravity/phase_correction.hpp) share
[reference checks](../src/gravity/reference.hpp). The [direct calculation](../src/gravity/cowling_dispersion.hpp)
looks up the ordinary root and its neighbors for each call.
`api_python.hpp` and `api_c.cpp` convert types.
Fortran delegates to the C ABI. The inversion and long-period Taylor surrogate modules use the same
numerical implementation through their own adapters, parameterization and cache
contracts. Full-AD Hessian work dimensions are thread-local. Parallel tests
compare with serial results using the original formulas and operation order.

First follow the [development and native verification steps](../README.md#verification) to install the build and test dependencies and build the Fortran-enabled targets in `build-native`. The API checks can then be run separately.

```bash
python setup.py build_ext --inplace
python -m pytest -q tests/python/test_public_api*.py tests/python/test_model_arrays.py tests/python/test_cowling_rayleigh_api.py
(cd build-native && ctest -R 'public_api|fortran_|gravity_phase_api|cowling_rayleigh_api' --output-on-failure)
```

## Reusing workspace capacity

Pass `context=disper26.create_dispersion_context()` to `compute_dispersion` or
`compute_dispersion_curve`, retaining the context for subsequent calls.
Each call repopulates its arrays from the model. Roots, mesh contents and
predictions are specific to the call. Previously returned results own their
data. Concurrent calls on one context serialize, so create one per worker
for parallel work. A context is reusable after failure.

C++ provides a move-only `DispersionContext` and overloads. C provides
`d26_api_dispersion_context`, creation, retain/release and `*_with_context`
operations. Fortran provides `dispersion_context` and an optional `context`
argument. Assignment shares ownership. Existing C structures and calls retain
their signatures. An uninitialized context is an error.

```python
context = d26.create_dispersion_context()
first = d26.compute_dispersion_curve(model, periods=[8., 10.], context=context)
second = d26.compute_dispersion_curve(model, periods=[12., 14.], context=context)
# first remains usable after the second calculation or context destruction.
```

The context retains capacity for each GRID level's layer arrays, interpolation
arrays and Romberg tables. Destroy the context to release this memory after a
large model. In C/C++, keep the context alive and in place while a call uses
it. In Fortran, create contexts separately for independent workspaces.

## Migration from the seabed gravity option

The solver enforces continuity of normal displacement and Lagrangian normal
traction at the seabed. The former `gravity_seabed_scale` option introduced
an unverified additional traction jump. Remove the `seabed_scale` keyword
or sixth positional argument from low-level Python `create_fluid_parameters`
calls. Remove the `gravity_seabed_scale` keyword or tenth positional argument from
`Material` and any assignment to the removed field. Calculations that used
a zero scale retain their previous numerical behavior.

Recompile C++, C and Fortran clients for the nine-component material type.
In the C API, `model_info.materials` has nine rows in column-major order
and `halfspace` has nine elements. Both use the order `rho, A, C, F, L, N,
gravity, gravity_internal_scale, gravity_surface_scale`. The three remaining
gravity fields retain their meanings.
