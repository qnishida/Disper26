# Disper26 practice examples

Examples 1–3 use the high-level Python API (`import disper26 as d26`) for
dispersion, eigenfunctions, sensitivity kernels and Hessians. Example 4 uses
the low-level Python module for seabed compliance. Examples 5–7 return to
the high-level API for gravity and seabed warnings. All inputs are included.
A [Japanese edition](../example_jp/README.md) is available.

## Setup

Prepare a dedicated Python environment and the native dependencies as described
in the [installation guide](../docs/install.md). From the repository root,
install Disper26 and the dependencies for testing the examples, including pytest:

```sh
python -m pip install '.[test]'
```

Rebuild the extension after changing its source. See the [verification
instructions](../README.md#verification) for build and regression commands.

## 1. Model construction and dispersion curves

```sh
python -m examples.basic_dispersion
```

[basic_dispersion.py](basic_dispersion.py) computes fundamental-mode
(`mode=0`) Rayleigh and Love phase velocities at periods from 2 to 20 s in
0.5 s steps. Both models have a 10 km layer over the same isotropic half-space.
In the isotropic layer, $V_S = 3.00$ km/s. In the VTI layer, only $V_{SH}$
increases, to 3.15 km/s. Both layers have $V_{SV} = 3.00$ km/s,
$V_{PH} = V_{PV} = 5.20$ km/s, $\eta = 1$ and density 2.5 g/cm³.

![The Rayleigh curves coincide. The VTI Love curve lies above the isotropic Love curve, with a smaller gap at long periods.](../docs/figures/examples/dispersion.png)

Changing only $V_{SH}$ affects Love waves, so one Rayleigh curve represents
both models. At 5 s the Love phase velocity rises from 3.184 to 3.339 km/s.
At 20 s the difference is 0.040 km/s. Markers are spaced 1 s apart.

Run `python -m examples.tracking_options` for the [tracking example](tracking_options.py).
It starts at the longest period, sets an initial speed range and uses
`on_violation="fallback"` to recover from tracking failures. Results follow
the input order.

With `verify="endpoints"`, `mode verified: False` at an interior period means
the index was left unchecked. The calculation can still succeed. Verified
endpoints alone cannot rule out a change of mode in between. Use
`verify="every"` to check every period. See the [shared API guide](../docs/public_api.md).

### Rayleigh eigenfunctions at 8 s

At the 8 s point on the isotropic Rayleigh curve, the displacement extends
well below the layer. To sample it to 30 km, give the 10–30 km interval and
the underlying half-space identical properties. The only material boundary
is at 10 km.

```python
import disper26 as d26

model = d26.create_model([0., 10., 30.], kind="layer_cake", vs=[3., 4.5, 4.5],
                         vp=[5.2, 8., 8.], rho=[2.5, 3.3, 3.3])
solution = d26.compute_dispersion(model, period=8., wave="Rayleigh", mode=0)
profile = d26.compute_eigenfunctions(solution, num_sub_layers=40)
ur, uz = profile.components["ur"], profile.components["uz"]
```

![At 8 s the horizontal displacement changes sign near 3.8 km. The vertical displacement decays to 2.7% of its surface value at 30 km.](../docs/figures/examples/rayleigh_eigenfunctions.png)

Both components are normalized by the surface vertical displacement (`uz[0]`),
preserving their signs and relative amplitudes. The horizontal component changes
sign near 3.8 km. The vertical component falls to 36% of its surface value at
the 10 km boundary (dotted line) and to 2.7% at 30 km. The horizontal phase
factor $i$ is implicit in `ur`. See the [eigenfunction conventions](../docs/eigen_function.md).

To regenerate both PNGs, install Matplotlib in your example environment and
run the [plotting script](plot_layered_model.py) from the repository root.

```sh
python -m pip install matplotlib
python -m examples.plot_layered_model docs/figures/examples
```

### One spherical Layer-cake model for both waves

This example prints the solid density exponent and two phase speeds in km/s.
The solver uses one flat layer per input layer. For each wave the direct and
explicit calculations give the same speed. Use the original spherical model
for derivatives with respect to spherical inputs. See the
[Earth flattening transform (EFT) settings](../docs/public_api.md#eft-policies)
and the [optional velocity correction from Computer Programs in Seismology (CPS)](../docs/public_api.md#optional-cps-velocity-correction).

```python
import disper26 as d26

earth = d26.create_model(
    [0., 20., 70.], kind="layer_cake", geometry=d26.Geometry("spherical_ba97"),
    vs=[3.2, 3.7, 4.6], vp=[5.8, 6.5, 8.1], rho=[2.6, 2.9, 3.4],
)
for wave in ("Rayleigh", "Love"):
    direct = d26.compute_dispersion(earth, wave=wave, period=100.)
    flat = d26.earth_flattening_transformation(earth, wave=wave)
    explicit = d26.compute_dispersion(flat, wave=wave, period=100.)
    print(wave, direct.eft.q, direct.phase_velocity, explicit.phase_velocity)
```

## 2. Gradient model and convergence diagnostics

```sh
python -m examples.gradient_convergence
```

[gradient_convergence.py](gradient_convergence.py) uses
`kind="grid"` and `interpolation="stiffness"` to linearly interpolate
stiffness and density between depth nodes.
It varies `Options.max_steps`, the highest allowed Romberg level
(`max_steps=5` allows levels 0 through 5). It prints phase velocity, the accepted
level, estimated relative error and convergence status. The small level cap
intentionally shows an unconverged result. The table reports the status, so
the example suppresses duplicate `ConvergenceWarning` messages. The error
estimate measures the change in extrapolated phase velocity. An independent reference solution would be needed to measure the actual error.

## 3. Sensitivity kernels and the Hessian

```sh
python -m examples.kernels_hessian
```

[kernels_hessian.py](kernels_hessian.py) computes the phase-velocity gradient
and Hessian with `basis="velocity_iso"`. It selects the upper layer's Vs from the
returned parameter axis, holds Vp and density fixed, and compares first- and
second-order Taylor predictions with a fresh forward calculation. The
improvement shown here applies to small perturbations on the same mode.
The Hessian diagnostics report `not_evaluated` when the method has no
independent error estimate.

## 4. Seabed compliance

```sh
python -m examples.seabed_compliance
```

[seabed_compliance.py](seabed_compliance.py) uses a 3 km ocean above
0.8 km of sediment, 12 km of crust and a mantle halfspace. It follows
the external gravity wave at 100 s with gravity in the water only. For
the Rayleigh wave at 10 s it finds a coupled root with gravity turned off.
Both calls use the experimental [disper26.lowlevel.compliance](../docs/lowlevel_api.md#seabed-compliance) module.

The example prints signed D/P and its derivative with respect to Vs at
fixed Vp and density. The rows at 0.8 and 12.8 km below the bed appear
twice because the kernel has a value on each side of the interface.
In `layer_index`, sediment is layer 1, crust is 2 and mantle is −1.
Their `layer_kernels` rows are 0, 1 and 2, respectively, because the
integrals exclude water. The sediment derivative integrated over its
full thickness is +0.100976 s/GPa for the external wave and −0.004056 s/GPa
for the Rayleigh wave. These signs apply to the specified modes and periods.

<a id="gravity-examples"></a>

## 5. First-order gravity correction

```sh
python -m examples.gravity_phase_correction
```

[gravity_phase_correction.py](gravity_phase_correction.py) starts with the
gravity-free Rayleigh fundamental mode at 100 s. The model has 3 km of water,
20 km of crust and a mantle halfspace.

- **Uniform gravity.** Pass `region="all"` to include all three media.
  The default `"solid"` excludes water. Add `delta_c` to the reference
  `phase_velocity` **once**.
- **Layer-dependent gravity.** Multiply each entry in `layer_coefficients`
  (s) by the local gravity (km/s²) and sum the shifts. The array includes
  water and all other finite layers. Add the halfspace contribution using
  `halfspace_coefficient` and the gravity in the halfspace.

## 6. Direct Cowling dispersion

```sh
python -m examples.cowling_rayleigh
```

[cowling_rayleigh.py](cowling_rayleigh.py) solves for phase and signed group
speeds with gravity. Compare the sea case with example 5 at the same period
and uniform gravity of 0.00980665 km/s² (`region="all"`).

| Calculation | Phase speed (km/s) |
|---|---:|
| Gravity-free reference | 4.050581 |
| First-order prediction | 4.047010 |
| Direct Cowling solution | 4.045996 |

Here the first-order shift is −0.003571 km/s and the direct shift is
−0.004585 km/s. They differ by about 22% of the magnitude of the direct
shift. This difference does not measure numerical error. Use the first-order
coefficients to examine layer contributions and the direct solver to obtain
phase and group velocities at the specified gravity.

The direct speeds already include gravity. Only the gravity-free reference
has a verified mode index. If `diagnostics.status` is `"missing"`, the
reference phase speed and both direct speeds are NaN and unusable.
Check `diagnostics.missing_reason` to find out why the match failed.
The wave may still exist.

The example also tests a land model with the ocean removed. On land,
`region="fluid"` applies zero gravity while preserving the requested value in
`result.gravity`. Check `diagnostics.messages` even when `status` is `"ok"`.
See the [direct solver limits](../docs/public_api.md#direct-cowling-rayleigh-dispersion).

<a id="bed-warning"></a>

## 7. When a verified mode has an uncertain speed

```sh
python -m examples.seabed_warnings
```

[seabed_warnings.py](seabed_warnings.py) uses a slow layer beneath a faster
cap at a period of 4 s. Expect a `ConvergenceWarning`. The solver verifies
the mode index across a narrow interval, but the seabed mismatch exceeds
the limit. Neither the mismatch in ppm nor the interval width bounds the
speed error.

When `solution.warning_reason` is `"bed_residual_exceeded"`, check which
outputs you can use.

- **Phase velocity** is finite at the lower end of the root interval.
  `d26.compute_mode_count(solution)` returns the requested index, but
  phase velocity still has convergence status `"not_converged"`.
- **H/V** is missing even if requested.
- **Group velocity** may be missing. Check
  `solution.diagnostics.availability["group_velocity"]`. An available
  value passed a stability check at the two endpoints. Its accuracy remains uncertain.
- **Derived calculations** such as eigenfunctions, energy integrals,
  derivatives and gravity corrections reject this solution.

To isolate the seabed check, the example requests only phase speed in
strict mode and catches `not_converged`. Group velocity and Rayleigh H/V
would fail strict mode even for a well-resolved root.
See [seabed residual warnings](../docs/public_api.md#seabed-residual-warnings).

## Check the examples

```sh
python -m pytest -q tests/python/test_examples.py
```

These tests run the same calculations and check the velocity ranges, requested
convergence and improvement in the second-order prediction. They check the
integrated sediment derivative against fresh solutions with perturbed Vs.
The full Python regression suite includes these checks and the tests for
gravity shifts, direct speeds and warning diagnostics. For historical data
and figure reproduction, see the [paper guide](../paper/README.md).

<a id="advanced"></a>

## Advanced usage

The [shared API guide](../docs/public_api.md) describes outputs, derivative
coordinates and supported operations. The [low-level API guide](../docs/lowlevel_api.md)
gives direct calls for individual methods. Inversion has a separate entry
point, `disper26_inv.ForwardEngine`, which also uses SciPy. Install its
dependencies with `python -m pip install '.[inversion]'`. See
[engine.py](../inversion/disper26_inv/engine.py) for the implementation and
[model.py](../inversion/disper26_inv/model.py) for parameterization.
