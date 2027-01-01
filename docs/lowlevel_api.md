# Diagnostics with the low-level Python API

[Japanese edition](../docs_jp/lowlevel_api.md)

For routine dispersion, sensitivities and Hessians, use the high-level API
(`disper26`) with a model or a stored solution. See the [practice examples](../examples/README.md).

Use `import disper26.lowlevel as ll` for explicit layers, frequencies and
roots. Import the features you need with `from disper26.lowlevel import psv, sh`
or `from disper26.lowlevel import compliance`. Each name below refers to
the same function or type as in the original `disper26py` extension.

| Import | Available operations |
|---|---|
| `ll` | `PhysicalParameters`, `create_isotropic_parameters`, `create_fluid_parameters`, `create_vti_layer_from_depth` |
| `ll` | `search_roots`, `compute_mode_count`, `compute_group_velocity_ad`, `compute_hv_ratio` |
| `psv` | `compute_layer_matrix_p_sv`, `compute_eigenfunctions_rayleigh` |
| `sh` | `compute_layer_matrix_sh`, `compute_eigenfunctions_love` |
| `compliance` | Experimental `compute_kernels_variational_layer_cake` for both seabed branches |

The full extension remains available as `import disper26py as d26_lowlevel`.
Use it for GRID, derivatives, energy integrals and additional diagnostics.
You can pass low-level materials between both paths. The high-level
`disper26.Material` is a separate type.
Use `*_layer_cake` in new code. The corresponding `*_pancake` aliases retain
their arguments and defaults.

Run the Python blocks in sections 1–8 in order in a fresh session.
`alpha_v` ($V_{PV}$) and `alpha_h` ($V_{PH}$) are the P-wave speeds for
vertical and horizontal propagation, respectively. For horizontally propagating
S waves in a VTI solid, `beta_v` ($V_{SV}=\sqrt{c_{44}/\rho}$) is the speed
for vertical polarization and `beta_h` ($V_{SH}=\sqrt{c_{66}/\rho}$) is the
speed for horizontal polarization. Model arrays, including
`depth`, `rho` and `eta`, are indexed by layer or node. Depth and thickness
are in km, velocity in km/s, density in g/cm³ and stiffness in GPa.

| Operation | Period or frequency argument |
|---|---|
| Layer-cake root search, single-period values, kernels and Hessians | `omega` [rad/s] |
| Layer-cake and GRID `compute_dispersion_curve_*` | `periods` [s] |
| `compute_dispersion_romberg*`, `compute_kernels_ad_grid*`, `compute_frequency_curvature_ad_grid`, GRID interface derivatives | `period` [s] |
| `compute_kernels_variational_grid`, `compute_hessian_ad_grid`, `compute_hessian_variational_ad_*_grid*` | `freq` [Hz] |

Use `omega = 2π / period` and `freq = 1 / period`.

1. [Prepare the inputs](#lowlevel-model)
2. [Roots and mode counts](#lowlevel-roots)
3. [Batch dispersion curves](#lowlevel-curves)
4. [Group velocity, H/V, eigenfunctions and integrals](#lowlevel-observables)
   - [Seabed compliance](#seabed-compliance)
5. [Sensitivity kernels](#lowlevel-kernels)
6. [Phase-velocity Hessians](#lowlevel-hessian)
7. [Interface-depth derivatives](#lowlevel-interface)
8. [Earth flattening and Q correction](#lowlevel-eft-q)

<a id="lowlevel-model"></a>

## 1. Prepare the inputs

Supply the shallower depth first to `create_vti_layer_from_depth`.
Python returns the absolute depth difference. Fortran uses
`bottom_depth - top_depth`.

```python
import math
import numpy as np
import disper26.lowlevel as ll
import disper26py as d26_lowlevel

# Isotropic material: create_isotropic_parameters(vs, vp, rho)
layer_solid = ll.create_isotropic_parameters(3.2, 5.8, 2.6)
half_space = ll.create_isotropic_parameters(4.5, 8.0, 3.3)

# Fluid layer: create_fluid_parameters(vp, rho)
ocean_water = ll.create_fluid_parameters(1.5, 1.0)

# Arguments: A, C, F, L, N (GPa), density (g/cm³), top and bottom depth (km).
vti_layer, thick = ll.create_vti_layer_from_depth(
    20.0, 20.0, 8.0, 4.0, 4.0, 2.5, 0.0, 10.0
)

# Only the finite layers go into the layer and thickness lists.
layers = [layer_solid]
thicknesses = [15.0]

# GRID inputs in the low-level representation
depth = [0.0, 10.0, 30.0, 30.0, 100.0]
rho = [2.5, 2.7, 2.9, 3.3, 3.4]
alpha_v = [5.5, 6.0, 6.5, 8.0, 8.1]
beta_v = [3.2, 3.5, 3.8, 4.5, 4.6]
is_disc = [False, False, True, False, False]  # Shallow side at 30 km
grid_params = [ll.create_isotropic_parameters(b, a, r)
               for b, a, r in zip(beta_v, alpha_v, rho)]
# In this isotropic example, VPH = VPV and VSH = VSV.
alpha_h = list(alpha_v)
beta_h = list(beta_v)
eta = [1.0] * len(depth)
```

<a id="lowlevel-roots"></a>

## 2. Roots and mode counts

Use `"Rayleigh"` or `"Love"` and a positive `n_search`. In `disper26.lowlevel`,
`search_roots`, `compute_mode_count`, `compute_group_velocity_ad` and
`compute_hv_ratio` select Love waves only for `"Love"` and `"love"`. Other spellings, including `"LOVE"`, select Rayleigh waves.
Python's `search_roots` treats a nonpositive `n_search` as one interval.
The low-level Fortran search rejects unknown wave names and nonpositive counts.

To evaluate the residual at a trial phase speed, call
`disper26py.compute_dispersion_value(layers, thicknesses, half_space, omega, c, wave_type)`.
Pass angular frequency (rad/s) before speed (km/s). Both are positional floats.

For ordinary Rayleigh waves under a uniform, gravity-free ocean, one
water layer suffices. The solver [matches at the seabed](fluid_layers.md#matching-a-uniform-acoustic-ocean-at-the-seabed)
and reports the signed weighted mismatch in ppm. The scale includes 0.6 times the solid horizontal
displacement in traction units. The surface diagnostic in `get_rayleigh_minors`
is unchanged. A small mismatch alone cannot certify a root. Check the sign
and the mode count on both sides, especially near a vertical displacement node.

```python
period_layer_cake = 5.0  # s
omega = 2.0 * math.pi / period_layer_cake

# The last four positional arguments are c_min, c_max, n_search and wave_type.
roots_rayleigh = ll.search_roots(
    layers, thicknesses, half_space, omega, 2.0, 4.4, 200, "Rayleigh"
)
roots_love = ll.search_roots(
    layers, thicknesses, half_space, omega, 3.2, 4.4, 200, "Love"
)
if not roots_rayleigh or not roots_love:
    raise RuntimeError("No roots found. Check the model and velocity range.")
c_rayleigh = roots_rayleigh[0]
c_love = roots_love[0]

# Check the count jump across the fundamental root of this simple model.
delta_rel = 3e-4  # Relative half-width used in the branch check
for wave, cp in (("Rayleigh", c_rayleigh), ("Love", c_love)):
    counts = [ll.compute_mode_count(
        layers, thicknesses, half_space, omega, cp * (1.0 + sign * delta_rel), wave
    ) for sign in (-1, 1)]
    assert counts == [0, 1], (wave, counts)

# The legacy continuous count is a diagnostic. Its integer part is unreliable as a mode index.
cont_mode = d26_lowlevel.compute_continuous_mode_count(
    layers, thicknesses, half_space, omega, c_rayleigh, "Rayleigh"
)
```

Rounding can affect a count evaluated exactly at the root. Adjust the window
and check the branch when nearby roots could fall in the same interval.
The sign-change scan in `search_roots` can also miss roots. For branch-specific
GRID calculations use `branch` in section 5 or the
[ForwardEngine example](../examples/README.md#advanced). See
[mode counting](mode_counting.md) for diagnostics.

<a id="lowlevel-curves"></a>

## 3. Batch dispersion curves

These `disper26py` batch functions share numerical kernels with the
[shared API examples](../examples/README.md) and have their own search and
prediction controls. The shared API's `predictor` and `verify_mode` options
are unavailable here. Supply positive, finite, strictly increasing or
decreasing periods. The C++ batch releases the GIL, allowing independent
models to run in Python threads. Tracking within each curve is sequential.

```python
periods = [2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0]

# Batch calculation for the layer-cake model
layer_cake_curve = d26_lowlevel.compute_dispersion_curve_layer_cake(
    layers, thicknesses, half_space,
    periods=periods, wave_type="Rayleigh", branch=0,
    c_min=2.0, c_max=4.4, verify_branch=True
)
c_layer_cake = layer_cake_curve["phase_velocities"]

# Velocity-interpolated GRID using the arrays from section 1
grid_curve = d26_lowlevel.compute_dispersion_curve_romberg_grid_velocity_vti(
    depth, rho, alpha_h, alpha_v, beta_h, beta_v, eta,
    is_disc, periods, wave_type="Rayleigh", c_guess=3.5, branch=0
)
c_grid_velocity = grid_curve["phase_velocities"]
print("GRID fallback count:", grid_curve["fallback_count"])
```

For a layer-cake model without ocean gravity, `branch=0` selects the slowest
root detected inside `(c_min, c_max)` at initialization and recovery.
Even with `verify_branch=True`, those scans number roots within the interval.
Only predicted roots are checked against the global integer count. For GRID, `branch=0` specifies the mode order at
each level. The default `branch=None` follows the nearby root, with different
runtime characteristics.

For a uniform Cowling ocean, `verify_branch=True` also checks the global
mode order at initialization and recovery. If the requested root lies
outside `(c_min, c_max)`, the call raises an exception. For the ocean and crust in the
[compliance example](#seabed-compliance), the external wave travels at
about 0.13717 km/s at 100 s. At 20 s it slows to 0.03122 km/s, below the
default `c_min=0.1`. Use `c_min=0.01` to include both periods. Unchecked scans retain their
interval-relative numbering.

The result also contains `relative_errors`, `converged_levels` and
`fallback_mask`. A fallback means that the solver returned to its regular
search after prediction. Layer-cake results use level `-1` and relative
error `NaN`. See the [batch and single-period regression](../tests/python/test_phase_velocity_curves.py).

<a id="lowlevel-observables"></a>

## 4. Group velocity, H/V, eigenfunctions and energy integrals

The ordinary Haskell matrices `compute_layer_matrix_p_sv` and
`compute_layer_matrix_sh` propagate a state through a single elastic solid
layer without background gravity. For Rayleigh dispersion with background
gravity, use [`compute_dispersion_cowling_rayleigh`](public_api.md#direct-cowling-rayleigh-dispersion)
in the high-level API.

Use a positive phase velocity. Passing a fluid with zero shear stiffness
can produce nonfinite entries. The second argument `dz` is a signed
distance in km, positive upward. For a layer of thickness
`h`, pass `h` to propagate from bottom to top and `-h` from top to bottom.
The P-SV matrix acts on `[uz, szz, ur, szr]` and the SH matrix on `[uy, tyz]`.
The [eigenfunction profiles](eigen_function.md) use depth positive downward.

```python
# Group velocity from full AD
U = ll.compute_group_velocity_ad(
    layers, thicknesses, half_space, omega, c_rayleigh, "Rayleigh"
)

# Signed ellipticity y3/y1, evaluated on the solid side of a fluid-loaded seabed
hv = ll.compute_hv_ratio(
    layers, thicknesses, half_space, omega, c_rayleigh, "Rayleigh"
)

from disper26.lowlevel import psv, sh

# Upward propagation through the solid layer
matrix_psv = psv.compute_layer_matrix_p_sv(layers[0], thicknesses[0], omega, c_rayleigh)
matrix_sh = sh.compute_layer_matrix_sh(layers[0], thicknesses[0], omega, c_love)

# Pass the subdivision count as a positional argument.
ef_love = sh.compute_eigenfunctions_love(layers, thicknesses, half_space, omega, c_love, 50)
ef_rayleigh = psv.compute_eigenfunctions_rayleigh(
    layers, thicknesses, half_space, omega, c_rayleigh, 50
)

# Analytical energy integrals for a solid model
I1, I2, I3, c_energy = d26_lowlevel.compute_energy_integrals_analytical_rayleigh(
    ef_rayleigh, layers, thicknesses, half_space, omega, c_rayleigh
)
```

The [analytical Rayleigh integral](energy_integral.md#rayleigh-wave-in-a-solid)
uses interior samples as starting states in thick solid layers. All samples
must belong to the same solution with the same normalization. Zero padding
or interpolated placeholders can change the integral. To integrate from
each layer's top state alone, supply only the interface samples, including
the surface and the top of the halfspace.

For a solved mode, pass the complete arrays. The public sampler returns at
most 64 intervals per solid layer. If the spacing is too coarse to resolve
the horizontal half-wavelength $\pi c/\omega$, growing roundoff can still
corrupt the integral. The high-level `disper26.compute_energy_integrals`
refines its internal mesh further when needed and also supports surface fluids.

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
regular there. At a vertical-displacement zero, the ratio has a pole.
The low-level API returns NaN for both the ratio and its sensitivities.
The existing Love-wave and unrequested-output availability rules still apply.

Even near a pole, a finite H/V value can vary strongly over the fixed
relative perturbation of `compute_kernels_fd_layer_cake` (0.0001).
Use automatic differentiation for the local sensitivity. For a numerical
cross-check, vary the step and verify the same mode on both sides.

<a id="seabed-compliance"></a>

### Seabed compliance

The experimental `disper26.lowlevel.compliance` module re-exports
`disper26py.compliance.compute_kernels_variational_layer_cake`.
The original `disper26py.compute_compliance_kernels_variational_layer_cake`
also retains its arguments, defaults and results. Both branches use zero
solid gravity.

Use one fixed compressible ocean over flat isotropic solids. The solid
parameters are independent Vs, Vp and density. Positive displacement is
upwards and the moving gauge measures Lagrangian pressure $p_b=-T_{zz}$.
The signed ratio is $R=u_z/p_b$ in km/GPa. Normalized compliance is
$-kR$ in 1/GPa. Multiply by $10^{-6}$ and $10^{-9}$, respectively, for
m/Pa and 1/Pa.

```python
import math
import disper26.lowlevel as ll
from disper26.lowlevel import compliance

sea = ll.create_fluid_parameters(1.5, 1.03, gravity=0.00980665)
crust = ll.create_isotropic_parameters(3.2, 5.8, 2.7)
mantle = ll.create_isotropic_parameters(4.5, 8.0, 3.3)
external = compliance.compute_kernels_variational_layer_cake(
    [sea, crust], [3., 20.], mantle, 2*math.pi/100,
    branch="external_gravity", depths=[0., 10., 20., 30.])
print(external["dp_ratio"], external["diagnostics"]["mode"])
print(external["layer_kernels"]["dp_ratio"])

water0 = ll.create_fluid_parameters(1.5, 1.03)
args0 = ([water0, crust], [3., 20.], mantle, 2*math.pi/10)
speed = ll.search_roots(*args0, 2.5, 3., 500, "Rayleigh")[0]
rayleigh = compliance.compute_kernels_variational_layer_cake(
    *args0, branch="rayleigh", phase_velocity=speed, depths=[0., 10., 20., 30.])
print(rayleigh["dp_ratio"])
```

The example gives $R=-0.05683359$ for the external gravity wave and
$R=-0.48599413$ for the Rayleigh wave. For `external_gravity` set
positive internal fluid gravity in km/s² and keep the standard free surface
(`gravity_surface_scale=0`).
The solver follows the compressible rigid-bed root as the pressure
loading increases. The dry solid count and traction sign keep trials
between the same dry poles. The solver checks for a reversal of loading
within each step and raises an exception if it cannot follow the branch
through the full load. For `rayleigh` supply an existing non-gravitating
coupled root at the same angular frequency. The solver checks the relative
Newton correction and the water/solid displacement mismatch at unit
pressure to reject velocities near a dry pole. Either sign of $R$ and a
displacement zero are supported. Pressure nodes and ambiguous roots
raise an exception.

Both branches use zero gravity in the solids. Thick, very soft sediments
can make that approximation inaccurate. The separate
[gravity correction](public_api.md#gravity-correction) takes a
non-gravitating Rayleigh solution and corrects velocities only.
It does not apply to the external wave or its D/P kernels.

- `phase_velocity`, `wavenumber`, `dp_ratio` and `normalized_compliance`
  report $c$, $k=\omega/c$, $R$ and $-kR$.
- `point_kernels` and `layer_kernels` contain absolute derivatives of
  `phase_velocity`, `dp_ratio` and `normalized_compliance`. Each array
  has three columns in the order Vs, Vp, Rho. Layer rows run from the
  first solid to the halfspace. Point kernels carry an additional
  factor of 1/km.
- Give `depths` as increasing distances in km below the bed. The
  returned `depth` and `layer_index` include both sides of each requested
  solid interface. In `layer_index`, water is layer 0. The integrated
  kernel for a finite solid layer `i` is in row `i - 1` of each
  `layer_kernels` array. The halfspace has index `-1` and occupies the
  last row. Omitting `depths` gives empty point arrays.
- `diagnostics` includes the branch, signed mode index, residual,
  continuation evaluation count, `solid_slope` ($-\partial R_s/\partial c$
  at fixed frequency) and denominator condition number. The residual is
  a scaled traction mismatch for gravity modes and a fractional Newton
  correction for `branch="rayleigh"`.
- For the external wave, `diagnostics["log_t"]` gives
  $x=\log[(g/(\omega c))^2-1]$. Both kernel dictionaries include `log_t`
  derivatives. These and the D/P kernels can remain finite and nonzero
  even when $c$ rounds to $g/\omega$ and its derivative underflows.
  Use the returned $x$ directly.

The branch index can change near a sediment mode. When a negative
group velocity occurs, the signed integer can repeat at distinct roots.
Use the returned phase velocity and branch for identification. See
[mode counting](mode_counting.md#uniform-cowling-ocean) and the
[variational formulas](sensitivity_implementation_map.md#compliance).
The [sediment example](../examples/seabed_compliance.py) prints the point
and layer kernels for both waves.

<a id="lowlevel-kernels"></a>

## 5. First-order sensitivity kernels for c, U and H/V

In a VTI GRID, `compute_kernels_variational_grid` and the variational Hessian
use `(Rho,A,C,F,L,N)` within each node. The AD kernels from
`compute_kernels_ad_grid` and the material part of an interface Hessian row
use `(A,C,F,L,N,Rho)`. Reorder each six-component block before combining an
interface row with the variational Hessian. Keep trailing depth entries in place.

### Layer-cake model

Full AD gives phase-velocity, group-velocity and H/V sensitivities.
Love H/V is undefined and its value and sensitivity are `NaN`.

```python
kernels = d26_lowlevel.compute_kernels_ad_layer_cake(
    layers, thicknesses, half_space, omega, c_rayleigh,
    wave_type="Rayleigh",
    sensitivity_mode="Isotropic",  # Or "VTI"
    compute_thickness=False        # Set True for thickness sensitivities.
)

for k in kernels:
    print(f"Layer {k.layer_index} [{k.parameter_name}]: dc/dp={k.d_c:.6e}, dU/dp={k.d_U:.6e}, d(HV)/dp={k.d_HV:.6e}")
```

`layer_index` is zero-based for finite layers and `-1` for the half-space.
The material order in this API is `(Vs,Vp,Rho)` for `Isotropic` and
`(Rho,A,C,F,L,N)` for `VTI`. Each derivative has the units of the observable
divided by the units of its parameter.

### GRID model with Romberg extrapolation

Sections 5–7 use linear interpolation of **stiffness**. Recompute the 10 s
Rayleigh fundamental root for this model. Passing its level roots to each
derivative calculation keeps the kernels and Hessian on the same branch.

```python
period_grid = 10.0
derivative_level = 5
trace = d26_lowlevel.compute_dispersion_romberg_levels(
    depth, grid_params, is_disc, period=period_grid,
    wave_type="Rayleigh", c_guess=3.5, branch=0,
    max_steps=derivative_level, minimum_trace_level=derivative_level,
)
grid_roots = trace["phase_velocity_roots"]
accepted_level = trace["phase_accepted_level"]

c_grid, U_grid, hv_grid, level, rel_err, kernels_grid = d26_lowlevel.compute_kernels_ad_grid(
    depth, grid_params, is_disc,
    period=period_grid, wave_type="Rayleigh", c_guess=trace["phase_velocity"],
    sensitivity_mode="Isotropic", max_steps=derivative_level,
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
print("GRID c, level, rel_err:", c_grid, level, rel_err)
```

For GRID, `layer_index` identifies a node. Results include discontinuity
depth (`Depth`) as well as material sensitivities. The default `dU/dp` method
is `variational_frequency_ad`. Unrequested sensitivities are filled with
zeros. Consult the requested quantities when interpreting a zero. To check
an interface-depth derivative by finite differences, move both coincident
nodes together, as in the [Love group-velocity regression](../tests/python/test_u_kernel_frequency_variational_grid.py).

`max_steps` and `max_levels` cap refinement. The interface routines in
Section 7 call the upper level `max_level`. Inspect the returned `rel_err`
and accepted level to assess accuracy. The five-level example demonstrates
the calls and can reach the cap before all requested quantities converge.

<a id="lowlevel-hessian"></a>

## 6. Phase-velocity Hessians (d²c/dp²)

Layer-cake Hessians have material coordinates only. The legacy
`compute_thickness` argument adds no rows or columns. First-order kernels
support thickness derivatives through `compute_thickness=True`.

The primary method applies first-order AD to a variational gradient. Runtime
and accuracy depend on the model, quadrature and backend. See the
[implementation map](sensitivity_implementation_map.md) for the comparison
conditions. Full AD via `compute_hessian_ad_layer_cake` provides an independent
check.

### Layer-cake model

```python
# Rayleigh waves
res_rayleigh = d26_lowlevel.compute_hessian_variational_ad_rayleigh_layer_cake(
    layers, thicknesses, half_space, omega, c_rayleigh,
    sensitivity_mode="Isotropic",
    use_analytical=True  # Closed-form integrals, including contiguous surface fluid layers over solid.
)
H = res_rayleigh["hessian"]   # 2-D NumPy array
g = res_rayleigh["gradient"]  # 1-D NumPy array

# Love waves
res_love = d26_lowlevel.compute_hessian_variational_ad_love_layer_cake(
    layers, thicknesses, half_space, omega, c_love,
    sensitivity_mode="Isotropic", use_analytical=True,
)
```

### GRID node parameters

```python
res_grid = d26_lowlevel.compute_hessian_variational_ad_rayleigh_grid(
    depth, grid_params, is_disc,
    freq=1.0 / period_grid, c_guess=c_grid,
    sensitivity_mode="Isotropic", max_levels=derivative_level,
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
H_grid = res_grid["hessian"]
parameter_labels = list(zip(res_grid["layer_indices"], res_grid["parameter_names"]))
print("GRID Hessian:", H_grid.shape, parameter_labels)
```

The material Hessian is 15×15 for these five isotropic nodes. Section 7
treats interface depth separately. Use `parameter_names` and `layer_indices`
to identify columns in each API.

For contiguous surface fluid layers over solid, the Rayleigh layer-cake weak-form
Hessian supports analytical integration. Its low-level default, `use_analytical=False`,
selects trapezoidal integration. The GRID
Hessian includes the fluid in the wavefield and treats **fluid nodes as
known and fixed**. Their gradient and Hessian entries are zero. Represent
the seabed as a repeated-depth discontinuity.

<a id="lowlevel-interface"></a>

## 7. Interface-depth derivatives

Layer-cake $K_d$ is a kernel for each boundary. For a geometry parameter $q$,
$dc/dq=\sum_b [K_d]_b\,dz_b/dq$. Changing layer thickness can move several
boundaries. Moving a single interface contributes only its own term. The
following GRID example uses flat depths and the variational boundary kernel.

```python
# Layer-cake interface kernels Kd
kd_rayleigh = d26_lowlevel.compute_interface_kernels_variational_rayleigh_layer_cake(
    layers, thicknesses, half_space, omega, c_rayleigh
)

# Discontinuity 0 is at 30 km. Its shallow-side node has index 2.
discontinuity_index = 0
grad_z = d26_lowlevel.compute_interface_gradient_variational_grid(
    depth, grid_params, is_disc,
    period=period_grid, wave_type="Rayleigh", c_root=c_grid,
    discontinuity_index=discontinuity_index, max_level=derivative_level,
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
row_z = d26_lowlevel.compute_interface_hessian_row_variational_ad_grid_extrapolated(
    depth, grid_params, is_disc,
    period=period_grid, wave_type="Rayleigh", c_root=c_grid,
    discontinuity_index=discontinuity_index, max_level=derivative_level,
    sensitivity_mode="Isotropic",
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
```

Here `row_z` has 16 elements. The first 15 are material components ordered
`(Vs,Vp,Rho)` at each node. The final component for the discontinuity is
$d^2c/dz^2$.

<a id="lowlevel-eft-q"></a>

## 8. Earth flattening and Mineos Q correction

These independent examples interpret the same input values as a spherical
model. The flat-model solutions from the preceding sections remain available.
The GRID example uses the Love-wave scaling from
Computer Programs in Seismology (CPS).

```python
r_earth = 6371.0

# Paper Rayleigh scaling for the finite layers.
flat_layers, flat_thick = d26_lowlevel.earth_flattening_transformation_layers(
    layers, thicknesses, planet_radius=r_earth, wave_type="Rayleigh"
)

# CPS Love scaling at GRID nodes.
flat_depths, flat_params, flat_disc = d26_lowlevel.earth_flattening_transformation_grid(
    depth, grid_params, is_disc, planet_radius=r_earth, wave_type="Love",
    grid_policy="spherical_cps"
)

# Correct the reference-period model for a target period of 20 s.
corrected_layers = d26_lowlevel.apply_mineos_physical_dispersion_model(
    layers, qkappas=[57823.0], qmus=[600.0], tref_s=1.0, period_s=20.0
)
```

Both explicit EFT helpers accept `wave_type` and `grid_policy` after the
existing `flattening_exponent` argument. They default to `spherical_ba97`.
For $x=r/R$, solid stiffness scales as $x^p$ and density as $x^q$ with
$p=-e$, $q=2-e$ for the following choices of `flattening_exponent` $e$.

| `grid_policy` | Rayleigh $(p,q,e)$ | Love $(p,q,e)$ |
|---|---|---|
| `spherical_ba97` | 0, 2, 0 | 3, 5, −3 |
| `spherical_cps` | 0.275, 2.275, −0.275 | 3, 5, −3 |
| `spherical_ba97_legacy` | 2, 4, −2 | 2, 4, −2 |

A supplied exponent overrides the preset. Wave-dependent conversion without
`wave_type` or a fixed exponent raises an error, including in
`debug_refined_grid_layers`. Solver and derivative calls use their wave.
The three presets keep fluid density fixed and scale $C$ by $x^{-2}$.
`spherical_experimental_density` uses the supplied exponent as $q$ directly
(default $-2.275$). The dedicated `*_experimental_density` transformation
functions retain their separate `density_exponent=2.275` default.

Raw arrays carry no provenance. Keep each converted model with its wave
and avoid a second conversion. Low-level phase speeds are flat roots.
Use the [shared API](public_api.md#eft-policies) to apply the optional CPS
velocity correction and calculate consistent derivatives.

The layer-cake flattening function transforms only the finite layers passed
to it. The half-space requires separate treatment to complete the flat model.
The GRID transformation includes the deepest node.

The GRID transformation above produces flat nodes for `grid_policy="flat"`.
To interpolate in physical depth, pass the original nodes to the forward and
derivative calls with the same spherical `grid_policy`, radius and exponent. See [choosing depth coordinates for a stiffness GRID](public_api.md#grid-depth-coordinates).

`compute_kernels_ad_grid` includes one `Depth` entry per interface. In an
all-solid spherical stiffness GRID it carries the physical-depth derivatives
of the requested phase velocity, group velocity and Rayleigh H/V.
Pass `include_interface_depths=False` for material entries alone.
Spherical interface derivatives in models containing fluid are unsupported.
The fixed-level `compute_interface_hessian_row_ad_grid` accepts the same
`grid_policy`, `planet_radius` and `flattening_exponent` as the forward
calculation and takes that level's `dc_dz` as its outer root seed.

Q correction also applies only to the supplied list. Apply
`apply_mineos_physical_dispersion` separately to the half-space, and match
the Q array length to the material list. Start from the original reference
model at each target period. The correction uses $Q_\kappa$ and $Q_\mu$
to adjust the real elastic moduli for anelastic dispersion. Solve the real
dispersion equation again with those moduli at the target period.
