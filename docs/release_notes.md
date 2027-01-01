# Disper26 0.1.109

The [Python examples](../examples/README.md#gravity-examples) compare
first-order gravity corrections with direct Cowling solutions and show
[how to interpret a seabed warning](../examples/README.md#bed-warning).

- Gravity-free Rayleigh waves under a uniform ocean now use
  [seabed matching](fluid_layers.md#matching-a-uniform-acoustic-ocean-at-the-seabed).
  This improves root finding and derivatives for slow interface waves.
  In this case `disper26py.compute_dispersion_value` returns a signed
  weighted mismatch in ppm. Its scale includes the solid horizontal
  motion to improve velocity recovery near vertical displacement nodes.
  `get_rayleigh_minors` still returns the
  surface diagnostic. Recompute any stored residuals before comparing them.
- For weakly coupled modes under a uniform ocean, a counted high-level
  layer-model search can now return [velocities with a warning](public_api.md#seabed-residual-warnings)
  after a failed bed residual check. Inspect `solution.warning_reason` and
  `diagnostics.availability` before using the result. Strict mode also checks
  the normal-only mismatch on each mesh before extrapolation.
- The low-level finite-difference kernel check now keeps uniform-ocean
  matching when perturbing one of several equal water layers. Its
  isotropy check preserves the sign of `c13`, which can be negative
  even in a stable isotropic solid.
- Python adds `disper26.lowlevel` for shared layer operations, with
  [`psv`, `sh` and experimental `compliance` modules](lowlevel_api.md).
  They reuse the functions and types in `disper26py`. Fortran builds include
  [`disper26_lowlevel`](public_api.md#fortran-lowlevel), which re-exports
  the flat-model interface. All previous imports remain available.
- C++ and Python add [`compute_dispersion_cowling_rayleigh`](public_api.md#direct-cowling-rayleigh-dispersion)
  for direct phase and signed group speeds on land or under a uniform
  ocean. Gravity can act on the solids, water or both. Only the gravity-free
  reference mode is verified. Unresolved matches return `status="missing"`.
  Use `get_capabilities` to check model support for `dispersion_cowling_rayleigh`.
- C++ and Python add [`compute_gravity_phase_correction`](public_api.md#analytical-phase-shift)
  for gravity-free flat Rayleigh layer-cake solutions. It returns the
  first-order phase shift and reusable coefficients for every finite layer
  and the halfspace. The existing sampled phase and group correction keeps
  its original defaults and integration range.
- Both gravity corrections now report `mode_mismatch` in C++ and Python
  when a saved continuation root exists but the requested mode is absent.
- A uniform ocean with positive internal Cowling gravity and the standard
  free surface now includes the external gravity wave in the
  [mode order](mode_counting.md#uniform-cowling-ocean). Check the requested
  index when migrating a gravitating ocean model. Non-gravitating models
  and post-computed gravity corrections retain their numbering.
- The [low-level compliance module](lowlevel_api.md#seabed-compliance)
  exposes `disper26py.compliance.compute_kernels_variational_layer_cake`.
  It returns signed D/P, normalized compliance and variational sensitivities
  at selected depths and integrated over each solid layer. The original
  `disper26py.compute_compliance_kernels_variational_layer_cake` remains available.
- The external gravity solver follows the loaded ocean branch across soft
  sediments and checks for folds during loading. The Cowling wavefield and
  energy integrals account for modes
  concentrated near the bed. The zero-gravity Rayleigh calculation checks
  that the supplied velocity satisfies the coupled boundary conditions.
- On a flat isotropic GRID with a uniform Cowling ocean, velocity
  interpolation now retains the prescribed fluid gravity. Check the mode
  index of previous calculations that used this combination.
- Fixed [analytical Rayleigh energy integrals](energy_integral.md#rayleigh-wave-in-a-solid)
  in thick solid layers with or without a non-gravitating surface ocean.
  At short periods, roundoff could produce incorrect integrals and group
  velocities from `compute_energy_integrals`. Dispersion roots are unchanged.
  The [low-level point API](lowlevel_api.md#lowlevel-observables) now uses
  interior samples in thick layers. Supply consistent states throughout
  each layer or pass only interface samples for top-state integration.

# Disper26 0.1.108

## Spherical models

- [Earth flattening](public_api.md#eft-policies) now follows the paper.
  `spherical_ba97` uses solid density exponents 2 for Rayleigh and 5 for Love.
  This can change long-period dispersion and derivatives. Use
  `spherical_ba97_legacy` for the former common exponent 4. Explicit exponents
  and flat-Earth calculations retain their meanings.
- **Migration required for explicit EFT.** Supply `wave="Rayleigh"` or `wave="Love"`
  to `earth_flattening_transformation` and `load_prem_flat` unless using a
  fixed exponent or policy. The low-level keyword is `wave_type`. Pass
  `density_exponent=-2.275` to reproduce the previous PREM loaders.
- Spherical Layer-cake inputs now support automatic EFT with one flat layer per
  input layer. Derivatives refer to the input coordinate system. Inspect
  `solution.eft` for the applied settings.
- `spherical_cps` uses the solid density exponents from
  Computer Programs in Seismology (CPS), 2.275 for Rayleigh waves and 5 for
  Love waves. Call `apply_cps_spherical_correction` separately to correct
  speeds and derivatives on solutions or curves in the shared Python, C++,
  C and Fortran API. Inversion and low-level routines retain flat roots.

## Acknowledgments

I thank Dr. Ilya Fomin for reporting systematic discrepancies in long-period
Rayleigh-wave phase velocities and for sharing detailed numerical comparisons.
His feedback led to the revision of the default Earth flattening parameters in
Disper26 and the introduction of CPS compatibility.

# Disper26 0.1.107

## Dispersion and mode counting

- Rayleigh and Love phase-velocity searches now switch to Brent's method earlier. The solver checks both the sign change and the mode count around the candidate root. This roughly halved the number of mode-count evaluations on the dispersion curves checked during development.
- The [Rayleigh mode counter](mode_counting.md) now uses closed-form generators for solid and fluid layers, skips unnecessary crossing calculations and sizes substeps by phase and decay.
- Love-wave phase residuals now use real double-precision arithmetic. The residual and mode counter agree at the exact half-space cutoff `c = V_SH`.
- Recounting modes at saved Rayleigh and Love roots is more reliable beneath fast surface layers over low-velocity zones, including when a homogeneous surface layer is subdivided.

## Love-wave stability and diagnostics

- Stabilized [Love-wave reconstruction](eigen_function.md#love-wave-reconstruction), analytical energies and variational derivatives in thick evanescent layers. Interface gradients now use physical boundary states and analytical normalization.
- Python and C++ users can call `compute_love_normalization_diagnostics(solution)` to inspect a saved mesh for possible loss of precision without repeating the root search.

## GRID kernels and Hessians

- Accelerated standard material kernels for solid GRID models when requesting phase and group gradients together or phase alone with velocity interpolation. These requests use the [levels accepted by the dispersion solver](public_api.md#grid-kernel-levels) regardless of `max_levels`.
- For these requests, inspect `diagnostics.convergence_by_quantity` to check each gradient. Python emits `ConvergenceWarning` when an estimate misses `derivative_tolerance`. Strict mode succeeds only if every requested gradient has a converged estimate. A single accepted level or a fallback to automatic differentiation (AD) leaves convergence unverified.
- Reduced allocation and basis conversion costs for GRID Hessians. The default material Hessian backend remains `dual`. Flat solid interface Hessian rows now process derivative directions in blocks. Rayleigh interface rows and material kernels retain the previous calculation on meshes with buried propagating regions or layers that are thick relative to the wavelength.

## Inversion

- **Phase 1 recomputes existing caches once after the upgrade.** It now reuses verified roots across derivative calculations and projects eligible flat interface Hessian rows directly into the reduced basis.
- Phase 3 applies Levenberg–Marquardt (LM) damping to the [Tarantola–Valette update](https://doi.org/10.1029/RG020i002p00219), which incorporates the prior model and its covariance.
  The solver now reuses workers across iterations of each LM run and computes analytical variational phase gradients on eligible flat solid grids. See [inversion derivatives](sensitivity_implementation_map.md#the-grid-phase-velocity-jacobian-in-inversion) for cases that still use AD.

# Disper26 0.1.106

- Fixed the Rayleigh and Love mode counts when a crossing exits at the free surface above a low-velocity zone.
- Added regression checks for signed Rayleigh ellipticity and for group-velocity derivatives with respect to layer thickness.
- Invalid Python option types now raise `TypeError` with the option name. Strict-mode errors identify quantities with unverified accuracy.
- Added C11 and Fortran installation examples and documented the source of the Section 7 benchmark timings.
- CMake clients can now use `find_package(Disper26 CONFIG REQUIRED)` to link the C, C++ and Fortran interfaces.
- The Python API now exposes the compiled extension's version and provides more descriptive object representations, interactive help and type hints.

# Disper26 0.1.105

Initial public release of Disper26, a package for computing Rayleigh- and Love-wave dispersion in isotropic and vertically transversely isotropic (VTI) layered media.

## Features

- Compute phase and group velocities, eigenfunctions, and Rayleigh-wave ellipticity.
- Compute sensitivity kernels and phase-velocity Hessians for model analysis and inversion.
- Model depth-dependent material properties using grid interpolation and Romberg refinement.
- Use Disper26 from Python, C++, C, or Fortran. The repository includes documentation and runnable Python examples.

## Numerical fixes included in this release

- Fixed a numerical instability in Love-wave variational kernels and phase-velocity Hessians when the phase velocity approaches the horizontal shear-wave speed of a finite layer.
- Fixed an issue that could return zero sensitivity to half-space properties for weakly decaying Love waves.
