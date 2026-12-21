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
- `spherical_cps` selects solid density exponents 2.275 and 5. A separate
  `apply_cps_spherical_correction` maps speeds and derivatives on solutions
  or curves in the shared Python, C++, C and Fortran API. Inversion and
  low-level routines retain flat roots.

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
