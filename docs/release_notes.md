# Unreleased

- Stabilized analytical Love-wave energies and variational derivatives in thick evanescent layers. Love interface gradients now use physical boundary states and analytical normalization. Python and C++ users can inspect a saved mesh with `compute_love_normalization_diagnostics`. The phase search and mode counter are unchanged.
- Accelerated Rayleigh and Love phase-velocity dispersion solves and mode counting while preserving double-precision accuracy, API signatures, and Romberg convergence contracts:
  - Replaced the remaining automatic-differentiation generator call in the Rayleigh mode counter with closed-form real 5x5 solid and 2x2 fluid generators, eliminated per-substep heap allocations, added cubic Bezier convex-hull early exit and lazy conjugate evaluation, and switched solid/fluid substep counts to dimensionless phase and decay scaling.
  - Added an early Brent handoff with a narrow mode-count and sign-change certificate in `find_dispersion_root_by_mode_order`, roughly halving mode-count evaluations in checked dispersion curves.
  - Added a real-valued `double` Love phase-residual evaluator with compile-time Taylor tables and degree-8 Estrin evaluation on small arguments, matching the full SH propagator's real-axis rounding, exact `c = V_SH` halfspace cutoff handling, and target-matched FMA state-update rounding.
  - Improved saved-root recount consistency for verified Rayleigh and Love solutions under steep evanescent caps over low-velocity zones (preserving layer-splitting invariance, public dispersion evaluation counters, independent off-root counts, and tight Love `root_tolerance` / `c_range` refinement).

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
