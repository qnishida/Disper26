# Fluid Layer (Ocean) Implementation

Disper26 supports fluid layers for modeling acoustic propagation in the ocean and Rayleigh waves in ocean-seabed structures.

## Mathematical Formulation

### State Vector

The fluid state consists of the upward displacement amplitude $w=u_z=y_1$
and the Lagrangian normal traction $T_{zz}$ (positive in tension).

$$\mathbf{Z} = \begin{pmatrix} w \\ T_{zz} \end{pmatrix}.$$

### Propagator Matrix

For zero gravity, the propagator maps the bottom state to the top across a layer of positive thickness $H$:

$$\mathbf{B} = \begin{pmatrix} 
\cosh(\nu H) & -\frac{\nu}{\rho \omega^2} \sinh(\nu H) \\
-\frac{\rho \omega^2}{\nu} \sinh(\nu H) & \cosh(\nu H)
\end{pmatrix}$$

where:
- $\nu$ is the vertical propagation exponent, with $\nu^2=k^2(1-c^2/V_p^2)=-k_z^2$ for vertical phase factor $e^{ik_z z}$
- $H=z_{\rm top}-z_{\rm bottom}>0$ is the layer thickness for $z$ positive upward
- $\rho$ = density
- $V_p = \sqrt{c_{33}/\rho}$ = P-wave velocity

For $c<V_p$, the two acoustic solutions decay or grow exponentially with depth.
For $c>V_p$, they oscillate with depth. At $c=V_p$, $\nu=0$. The implementation evaluates the regular limit
$\sinh(\nu H)/\nu=H$ at zero, so the diagonal entries are one and the
off-diagonals are $0$ and $-\rho\omega^2 H$ (upper and lower, respectively).

### Solid-Fluid Transition

At the seabed, zero shear traction allows the fluid state and the solid-side
minors to share a normalization such that

$$
(w,T_{zz})=(Y_{14},Y_{24}).
$$

At the fluid free surface, the default secular condition is $T_{zz}=0$.
At the seabed, $w$ and $T_{zz}$ are continuous and the shear traction on
the solid side vanishes. No separate $\Delta\rho\,g\,w$ jump is added. When fluid Cowling
gravity is enabled, it modifies fluid propagation; the solid propagation
equations remain non-gravitating.

### Matching a uniform acoustic ocean at the seabed

For ordinary Rayleigh waves, specify a uniform ocean as one layer.
The solver propagates the solid minors upward to the seabed. It also
transfers the zero-traction condition at the sea surface downward to
the same depth. With zero gravity and constant density and $c_{33}$,
the row $(b,a)=(0,1)\mathbf B$ gives the following equation for the
displacement and normal traction at the bed.

$$
aT_{zz}+bw=0,\qquad
a=\cosh(\nu H),\qquad b=-\rho\omega^2\,\sinh(\nu H)/\nu .
$$

On a bed-localized wave, upward propagation of the full water state
can amplify the error in a tiny growing component by $\exp(2\nu H)$
relative to the decaying component. For $\nu H>1/2$ the solver removes
the common growth factor before evaluating the row, using
$a=1+\exp(-2\nu H)$ and $b=-\rho\omega^2[1-\exp(-2\nu H)]/\nu$.
It uses the regular functions of $\nu^2H^2$ near zero and in the
oscillatory regime. If identical water layers are supplied, the row is
multiplied by each matrix in surface-to-bed order. This preserves
independent parameter sensitivities without requiring water subdivision.
Near coincident vertical wavenumbers in a VTI solid, the solver uses
the existing matrix exponential and its regular energy moments to avoid
dividing by a vanishing modal gap.

The scalar dispersion diagnostic reports the signed bed mismatch in
parts per million. Let $Z=\rho\omega^2H$ for the total water depth and
$r=-Y_{12}$ be the horizontal displacement amplitude on the solid side,
in the same normalization as $w=Y_{14}$ and $T_{zz}=Y_{24}$.

$$
10^6\,\frac{aT_{zz}+bw}
{\sqrt{a^2+(b/Z)^2}\sqrt{T_{zz}^2+(Zw)^2+(0.6\,Zr)^2}} .
$$

The empirical weight 0.6 keeps the scale useful when the solid moves
almost horizontally. The horizontal term appears only in the denominator.
The boundary condition still couples only normal motion and traction.
If both normal components vanish, the solver cannot certify a match.
It also rejects a trial if the sum of their squares underflows to zero
or the scale overflows in double precision.

The limit of 0.1 ppm bounds the **weighted** mismatch. It gives no
velocity error bound. A large horizontal component can reduce this
residual even at a trial speed away from a root. The high-level
[strict check](public_api.md#seabed-residual-warnings) also requires
the same limit with the horizontal term omitted.

For a mode-verified local Rayleigh search with `strict=False`, the solver
can simplify the function used for Brent interpolation. Write $R(c)$ for
the signed ppm residual above and $M(c)$ for the second square root in
its denominator. Once a bracket $[c_l,c_r]$ has been found, the secant
and inverse quadratic steps can use

$$
P(c)=R(c)\,\frac{M(c)}{\max(M(c_l),M(c_r))}.
$$

This holds the solid scale fixed during interpolation. Recomputing the
fluid row norm at each trial cancels the common exponential factor even
when the bracket crosses $\nu H=1/2$. The sign checks, stopping criteria
and reported residual still use $R$. The solver selects the active
endpoint with the smaller $|R|$ and retains the mode checks on both sides.

The solver uses this interpolation for periods $T\ge 4H/V_p$, with $H$
the total uniform water depth. This period is a performance heuristic.
It does not change the boundary condition or define a physical cutoff.
At shorter periods, or if both $w$ and $T_{zz}$ change sign across the
bracket, the solver interpolates $R$ directly. The latter case can occur
near a node where the solid scale drops sharply. If a solid layer skips
max normalization or the rescaling becomes numerically invalid, the solver
can reuse the original bracket and interpolate $R$ directly.

Solid propagation still normalizes the minors by their maximum magnitude.
When a different minor sets that maximum at the bed, $P$ can have a kink
even if $R$ is smooth.
A change in the last few bits of a root can affect the prediction at a
later period, even across the period threshold. Individual curves may
therefore require more iterations.

When a trial speed rounds to the current endpoint or recent endpoint
motion falls below the speed tolerance, the solver can check a nearby
speed inside the bracket. This requires an endpoint that already meets
the weighted residual limit. The solver makes at most one such check per
bracket, even if interpolation restarts. It takes the shortcut only for
an exact zero or a sign change within the local speed tolerance.
Otherwise the original iteration continues.

Acoustic scans use a root tolerance of $10^{-12}$ km/s or
the requested tolerance if tighter. A coarser GRID extrapolation
tolerance still controls convergence across meshes. The raw surface minors
remain a separate diagnostic and can lose precision on evanescent waves.
See [endpoint calibration](mode_counting.md#endpoint-calibration) for
the mode index at a rounded root. Stratified oceans and fluid Cowling
models retain their existing boundary equations.

Near a node of $w$, a speed can remain well resolved while the magnitude
or even the sign of H/V ($r/w$) is unreliable. The eigenfunction calculation
sets the vertical displacement at the sea surface to one. Weak coupling
to the water can then give very large solid amplitudes. A small weighted
residual alone cannot certify those amplitudes or their sensitivities.
The normal-only check is useful here, but it cannot remove the singularity
of H/V at $w=0$.

For example, the test model with 0.1 km of water over 1 km of sediment ($V_s=1$ km/s)
has such a node near 2.998097 s. Very close to it a rounded speed can
fall on either side of the count transition. Check both sides of the root.
The layer solver can issue a warning or return a missing velocity.
In a GRID curve, a failed search at one refinement level can stop the
whole request. Near this node, even rounding the preceding period by
one floating-point step can change the outcome. Check the affected
period separately when diagnosing a failed curve.

Some modes are trapped in a slow solid layer below a fast solid lid.
The normalized residual can change sharply over one representable step in
phase speed when the mode amplitude at the bed is tiny. After the ordinary
residual check fails, a counted layer-model search can return a
[velocity with a warning](public_api.md#seabed-residual-warnings) if a
narrow sign change and the expected count transition agree. This result
does not establish the accuracy of the bed motion or its derivatives.

The [regression grid](../tests/python/test_acoustic_matching.py) covers
the fundamental mode at periods of 2 to 10 s, water depths of 0.1 to
6 km, and sediment shear speeds of 0.15 to 1.5 km/s. These ranges do
not define a universal frequency cutoff. A thick **solid** layer can
still overflow the unscaled compound propagator. For example, at 1 Hz
with 6 km of water above 0.8 km of sediment ($V_s=0.15$ km/s), the
fundamental speed is about 0.134 km/s. The 12 km fast crust in the test
model then spans about 560 horizontal decay lengths $1/k$. Products in
its compound matrix can grow as $\exp(2kh)$ for crustal thickness $h$.
Representing this crust by two identical 6 km layers resolves the mode
with the original single water layer. Check the count on both sides of
the root and repeat with finer solid layers to confirm convergence.
Splitting a uniform ocean cannot resolve a solid-layer overflow.

### Rayleigh Eigenfunctions

`compute_eigenfunctions_rayleigh` supports an ocean stack at the top of a solid
model. In fluid layers the returned Rayleigh fields use the same public keys as
solid layers:

$$
u_z = w,\qquad \sigma_{zz}=T_{zz},\qquad \sigma_{zr}=0,
$$

and the horizontal displacement is reconstructed from the fluid equations,

$$
u_r =
\frac{k}{\rho\omega^2}
\left(\rho g_{\rm internal}w-T_{zz}\right).
$$

Here $g_{\rm internal}$ is `gravity * gravity_internal_scale` in km/s²
(default `gravity=0`). The optional `gravity_surface_scale`, zero by default,
controls the independent pressure correction at the free surface.
Pressure is positive in compression. Its Lagrangian perturbation is
$\Delta p=-T_{zz}$ and its Eulerian perturbation is
$p'=\rho g_{\rm internal}w-T_{zz}$. Horizontal momentum balance
$\omega^2\rho\,u_r=k\,p'$ then gives the displacement above.

The returned dictionary also includes `is_fluid`, a boolean array marking
samples inside the fluid stack. At the seabed, the solid-side state is recovered
from the existing minor-vector interface relation; duplicated interface depths
may appear so that fluid-side and solid-side states remain distinct.

For a uniform acoustic ocean the internal solid reconstruction also
limits each step to half the horizontal wavelength, $\pi/k$. In fast
rock below a slow interface wave the usual $V_s T/2$ step can be much
larger. The extra projections onto the decaying solid solution preserve
the requested output sampling. Analytical weak-form integrals use the
same bound. Surface normalization still requires the actual bed fields
and their quadratic moments to fit in floating-point range. Derivatives
of these quantities can exceed that range first, even when the phase
and group velocities are finite. A solid
layer requiring more than one million internal reconstruction steps
raises an error. This limit is separate from the existing cap of 64
solid intervals per input layer in the sampled eigenfunction output.

### Rayleigh Variational Gradients

Both trapezoidal and analytical integration use the same weak form for a
surface fluid stack. In the non-gravitating reference model, let
$\mathcal L=I_2-\omega^2 I_1$. In a fluid layer $j$ of thickness $H_j$,
let $x$ be depth measured downward from the layer top. The derivatives of
$\mathcal L$ with displacement, $k$ and $\omega$ held fixed are

$$
\mathcal L_{\rho_j}=-\omega^2\int_0^{H_j}(u_z^2+u_r^2)\,dx,
\qquad
\mathcal L_{C_j}=\int_0^{H_j}\frac{T_{zz}^2}{C_j^2}\,dx .
$$

The first derivative holds the bulk modulus $C_j$ fixed and the second holds
$\rho_j$ fixed. The phase-velocity gradient at fixed frequency is

$$
\left(\frac{\partial c}{\partial m_j}\right)_{\omega}
=\frac{c^3}{2\omega^2 I_3}\,\mathcal L_{m_j},
\qquad m_j\in\{\rho_j,C_j\}.
$$

The normalization uses $I_3$ for the entire mode, including the solid halfspace.

In isotropic output, $C_j=\rho_j V_{p,j}^2$. The fluid `Vs` gradient is
zero. At fixed frequency the chain rule gives the `Vp` and `Rho` gradients

$$
\left(\frac{\partial c}{\partial V_{p,j}}\right)_{\rho_j}
=2\rho_j V_{p,j}\left(\frac{\partial c}{\partial C_j}\right)_{\rho_j},
\qquad
\left(\frac{\partial c}{\partial\rho_j}\right)_{V_{p,j}}
=\left(\frac{\partial c}{\partial\rho_j}\right)_{C_j}
+V_{p,j}^2\left(\frac{\partial c}{\partial C_j}\right)_{\rho_j}.
$$

With `useAnalytical=true`, the integrals over a fluid layer are closed-form
moments of the state $[w,T_{zz}]^\mathsf{T}$ taken from the top of the layer
(`fluid_moments` in `src/energy_entire.hpp`). The coefficient matrix $G$ of the
fluid propagator has zero trace, so $G^2=\delta^2 I$ and the state at local
depth $x$ is $\mathcal C\,y_0-x\mathcal S\,Gy_0$ with the entire functions of
$\delta^2x^2$; the moments need $\int\mathcal C^2$, $\int x\mathcal C\mathcal S$
and $\int x^2\mathcal S^2$ only, and remain regular at $\delta=0$. The
horizontal displacement follows from the fluid relation above, including the
constant-$g$ term. For the non-gravitating models in the [fluid-layer tests](../tests/python/test_fluid_analytical_rayleigh_integrals.py),
the normalized analytical gradients agree with full automatic differentiation to roundoff.

The [first-order gravity kernel](energy_integral.md#rayleigh-gravity-post-correction)
$K_g(d)$ includes the phase-velocity normalization. Integrating over depth
$d$ below the surface gives $\delta c=\int K_g(d)g(d)\,\mathrm{d}d$.
Use a non-gravitating reference for the general material kernels, Hessians
and interface derivatives. The forward Cowling root, group velocity and
signed ellipticity remain available. The dedicated
[compliance module](lowlevel_api.md#seabed-compliance) also computes
variational derivatives of phase speed, signed D/P and normalized compliance
with respect to solid properties on the external gravity branch. It holds
the ocean fixed and includes gravity in the fluid only.

For Layer-cake models the public `integration="auto"` option selects these
analytical integrals when the fluid layers form a contiguous stack at the top
of the model above a solid halfspace. Buried fluids and a fluid halfspace are outside
the supported ocean geometry. Pass `integration="trapezoidal"` to use the
trapezoidal integrals as a check. On strongly localized modes a coarse
trapezoidal mesh can give inaccurate group velocities and gradients.
Check convergence as the integration density increases. Integrating
the sampled eigenfunction output separately is subject to its solid
sampling cap. The point-based
`compute_energy_integrals_analytical_rayleigh` remains solid-only.

The low-level finite-difference check uses the boundary equation of
the unperturbed uniform ocean for both signs of each perturbation,
including changes to a single water layer. The fluid shear parameters
stay fixed at zero. The check requires a phase speed near an isolated
root and raises an error if its local scan cannot select a single root.
Check the mode independently where branches approach one another.
In very soft sediment, the default relative perturbation of $10^{-4}$
in a single stiffness can give appreciable truncation error. Check the
change on halving the perturbation or compare with automatic differentiation.

Interface-depth derivatives (`compute_interface_kernels`,
`compute_interface_hessian_row`) are not available for models with fluid
layers: the interface jump uses the solid spatial Hamiltonian, which contains
$\sigma_{zr}^2/L$ and has no fluid form. Both entry points raise, and
`get_capabilities` reports the reason.

### Grid/Romberg Rayleigh Weak-Form Hessian

`compute_hessian_variational_ad_rayleigh_grid` supports a top fluid
stack as a fixed known medium. The Rayleigh wavefield and weak-form integrals
include the fluid layers, but fluid grid nodes are not AD variables. Their
gradient entries and Hessian rows/columns are returned as zero in both
isotropic and VTI output modes.

Represent the seabed as a duplicate-depth discontinuity, for example
`[ocean@z_bed, solid@z_bed]` with `is_discontinuity` set on the upper seabed
node. Continuous interpolation between `c44=0` fluid nodes and `c44>0` solid
nodes is rejected because it creates an artificial transition layer.

## Usage

### C++ API

Use `add_subdirectory` and link the `disper26::api` CMake target. This example prints the fundamental
Rayleigh phase velocity in km/s at a period of 2 s.

```cpp
#include "api.hpp"
#include <iostream>

int main() {
    namespace d26 = disper26::api;
    const auto ocean = d26::create_fluid_parameters(1.5, 1.0);
    const auto sediment = d26::create_isotropic_parameters(0.5, 2.0, 1.8);
    const auto basement = d26::create_isotropic_parameters(3.0, 5.0, 2.5);
    const auto model = d26::create_layer_cake_model({ocean, sediment}, {2.0, 1.0}, basement);
    const auto solution = d26::compute_dispersion(model, 2.0, "Rayleigh", 0);
    std::cout << solution.phase_velocity() << '\n';
}
```

### Python API

Use the high-level API (`disper26`) with `mode=0` to request the fundamental
as in the C++ example. The low-level API (`disper26py`) can scan an explicit
interval. This example finds sign-changing Rayleigh roots between 1.6 and
2.9 km/s and returns them in order within that interval.

```python
import disper26py as d26_lowlevel
import math

# Create fluid layer
ocean = d26_lowlevel.create_fluid_parameters(vp=1.5, rho=1.0)

# Create solid layer
sediment = d26_lowlevel.create_isotropic_parameters(vs=0.5, vp=2.0, rho=1.8)
halfspace = d26_lowlevel.create_isotropic_parameters(vs=3.0, vp=5.0, rho=2.5)

layers = [ocean, sediment]
thicknesses = [2.0, 1.0]  # km

omega = 2.0 * math.pi * 0.5
roots = d26_lowlevel.search_roots(layers, thicknesses, halfspace, omega, 1.6, 2.9, 100, "Rayleigh")
print(roots)  # Phase velocities in km/s at 0.5 Hz
```

## Multi-Layer Ocean (SOFAR Channel)

To model a depth-varying sound speed, replace the single ocean material and
thickness in the C++ example with four fluid layers above the sediment.
In top-to-bottom order, their (Vp in km/s, density in g/cm³, thickness in km)
are (1.52, 1.025, 0.2), (1.48, 1.025, 0.5), (1.46, 1.025, 0.5)
and (1.50, 1.025, 1.0).

## Known Limitations

| Issue | Description |
|-------|-------------|
| Fluid half-space | Not supported (ocean must be on top of solid) |
| Buried fluid | Fluid layers must form a contiguous stack at the top of the model |
| Analytical Rayleigh weak-form integrals | Top fluid layers supported; a fluid half-space and the point-based energy-integral routine are not |
| Grid/Romberg Rayleigh weak-form Hessian | Fluid nodes are treated as fixed; use a duplicate-depth seabed discontinuity |

## References

- The reduced delta matrix for solid VTI layers follows [Ikeda & Matsuoka (2013)](https://doi.org/10.1785/0120120207).
- Woodhouse (1988): Phase definition for mode counting
