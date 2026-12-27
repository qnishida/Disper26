# Energy integrals

The integrals use positive depth increments from the surface through the
decaying half-space. Here $dz$ denotes that positive integration measure. The displacement and traction components use an upward
vertical axis. For Rayleigh waves the reduced state is
`[y1, y2, y3, y4] = [uz, szz, ur, szr]`. The horizontal displacement amplitude
is $i y_3$ for the phase $e^{i(kx-\omega t)}$. For Love waves $y_1=W$ and
$y_2=T$ as defined below. Here $k=\omega/c$ (rad/km), $\omega$ is in rad/s,
density $\rho$ is in g/cm³, and $(A,C,F,L,N)=(c_{11},c_{33},c_{13},c_{44},c_{66})$
are VTI stiffnesses in GPa.

## Rayleigh wave in a solid
- $I_1 = \int \rho (y_1^2+y_3^2) dz$
- $I_2 = \int [y_2^2/C+y_4^2/L+k^2(A-F^2/C)y_3^2]dz$
- $I_3 = \int [(A-F^2/C)y_3^2+(y_1*y_4-F/C*y_2*y_3)/k]dz$

For a non-gravitating fluid the $I_2$ and $I_3$ integrands reduce to
$y_2^2/C$ and $-y_2 y_3/k$, respectively.

For non-gravitating Rayleigh waves, a small error in a growing solution can
dominate the integral when a thick solid layer is traversed in one step.
The analytical calculation restarts the layer moments at interior states
reconstructed using the propagated minors. For period $T$, the high-level
analytical energy calculation limits the solid interval length to
$T\min(V_{SV},c)/2$. The horizontal wavelength matters when slow sediments
overlie much faster rock. With a surface fluid stack, the boundary states
and the analytical moments use the same subdivision of the solids.

This internal mesh may exceed the 64 intervals per solid layer used for
public eigenfunction output. If a layer would require more than one million
intervals, the energy operation reports `numerical_failure`. The mesh is
built after solving for phase velocity. If root finding itself fails for an
extremely thick layer, one option is to represent it by several thinner
layers with identical material properties and the same total thickness.
For supplied eigenfunction arrays, see the
[low-level sampling requirements](lowlevel_api.md#lowlevel-observables).

For the [uniform Cowling ocean](mode_counting.md#uniform-cowling-ocean),
use $y_3=k(\rho g y_1-y_2)/(\rho\omega^2)$.
The fluid terms in $I_2$ and $I_3$ are then
$y_2^2/C+2\rho g k y_1 y_3$ and
$(\rho g y_1-y_2)y_3/k=\rho c^2 y_3^2$.
The first follows by differentiating $y_1 y_2$ in the upward coordinate
and using the governing equations. The second follows from the derivative
with respect to $k$ at fixed displacement. For an evanescent ocean the
forward group velocity uses these moments and solid moments with the
same normalization. For an oscillatory ocean it uses frequency AD.
The independent analytical energy integral for that case uses the
surface-normalized fluid moments. It integrates the solid on bounded
intervals within the decaying subspace to avoid amplifying growing
solutions in a thick evanescent layer.

With $w=1$ and $T_{zz}=0$ at the surface, the bed traction follows
directly from the inverse fluid propagator,
$T_b=-\rho\omega^2 t\sinh(\nu h)/\nu$. This fixes the amplitude of a
bed-localized mode even when upward displacement extrapolation cancels.
Near $t=0$, the upward equation usually has better relative precision.
The solver selects the better conditioned equation and reconstructs the
fluid profile from both endpoints.

## Love wave
- $I_1 = \int \rho y_1^2 dz$
- $I_2 = \int [y_2^2/L+ k^2*N*y_1^2]dz$
- $I_3 = \int N y_1^2 dz$

## Group velocity
- $U = I_3/ (c\cdot I_1)$, where $c$ is phase velocity.

## Value for accuracy check
- $\omega^2 I_1 - I_2 = 0$

## Love traction convention and verification

SH propagation uses $z$ positive upward and the state
$[W,T]=[u_y,L\,du_y/dz]$. The decaying halfspace starts from $[1,+L\nu]$;
upward propagation over thickness $h$ uses $A(+h)$ and downward propagation
uses $A(-h)$. Stored depths remain positive downward, $d=-z$.
The public Love eigenfunction field `tyz=T=-L*du_y/dd` keeps its existing
physical sign and surface normalization. It is emitted directly from the
upward-stress state.

Analytical modal integrals still integrate a local downward depth $x$. Their
decomposition therefore uses $\tau_x=L\,du_y/dx=-T$ and must retain the
conversion `tau_depth = -tyz` before forming modal amplitudes. The regular
moments take upward `T` and convert to the downward slope `-T/L` internally.
Trapezoidal integration squares the traction and needs no reflection.

The ordinary and DISPER80-style fallback integrals both accept the physical
bottom traction. For $|q|\le 1/4$, with $q=\nu^2h^2$ for the actual step,
the bottom integral passes $-T_b$ to the downward-moment formula. This gives
the upward slope $+T_b/L$. Evaluating the moments and SH transfer as functions
of signed $q$ retains their material derivatives at $c=V_{SH}$.

For a trapped mode the half-space contributes $u_0^2/(2\nu_h)$ to the
displacement moment and $\nu_h u_0^2/2$ to the squared-gradient moment.
Both enter the energy normalization for every positive decay constant of an
accepted mode. At $\nu_h=0$ a nonzero boundary displacement gives a divergent
energy integral. Direct energy evaluation requires a decaying half-space.

The missing conversion was corrected in `computeLoveEnergyIntegrals_Analytical`
on 2026-09-25, affecting both `disper26.compute_energy_integrals` with analytical
integration (including solid-model `auto`) and
`disper26py.compute_energy_integrals_analytical_love`. A single finite layer
does not expose this error because its top is a traction-free surface;
multilayer interfaces generally have nonzero traction.

The regression `tests/python/test_love_energy_integrals.py` covers isotropic
and VTI multilayer fundamental and first-overtone modes, and the accepted
GRID mesh. Analytical group velocity and energy balance use a relative
tolerance of `1e-10` for root and
state-propagation roundoff. Independent frequency differences use `1e-6`,
matching the fluid-group-velocity regression's finite-difference allowance.
The 200-sublayer trapezoidal comparison uses `2e-6` for its second-order
quadrature error and also checks improvement from 100 sublayers.

For the isotropic three-layer example at 20 s, the erroneous analytical
group velocity was `3.58336046113 km/s`; AD and frequency differences give
`2.94184492337 km/s` (a 21.8% discrepancy before the correction).
After correction, the four isotropic/VTI mode cases agree with AD within
`2.3e-16` relative, with energy-balance residuals below `4.5e-16` relative.

## Critical finite-layer speeds (historical study, 2026-09-25)

`fix/regular-energy-integrals-20260925` shares regular finite-layer moments
between the public Rayleigh integrals and variational derivatives/Hessians.
Love also uses regular moments near zero vertical wavenumber, where the public
modal formula previously returned NaN. That finite-layer study used the half-space integrals available at the time.
The four diagnosed near-Vs roots now agree with the independent group-velocity
reference within `1.33e-15` relative; previously the error reached `4.43e-6`.
These are historical development-branch measurements, not a statement about
the current public Git history. The fixed-state checks and derivative controls
available in this repository are in
[the regular-integral regression](../tests/python/test_regular_energy_integrals.py)
and [the independent group-velocity reference](../tests/python/test_group_velocity_accuracy_reference.py).
Detailed historical timing reports are kept in the research archive.

## Rayleigh gravity post-correction

The inverse-model helper uses a first-order correction evaluated from the
non-gravitating solution. With flat depth positive downward and positive
gravity magnitude,

$$
\delta c = \int K_g(z) g(z)\,dz,\qquad
K_g = \frac{c^2}{\omega^2 U I_1}\,\rho k y_1 y_3.
$$

The sampled $K_g g$ integral ends at the top of the halfspace. The
normalization $I_1$ includes the halfspace. For `region="solid"` or
`"all"`, add finite layers with the halfspace properties and check
convergence with depth, including the neighboring frequencies used
for the group correction. A node at the truncation depth can hide a
significant tail. The separate [compliance kernels](lowlevel_api.md#seabed-compliance)
integrate the solid material derivatives analytically through the halfspace.

The returned correction estimates $c(g)-c(g=0)$. Subtract it from observed
phase velocities before comparing them with the ordinary non-gravitating
forward solver. The corresponding group correction is

$$
\delta U = \frac{U^2}{c^2}
\left[\left(\frac{2c}{U}-1\right)\delta c
+\omega\frac{d\delta c}{d\omega}\right].
$$

Subtract `delta_u` from the observed group velocity before comparing it with
the non-gravitating solution. For the frequency derivative, the helper samples
two neighboring angular frequencies at a default relative offset of 0.005.
The correction is applied to observations and does not enter the forward
Jacobian or Hessian. Love waves have zero gravity correction here. The shared
`compute_gravity_correction` function accepts only Rayleigh solutions.
These conventions are implemented in
[the gravity helper](../inversion/disper26_inv/gravity.py) and checked against
the fluid Cowling solver in
[the gravity regression](../tests/python/test_gravity_kg_correction.py).
Historical stationarity and Mineos comparison reports are retained in the
research archive; they are not a requirement for running the public examples.

### Analytical phase sensitivity

The [analytical C++ path](../src/gravity/analytical.hpp) integrates the
first-order phase correction for a flat, gravity-free Rayleigh reference.
[`compute_gravity_phase_correction`](public_api.md#analytical-phase-shift)
uses the saved phase speed and the reference group speed at the same
frequency. The existing `compute_gravity_correction` and inversion helper
retain their sampled behavior.

For a downward acceleration $g_i$ constant on each finite layer $i$ and
$g_\infty$ constant in the halfspace, define $B_i=\int_{z_i}^{z_{i+1}}K_g(z)\,dz$.
The returned `layer_coefficients` contain the $B_i$ and `halfspace_coefficient`
contains $B_\infty=\int_{z_{\mathrm{hs}}}^\infty K_g(z)\,dz$. Their units are
seconds. The shift in km/s is

$$
\delta c = \sum_i B_i g_i + B_\infty g_\infty .
$$

Use accelerations in km/s². Keep the model, mode and frequency fixed when
reusing the coefficients. The regional sums retain the original order of
accumulation, so summing the normalized layer values can differ by roundoff.

For each solid interval let $M=\int y y^T\,dz$ with upward state
$y=(u_z,T_{zz},u_r,T_{zr})^T$ and positive integration measure. The
existing analytical energy moments supply $\rho M_{13}$ for the numerator
and $\rho(M_{11}+M_{33})$ for inertia (one-based indices). In a fluid
$u_r=-kT_{zz}/(\rho\omega^2)$ on this reference. Integrate the mixed
displacement and traction moment on the fluid side of each interface.
Long solid layers reuse the analytical energy intervals to stabilize
the eigenfunction reconstruction. This does not affect the direct
[whole-layer Cowling phase search](compound_matrix.md#3-whole-layer-cowling-propagation).

At the halfspace top let $u=(u_z,u_r)^T$. For depth $x$ into the
halfspace the decaying displacement is $\exp(-Dx)u$. Integrating the
derivative of its outer product gives

$$
D Q + Q D^T=u u^T,\qquad
Q=\frac{u u^T+\operatorname{adj}(D)u u^T\operatorname{adj}(D)^T/\det D}
{2\operatorname{tr} D}.
$$

The halfspace adds $\rho Q_{12}$ to the numerator and $\rho\operatorname{tr}Q$
to inertia. This uses the trapped solution and requires no depth cutoff.
All three numerator terms share the factor $c/(\omega U I_1)$.
The implementation divides each numerator by inertia before multiplying
by $1/(kU)$. It removes the arbitrary displacement scale by a power of
two for the halfspace moment calculation and restores its square afterward.

The calculation rejects an untrapped halfspace or a relative mismatch
above $10^{-9}$ between the energy group speed and the supplied value.
That check cannot establish mode identity, guarantee relative accuracy
of cancelling mixed moments or bound the finite-gravity error of a linear
approximation. In deep water at short periods, an evanescent fluid state
can grow too large during reconstruction from the surface. The halfspace
scaling does not protect that earlier step. Treat a failed integral as
unresolved. No second-order or perturbed gravitational potential terms
are included.

The [layer tests](../tests/python/test_gravity_phase_correction.py) compare
individual coefficients and a nonuniform profile with high-precision
derivatives of the loaded boundary determinant. Very slow sediments warrant
particular care. For example, take 3 km of water over 5.2 km of sediment
and a solid halfspace. In that order, $(V_S,V_P,\rho)$ in km/s and g/cm³ are
$(0,1.5,1.03)$, $(0.08,1.6,1.7)$ and $(4.5,8,3.3)$.
In a double-precision test, the first overtone at 200 s passed the
group-speed check but the halfspace shift at $g=0.00980665$ km/s² differed
from the shift based on the determinant derivative by $5.37\times10^{-12}$
km/s. This exceeds the component tolerance
of $4.63\times10^{-12}$ km/s for that case. To reproduce the comparison,
pass the ordinary solution for this model and mode to the layer test helper
`determinant_shifts(solution, [[0., 0., 0.00980665]])[0]`. Compare it with
`0.00980665 * result.halfspace_coefficient`. A small error in a first-order
coefficient gives no bound on the higher-order terms.
