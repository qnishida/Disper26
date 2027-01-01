# <img src="docs/disper26_logo.svg" alt="Disper26" width="600">

Disper26 computes Rayleigh and Love surface-wave dispersion in isotropic and
vertically transversely isotropic (VTI) layered media. Its C++, C, Fortran
and Python interfaces provide eigenfunctions, sensitivity kernels and
phase-velocity Hessians.

## What's new in 0.1.109

- **[Seabed compliance](docs/lowlevel_api.md#seabed-compliance).** The experimental
  Python module `disper26.lowlevel.compliance` computes the displacement-to-pressure
  ratio, normalized compliance and sensitivity kernels for Rayleigh waves and
  external gravity waves.
- **[Gravity corrections](examples/README.md#gravity-examples).** Compare a
  first-order phase velocity correction with a direct Cowling solution in
  Python or C++.
- **[Rayleigh waves under a uniform ocean](docs/fluid_layers.md#matching-a-uniform-acoustic-ocean-at-the-seabed).**
  Matching the wavefields at the seabed improves root finding and derivatives
  for slow interface waves.

See the [release notes](docs/release_notes.md) for changes to mode numbering
and residuals.

**Upgrading from 0.1.107 or earlier?** The default
[Earth flattening transform (EFT)](docs/public_api.md#eft-policies) follows
the paper. Use `spherical_ba97_legacy` to reproduce the former
BA97 convention. Supply a wave for explicit flattening with the new defaults.
Flat Earth remains the default geometry.

## Quick start

After [installing Disper26](docs/install.md), compute the fundamental Rayleigh
phase velocity for a 10 km layer over a half-space.

```python
import disper26 as d26

# Layer tops in km, vs and vp in km/s, density in g/cm³, period in seconds.
model = d26.create_model([0., 10.], kind="layer_cake",
                         vs=[3., 4.5], vp=[5.2, 8.], rho=[2.5, 3.3])
solution = d26.compute_dispersion(model, period=5.)
print(f"{solution.phase_velocity:.3f} km/s")  # 2.856 km/s
```

Explore [VTI and isotropic dispersion curves and Rayleigh eigenfunctions to 30 km](examples/README.md#1-model-construction-and-dispersion-curves)
in the practice examples ([Japanese edition](example_jp/README.md)).
For model parameters, units and solver options, see the [API guide](docs/public_api.md)
([Japanese edition](docs_jp/public_api.md)) or the [low-level API reference](docs/lowlevel_api.md).

### Choosing a Python API

Start with `disper26` for models, curves and derivatives. Use
[`disper26.lowlevel`](docs/lowlevel_api.md) to scan a velocity interval
or propagate a layer. The `disper26py` extension also exposes individual
numerical methods. One installation provides all three imports.

The [seabed compliance example](examples/README.md#4-seabed-compliance)
shows how sediment shear-wave speed affects vertical displacement per unit
pressure at the seabed.

Under a uniform ocean, the solver can verify a mode while its speed remains
uncertain. See [how to check a seabed warning](examples/README.md#bed-warning).

## Theory and numerical methods

- [Compound matrices](docs/compound_matrix.md), [eigenfunctions](docs/eigen_function.md), [energy integrals](docs/energy_integral.md) and [fluid layers](docs/fluid_layers.md)
- [Mode counting](docs/mode_counting.md), [Romberg extrapolation](docs/Romberg.md) and [sensitivity methods](docs/sensitivity_implementation_map.md)
- [Naming conventions](docs/naming_convention.md) and the [Japanese low-level reference](docs_jp/lowlevel_api.md)

## Verification

From the repository root in your dedicated environment, run the practice examples as tests.

```sh
python -m pip install '.[test]'
python -m pytest -q tests/python/test_examples.py
```

The [installation guide](docs/install.md) covers the full Python and native test
suites. The [paper guide](paper/README.md) describes historical figure reproduction.
The public tests use bundled inputs. External-program comparisons are maintained separately.

The author used generative AI tools to help derive equations, design
verification procedures, debug the research code, and review the software
documentation. The author checked the derivations and numerical results and
takes responsibility for the software.

## Citation

If you use Disper26, cite the DOI of the software version you used. The [citation metadata](CITATION.cff) identifies this source version. The [Disper26 DOI for all versions](https://doi.org/10.5281/zenodo.24566845)
links to the software archive.

For the numerical methods used in Disper26, please also cite the accompanying preprint.

Kiwamu Nishida (2026). *Surface-Wave Dispersion and Sensitivities in Vertically Transversely Isotropic Media Using Richardson Extrapolation and Automatic Differentiation*. [arXiv:2612.05744v1](https://arxiv.org/abs/2612.05744v1).

Citation is requested as scholarly practice and is not an additional license condition.

## License and attribution

Copyright (C) 2026 Kiwamu Nishida.

Except for third-party components with their own notices, the original
Disper26 software is distributed under the **GNU General Public License,
version 2 or, at your option, any later version** (`GPL-2.0-or-later`).
See [LICENSE](LICENSE) for the full terms. The software is provided without
warranty, including any implied warranty of merchantability or fitness for a
particular purpose.

Third-party components retain their original licenses. Bundled PREM tables and
adapted model inputs are redistributed under **CC BY 4.0**, based on
[EarthScope's data policy](https://resess.unavco.org/data/policies_forms/data-policy/data-license.html).
They come from the IRIS EMC anisotropic PREM table now distributed by
EarthScope. See [NOTICE](NOTICE) for source links, verified fingerprints,
model and data-provider credits, and descriptions of changes. The accompanying
manuscript is distributed separately and is not licensed by this software notice.
