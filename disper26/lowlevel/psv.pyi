from typing import Sequence, TypedDict

import numpy as np

from . import PhysicalParameters, _Array, _FloatVector

__all__ = ["compute_eigenfunctions_rayleigh", "compute_layer_matrix_p_sv"]

_ComplexArray = _Array[np.complex128]

class _RayleighFields(TypedDict):
    depth: _Array[np.float64]
    ur: _ComplexArray
    uz: _ComplexArray
    szz: _ComplexArray
    szr: _ComplexArray
    is_fluid: _Array[np.bool_]

def compute_layer_matrix_p_sv(
    layer: PhysicalParameters, dz: float, omega: float, phase_velocity: float, /,
) -> _ComplexArray: ...
def compute_eigenfunctions_rayleigh(
    layers: Sequence[PhysicalParameters], thicknesses: _FloatVector,
    half_space: PhysicalParameters, omega: float, phase_velocity: float, num_sub_layers: int, /,
) -> _RayleighFields: ...
