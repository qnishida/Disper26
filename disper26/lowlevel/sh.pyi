from typing import Sequence, TypedDict

import numpy as np

from . import PhysicalParameters, _Array, _FloatVector

__all__ = ["compute_eigenfunctions_love", "compute_layer_matrix_sh"]

_ComplexArray = _Array[np.complex128]

class _LoveFields(TypedDict):
    depth: _Array[np.float64]
    uy: _ComplexArray
    tyz: _ComplexArray

def compute_layer_matrix_sh(
    layer: PhysicalParameters, dz: float, omega: float, phase_velocity: float, /,
) -> _ComplexArray: ...
def compute_eigenfunctions_love(
    layers: Sequence[PhysicalParameters], thicknesses: _FloatVector,
    half_space: PhysicalParameters, omega: float, phase_velocity: float, num_sub_layers: int, /,
) -> _LoveFields: ...
