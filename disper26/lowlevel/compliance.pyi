from typing import List, Literal, Optional, Sequence, TypedDict

import numpy as np

from . import PhysicalParameters, _Array, _FloatVector

__all__ = ["compute_kernels_variational_layer_cake"]

_Branch = Literal["rayleigh", "external_gravity"]
_Matrix = _Array[np.float64]

class _GravityKernels(TypedDict, total=False):
    log_t: _Matrix

class _Kernels(_GravityKernels):
    phase_velocity: _Matrix
    dp_ratio: _Matrix
    normalized_compliance: _Matrix

class _GravityCoordinates(TypedDict, total=False):
    log_t: float

class _Diagnostics(_GravityCoordinates):
    branch: _Branch
    mode: int
    residual: float
    root_evaluations: int
    condition_number: float
    solid_slope: float

class _Result(TypedDict):
    phase_velocity: float
    wavenumber: float
    dp_ratio: float
    normalized_compliance: float
    depth: List[float]
    layer_index: List[int]
    point_kernels: _Kernels
    layer_kernels: _Kernels
    diagnostics: _Diagnostics

def compute_kernels_variational_layer_cake(
    layers: Sequence[PhysicalParameters], thicknesses: _FloatVector,
    half_space: PhysicalParameters, omega: float, *, branch: _Branch,
    phase_velocity: Optional[float] = None, depths: _FloatVector = ...,
) -> _Result: ...
