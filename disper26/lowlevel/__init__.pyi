from typing import Any, List, Sequence, Tuple, TypeVar, Union

import numpy as np

__all__ = [
    "PhysicalParameters",
    "compute_group_velocity_ad",
    "compute_hv_ratio",
    "compute_mode_count",
    "create_fluid_parameters",
    "create_isotropic_parameters",
    "create_vti_layer_from_depth",
    "search_roots",
]

# NumPy 1.20 declares ndarray without type parameters. Keep dtype information
# on newer versions and allow the unsubscripted ndarray on 1.20.
_Scalar = TypeVar("_Scalar", bound=np.generic)
_Array = np.ndarray[Any, np.dtype[_Scalar]]  # type: ignore[type-arg, unused-ignore]
_FloatVector = Union[Sequence[float], _Array[np.float64]]

# The extension has no stubs of its own. All features use this one type.
# The extension's pybind11_type metaclass has no importable Python module.
class _Pybind11Type(type): ...

class PhysicalParameters(metaclass=_Pybind11Type):
    rho: float
    c11: float
    c13: float
    c33: float
    c44: float
    c66: float
    gravity: float
    gravity_internal_scale: float
    gravity_surface_scale: float
    def __init__(self) -> None: ...
    def get_vp(self) -> float: ...
    def get_vs(self) -> float: ...

def create_isotropic_parameters(vs: float, vp: float, rho: float) -> PhysicalParameters: ...
def create_fluid_parameters(
    vp: float, rho: float, gravity: float = 0.0, internal_scale: float = 1.0,
    surface_scale: float = 0.0,
) -> PhysicalParameters: ...
def create_vti_layer_from_depth(
    A: float, C: float, F: float, L: float, N: float, rho: float,
    top_depth: float, bottom_depth: float, /,
) -> Tuple[PhysicalParameters, float]: ...
def search_roots(
    layers: Sequence[PhysicalParameters], thicknesses: _FloatVector,
    half_space: PhysicalParameters, omega: float, c_min: float, c_max: float,
    n_search: int, wave_type: str, /,
) -> List[float]: ...
def compute_mode_count(
    layers: Sequence[PhysicalParameters], thicknesses: _FloatVector,
    half_space: PhysicalParameters, omega: float, phase_velocity: float,
    wave_type: str = "Rayleigh",
) -> int: ...
def compute_group_velocity_ad(
    layers: Sequence[PhysicalParameters], thicknesses: _FloatVector,
    half_space: PhysicalParameters, omega: float, phase_velocity: float, wave_type: str, /,
) -> float: ...
def compute_hv_ratio(
    layers: Sequence[PhysicalParameters], thicknesses: _FloatVector,
    half_space: PhysicalParameters, omega: float, phase_velocity: float, wave_type: str, /,
) -> float: ...
