"""Low-level layer operations shared by Rayleigh and Love waves.

These are the original disper26py objects. Use angular frequency in rad/s,
distances in km and velocities in km/s. Import feature modules explicitly.
"""

from disper26py import (
    PhysicalParameters,
    compute_group_velocity_ad,
    compute_hv_ratio,
    compute_mode_count,
    create_fluid_parameters,
    create_isotropic_parameters,
    create_vti_layer_from_depth,
    search_roots,
)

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
