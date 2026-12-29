"""P-SV layer matrices and Rayleigh eigenfunctions at a given phase velocity.

The single-layer matrix uses an elastic solid without background gravity.
Its second argument is a signed distance in km, positive upward.
"""

from disper26py import compute_eigenfunctions_rayleigh, compute_layer_matrix_p_sv

__all__ = ["compute_eigenfunctions_rayleigh", "compute_layer_matrix_p_sv"]
