"""SH layer matrices and Love eigenfunctions at a given phase velocity.

The single-layer matrix uses an elastic solid without background gravity.
Its second argument is a signed distance in km, positive upward.
"""

from disper26py import compute_eigenfunctions_love, compute_layer_matrix_sh

__all__ = ["compute_eigenfunctions_love", "compute_layer_matrix_sh"]
