"""Experimental seabed compliance and kernels for a fixed ocean.

Both the supplied Rayleigh root and the external gravity wave use zero
solid gravity. Depths are in km below the seabed.
"""

from disper26py import compliance as _compliance

compute_kernels_variational_layer_cake = _compliance.compute_kernels_variational_layer_cake

__all__ = ["compute_kernels_variational_layer_cake"]
