"""Complex spacing ratios (Sa, Ribeiro, Prosen, PRX 10, 021019 (2020))."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def complex_spacing_ratios(z: np.ndarray) -> np.ndarray:
    """Return z_i = (lam_nn - lam) / (lam_nnn - lam) for every eigenvalue lam.

    nn / nnn are the nearest and next-nearest neighbours of lam in the complex plane.
    The modulus is the radial part r in [0, 1]; the argument is the angle theta.
    """
    z = np.asarray(z, dtype=complex).ravel()
    if z.size < 3:
        raise ValueError("need at least 3 eigenvalues")
    pts = np.column_stack((z.real, z.imag))
    _, idx = cKDTree(pts).query(pts, k=3)
    lam, nn, nnn = z[idx[:, 0]], z[idx[:, 1]], z[idx[:, 2]]
    return (nn - lam) / (nnn - lam)
