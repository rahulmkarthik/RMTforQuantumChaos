"""Complex spacing ratios (Sa, Ribeiro, Prosen, PRX 10, 021019 (2020))."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def complex_spacing_ratios(z: np.ndarray) -> np.ndarray:
    """Return z_i = (lam_nn - lam) / (lam_nnn - lam) for every eigenvalue lam.

    nn / nnn are the nearest and next-nearest neighbours of lam in the complex plane.
    The modulus is the radial part r in [0, 1]; the argument is the angle theta.
    Points sitting on an exactly triple (or higher) degenerate eigenvalue have an undefined
    ratio and return NaN; non-finite input raises ValueError.
    """
    z = np.asarray(z, dtype=complex).ravel()
    if z.size < 3:
        raise ValueError("need at least 3 eigenvalues")
    if not np.all(np.isfinite(z)):
        raise ValueError("eigenvalues must be finite")
    # Centre and rescale so squared distances in the KD-tree can neither overflow nor underflow.
    scale = np.max(np.abs(z - z[0]))
    if scale == 0:
        return np.full(z.shape, complex(np.nan, np.nan))
    w = (z - z[0]) / scale
    pts = np.column_stack((w.real, w.imag))
    _, idx = cKDTree(pts).query(pts, k=3)
    lam, nn, nnn = z[idx[:, 0]], z[idx[:, 1]], z[idx[:, 2]]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (nn - lam) / (nnn - lam)
    out[nnn == lam] = complex(np.nan, np.nan)
    return out
