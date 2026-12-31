"""Complex spacing ratios (Sa, Ribeiro, Prosen, PRX 10, 021019 (2020))."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

_MIN_DIST = 1e-150  # relative to the largest |component|; below this squared distances fail
_RANGE_MSG = "dynamic range of eigenvalues too large for a reliable neighbour search"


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
    # Rescale (no shift, so nothing cancels) to keep squared distances in the KD-tree finite.
    scale = max(np.max(np.abs(z.real)), np.max(np.abs(z.imag)))
    if scale == 0:
        return np.full(z.shape, complex(np.nan, np.nan))
    w = z / scale
    if np.any((z != 0) & (w == 0)):
        raise ValueError(_RANGE_MSG)
    pts = np.column_stack((w.real, w.imag))
    k = min(4, w.size)
    _, idx = cKDTree(pts).query(pts, k=k)
    # Drop the point itself by index (robust to exact ties), keep the next two neighbours.
    not_self = idx != np.arange(w.size)[:, None]
    order = np.argsort(~not_self, axis=1, kind="stable")[:, :2]
    nbr = np.take_along_axis(idx, order, axis=1)
    # cKDTree orders by squared distance, which is unreliable below ~1e-154. Check the chosen
    # neighbours with an underflow-safe hypot and refuse rather than return wrong ratios.
    diff = pts[nbr] - pts[:, None, :]
    d_chosen = np.hypot(diff[..., 0], diff[..., 1])
    if np.any((d_chosen > 0) & (d_chosen < _MIN_DIST)):
        raise ValueError(_RANGE_MSG)
    lam, nn, nnn = w, w[nbr[:, 0]], w[nbr[:, 1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (nn - lam) / (nnn - lam)
    out[nnn == lam] = complex(np.nan, np.nan)
    if np.nanmax(np.abs(out), initial=0.0) > 1 + 1e-9:
        raise ValueError(_RANGE_MSG)
    return out
