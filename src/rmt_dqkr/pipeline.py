"""Build the DQKR dataset: spectra and complex spacing ratios for several alphas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rmt_dqkr.dqkr import SPECTRA, spectrum
from rmt_dqkr.ratios import complex_spacing_ratios

# The notebook wrote 10E-9, 10E-6, 10E-3, i.e. 1e-8, 1e-5, 1e-2.
DEFAULT_ALPHAS = (1e-8, 1e-5, 1e-2)

# Exactly what the original notebook did. For reproduction only: see README, "What was wrong".
NOTEBOOK = {
    "n": 100,
    "n_kicks": 100,
    "k": 1000.0,
    "k_step": 1e-3,
    "a": 0.0,
    "b": 0.0,
    "kind": "eigenvector-matrix",
    "pooling": "pooled",
    "centred": False,
    "trim": 0.0,
}
# Below this relative spread of |K| the spectrum is a circle and has no inner or outer edge.
RING_SPREAD = 0.05


def bulk_mask(eig: np.ndarray, trim: float) -> np.ndarray:
    """Mark eigenvalues away from the inner and outer edge of the spectrum.

    Drops the ``trim`` fraction with the smallest and with the largest |eigenvalue|. Points at an
    edge have neighbours on one side only, which skews the angle. Neighbours are still searched
    among all eigenvalues. A (nearly) unitary spectrum is a circle without edges: nothing dropped.
    """
    if not 0 <= trim < 0.5:
        raise ValueError("trim must be in [0, 0.5)")
    size = np.abs(eig)
    if trim == 0 or np.ptp(size) <= RING_SPREAD * size.max():
        return np.ones(size.shape, dtype=bool)
    lo, hi = np.quantile(size, [trim, 1 - trim])
    return (size >= lo) & (size <= hi)


def build_dataset(
    n: int = 501,
    n_kicks: int = 30,
    k: float = 1000.0,
    a: float = 0.23,
    b: float = 0.31,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    kind: str = "floquet",
    pooling: str = "per-realization",
    k_step: float = 1.0,
    centred: bool = True,
    trim: float = 0.1,
) -> pd.DataFrame:
    """Return a frame with columns T_j (angle), R_j (modulus), K_j (spectrum) per alpha.

    ``n_kicks`` realisations are stacked, with kick strength k + i*k_step for i = 0..n_kicks-1.
    Deterministic: no random numbers are used. ``build_dataset(**NOTEBOOK)`` gives the original
    notebook's version.

    k_step: the notebook's 0.001 moves levels by about 2% of a spacing, so its realisations are
    almost copies of each other. A step of 1 makes them effectively different systems.
    pooling="per-realization" finds neighbours inside each realisation. pooling="pooled"
    (notebook) searches the stacked cloud, where the neighbour is often the same level in the
    next realisation.
    trim: see :func:`bulk_mask`. Trimmed points have NaN in R_j and T_j but stay in K_j.
    """
    if n < 3 or n_kicks < 1:
        raise ValueError("need n >= 3 and n_kicks >= 1")
    if kind not in SPECTRA:
        raise ValueError(f"kind must be one of {SPECTRA}")
    if not alphas or len({f"{x:.0E}" for x in alphas}) != len(alphas):
        raise ValueError("alphas must be non-empty and distinct at one significant digit")
    if not (np.isfinite(k) and np.isfinite(k_step)):
        raise ValueError("k and k_step must be finite")
    if pooling not in ("pooled", "per-realization"):
        raise ValueError("pooling must be 'pooled' or 'per-realization'")
    cols: dict[str, np.ndarray] = {}
    for j, alpha in enumerate(alphas):
        spectra = [
            spectrum(n, k + i * k_step, a, b, alpha, kind=kind, centred=centred)
            for i in range(n_kicks)
        ]
        eig = np.concatenate(spectra)
        if pooling == "pooled":
            ratio = complex_spacing_ratios(eig)
        else:
            ratio = np.concatenate([complex_spacing_ratios(sp) for sp in spectra])
        ratio[~np.concatenate([bulk_mask(sp, trim) for sp in spectra])] = complex(np.nan, np.nan)
        cols[f"T_{j}"] = np.angle(ratio)
        cols[f"R_{j}"] = np.abs(ratio)
        cols[f"K_{j}"] = eig
    df = pd.DataFrame(cols)
    df.attrs["trim"] = trim  # so the random matrices are always trimmed the same way
    df.attrs["alphas"] = tuple(float(x) for x in alphas)  # the order of the T_j, R_j, K_j columns
    return df


def load_reference_csv(path) -> pd.DataFrame:
    """Read the saved notebook CSV, parsing the complex K_j columns."""
    df = pd.read_csv(path, index_col=0)
    for c in df.columns:
        if c.startswith("K_"):
            df[c] = df[c].astype(complex)
    return df
