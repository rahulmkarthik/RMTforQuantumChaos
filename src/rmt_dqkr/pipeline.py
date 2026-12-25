"""Build the DQKR dataset: spectra and complex spacing ratios for several alphas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rmt_dqkr.dqkr import spectrum
from rmt_dqkr.ratios import complex_spacing_ratios

# The notebook wrote 10E-9, 10E-6, 10E-3, i.e. 1e-8, 1e-5, 1e-2.
DEFAULT_ALPHAS = (1e-8, 1e-5, 1e-2)


def build_dataset(
    n: int = 100,
    n_kicks: int = 100,
    k: float = 1000.0,
    a: float = 0.0,
    b: float = 0.0,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    kind: str = "eigenvector-matrix",
) -> pd.DataFrame:
    """Return a frame with columns T_j (angle), R_j (modulus), K_j (spectrum) per alpha.

    ``n_kicks`` realisations are stacked, with kick strength k + i/k for i = 0..n_kicks-1,
    exactly as in the original notebook. Deterministic: no random numbers are used.
    """
    cols: dict[str, np.ndarray] = {}
    for j, alpha in enumerate(alphas):
        eig = np.concatenate(
            [spectrum(n, k + i / k, a, b, alpha, kind=kind) for i in range(n_kicks)]
        )
        ratio = complex_spacing_ratios(eig)
        cols[f"T_{j}"] = np.angle(ratio)
        cols[f"R_{j}"] = np.abs(ratio)
        cols[f"K_{j}"] = eig
    return pd.DataFrame(cols)


def load_reference_csv(path) -> pd.DataFrame:
    """Read the saved notebook CSV, parsing the complex K_j columns."""
    df = pd.read_csv(path, index_col=0)
    for c in df.columns:
        if c.startswith("K_"):
            df[c] = df[c].astype(complex)
    return df
