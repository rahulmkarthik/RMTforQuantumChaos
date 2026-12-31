"""Random matrices of the same size as the rotor, trimmed the same way."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rmt_dqkr.pipeline import RING_SPREAD, bulk_mask
from rmt_dqkr.ratios import complex_spacing_ratios

SEED = 20261230


def random_spectrum(ensemble: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Eigenvalues of one CUE (unitary) or GinUE (independent complex Gaussian) matrix."""
    g = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    if ensemble == "GinUE":
        return np.linalg.eigvals(g)
    if ensemble == "CUE":
        q, r = np.linalg.qr(g)
        d = np.diagonal(r)
        return np.linalg.eigvals(q * (d / np.abs(d)))  # phase fix makes q Haar-distributed
    raise ValueError("ensemble must be 'CUE' or 'GinUE'")


def _summary(per_matrix: list[np.ndarray]) -> dict[str, float]:
    """Mean and standard error, treating each matrix (not each level) as one sample."""
    r = np.array([np.nanmean(np.abs(z)) for z in per_matrix])
    c = np.array([np.nanmean(np.cos(np.angle(z))) for z in per_matrix])
    root = np.sqrt(len(per_matrix))
    return {
        "mean_r": r.mean(),
        "se_r": r.std(ddof=1) / root,
        "mean_cos": c.mean(),
        "se_cos": c.std(ddof=1) / root,
    }


def check_against_random_matrices(
    df: pd.DataFrame, alphas, n: int, n_kicks: int, seed: int = SEED
) -> pd.DataFrame:
    """One row per alpha: rotor ratios beside the matching ensemble.

    The ensemble is chosen from the shape of the spectrum, before any ratio is looked at: CUE if
    it is still a circle, GinUE if friction has spread it over a ring. ``n_kicks`` must be >= 2.
    The trim is read from ``df.attrs``, so both sides are always treated the same way.
    """
    if n_kicks < 2 or len(df) != n * n_kicks:
        raise ValueError("need n_kicks >= 2 and n * n_kicks rows")
    if "trim" not in df.attrs:
        raise ValueError("df has no recorded trim; build it with build_dataset")
    if tuple(float(x) for x in alphas) != df.attrs.get("alphas"):
        raise ValueError(f"alphas must match the dataset's own order: {df.attrs.get('alphas')}")
    trim = df.attrs["trim"]
    rng = np.random.default_rng(seed)
    refs: dict[str, dict[str, float]] = {}
    for name in ("CUE", "GinUE"):
        mats = []
        for _ in range(n_kicks):
            ev = random_spectrum(name, n, rng)
            mats.append(complex_spacing_ratios(ev)[bulk_mask(ev, trim)])
        refs[name] = _summary(mats)
    rows = []
    for j, alpha in enumerate(alphas):
        z = df[f"R_{j}"].to_numpy() * np.exp(1j * df[f"T_{j}"].to_numpy())
        size = np.abs(df[f"K_{j}"].to_numpy(complex)[:n])
        name = "CUE" if np.ptp(size) <= RING_SPREAD * size.max() else "GinUE"
        rotor, ref = _summary(np.split(z, n_kicks)), refs[name]
        rows.append(
            {"alpha": f"{alpha:.0e}", "ensemble": name}
            | {f"rotor_{k}": v for k, v in rotor.items()}
            | {f"rmt_{k}": v for k, v in ref.items()}
        )
    return pd.DataFrame(rows)
