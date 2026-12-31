"""Figures: ratio histograms and polar scatters (same style as the original notebook)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _tag(alpha: float) -> str:
    return f"{alpha:.0E}"


def draw_hists(df: pd.DataFrame, alphas, out: Path) -> list[Path]:
    """Per-alpha AMPD (angle) and RMPD (radius) histograms plus overlays over all alphas."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    # Trimming keeps a different number of points per alpha, so raw counts would not compare.
    # Without trimming, the angle overlay keeps the notebook's raw counts.
    angle_density = df.attrs.get("trim", 0) > 0
    for j, alpha in enumerate(alphas):
        for col, name, color, label, xl in (
            (f"T_{j}", "AMPD_DQRK", "blue", "Q(θ)", "θ"),
            (f"R_{j}", "RMPD_DQKR", "orange", "Q(R)", "R"),
        ):
            fig = plt.figure(figsize=(10, 10), layout="tight")
            plt.hist(df[col].dropna(), density=True, color=color, label=label, bins=150)
            plt.title(f"{name[:4]} of the DQKR - alpha={alpha}")
            plt.xlabel(xl)
            plt.ylabel("freq")
            plt.legend()
            path = out / f"{name}_{_tag(alpha)}.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            written.append(path)
    for prefix, name, density, xl in (
        ("T", "AMPD_DQRK", angle_density, "θ"),
        ("R", "RMPD_DQKR", True, "R"),
    ):
        fig = plt.figure(figsize=(10, 10), layout="tight")
        for j, alpha in enumerate(alphas):
            data = df[f"{prefix}_{j}"].dropna()
            plt.hist(data, density=density, label=f"alpha={alpha}", bins=200)
        plt.title(f"{name[:4]} of the DQKR")
        plt.xlabel(xl)
        plt.ylabel("probability density" if density and angle_density else "freq")
        plt.legend()
        path = out / f"{name}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    return written


def draw_scatters(df: pd.DataFrame, alphas, out: Path) -> list[Path]:
    """Polar scatters. CSR_Scatter = (theta, r) of the ratios; Eig_Scatter = the spectrum.

    NOTE: the original notebook saved these under swapped file names (the file called
    Eig_Scatter held the ratio plot). Here names match contents; see README.
    """
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for j, alpha in enumerate(alphas):
        k_arr = np.array(df[f"K_{j}"], dtype=complex)
        for name, theta, r, title in (
            ("CSR_Scatter", df[f"T_{j}"], df[f"R_{j}"], "CSR Scatter"),
            ("Eig_Scatter", np.angle(k_arr), np.abs(k_arr), "Eig Scatter"),
        ):
            fig = plt.figure(figsize=(10, 10), layout="tight")
            ax = fig.add_subplot(projection="polar")
            ax.scatter(theta, r, s=3, alpha=0.75)
            ax.set_title(f"{title} of the DQKR - alpha={alpha}")
            path = out / f"{name}_{_tag(alpha)}.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            written.append(path)
    return written
