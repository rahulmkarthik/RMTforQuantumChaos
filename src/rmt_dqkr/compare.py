"""Compare regenerated output with the saved notebook CSV and PNGs."""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from rmt_dqkr.figures import draw_hists, draw_scatters

# The notebook saved the two scatter families under swapped names.
LEGACY_NAME = {"CSR_Scatter": "Eig_Scatter", "Eig_Scatter": "CSR_Scatter"}
KS_ALPHA = 0.01


def ratio_stats(df: pd.DataFrame, j: int) -> dict[str, float]:
    k = df[f"K_{j}"].to_numpy(dtype=complex)
    return {
        "mean_r": float(df[f"R_{j}"].mean()),
        "mean_cos_theta": float(np.cos(df[f"T_{j}"]).mean()),
        "mean_abs_K": float(np.abs(k).mean()),
    }


def compare_data(new: pd.DataFrame, ref: pd.DataFrame, alphas) -> pd.DataFrame:
    """Row-wise and statistical comparison of two datasets, one row per alpha.

    Caveats: KS tests treat the pooled points as independent (they are correlated), nine
    tests are run without multiple-testing correction, and the sorted-K difference uses
    lexicographic complex ordering, so it is only indicative. The phase of K is not tested, and
    the KS test on theta is linear, so it depends on the branch cut at +-pi.
    """
    if len(new) != len(ref):
        raise ValueError(f"row counts differ: {len(new)} vs {len(ref)}")
    rows = []
    for j, alpha in enumerate(alphas):
        kn, kr = new[f"K_{j}"].to_numpy(complex), ref[f"K_{j}"].to_numpy(complex)
        sn, sr = ratio_stats(new, j), ratio_stats(ref, j)
        ks_r = ks_2samp(new[f"R_{j}"], ref[f"R_{j}"])
        ks_t = ks_2samp(new[f"T_{j}"], ref[f"T_{j}"])
        ks_k = ks_2samp(np.abs(kn), np.abs(kr))
        rows.append(
            {
                "alpha": alpha,
                "rowwise_max_abs_dK": float(np.abs(kn - kr).max()),
                "rowwise_identical": bool(np.allclose(kn, kr, atol=1e-9, rtol=0.0)),
                "max_abs_dK_sorted": float(np.abs(np.sort_complex(kn) - np.sort_complex(kr)).max()),
                "mean_r_new": sn["mean_r"],
                "mean_r_ref": sr["mean_r"],
                "mean_cos_new": sn["mean_cos_theta"],
                "mean_cos_ref": sr["mean_cos_theta"],
                "mean_absK_new": sn["mean_abs_K"],
                "mean_absK_ref": sr["mean_abs_K"],
                "ks_p_R": float(ks_r.pvalue),
                "ks_p_theta": float(ks_t.pvalue),
                "ks_p_absK": float(ks_k.pvalue),
                "stat_consistent": all(
                    bool(np.isfinite(q) and q > KS_ALPHA)
                    for q in (ks_r.pvalue, ks_t.pvalue, ks_k.pvalue)
                ),
            }
        )
    return pd.DataFrame(rows)


def compare_images(df: pd.DataFrame, alphas, ref_dir: Path) -> pd.DataFrame:
    """Render figures from ``df`` and diff them pixel-wise against the saved PNGs."""
    ref_dir = Path(ref_dir)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        made = draw_hists(df, alphas, tmp / "hists") + draw_scatters(df, alphas, tmp / "scatters")
        for path in made:
            sub = path.parent.name
            name = path.name
            stem, _, tail = name[:-4].rpartition("_")
            legacy_stem = LEGACY_NAME.get(stem, stem) if sub == "scatters" else stem
            legacy = (
                f"{legacy_stem}_{tail}.png" if stem in LEGACY_NAME or tail[0].isdigit() else name
            )
            if sub == "hists" and not tail[0].isdigit():
                legacy = name
            ref_png = ref_dir / sub / legacy
            if not ref_png.exists():
                rows.append({"figure": f"{sub}/{name}", "saved": legacy, "status": "missing"})
                continue
            a, b = mpimg.imread(path)[..., :3], mpimg.imread(ref_png)[..., :3]
            if a.shape != b.shape:
                rows.append(
                    {
                        "figure": f"{sub}/{name}",
                        "saved": legacy,
                        "status": "shape-differs",
                        "shape_new": str(a.shape),
                        "shape_saved": str(b.shape),
                    }
                )
                continue
            d = np.abs(a - b).max(axis=2)
            rows.append(
                {
                    "figure": f"{sub}/{name}",
                    "saved": legacy,
                    "status": "compared",
                    "mean_abs_pixel_diff": float(d.mean()),
                    "frac_pixels_differ": float((d > 0.05).mean()),
                }
            )
    return pd.DataFrame(rows)
