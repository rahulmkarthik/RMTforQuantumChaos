"""``rmt-figures``: regenerate dataset and figures, and compare with the saved originals."""

from __future__ import annotations

import argparse
from pathlib import Path

from rmt_dqkr.compare import compare_data, compare_images
from rmt_dqkr.figures import draw_hists, draw_scatters
from rmt_dqkr.pipeline import DEFAULT_ALPHAS, build_dataset, load_reference_csv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("archive/reference"),
        help="folder with DQKR_output.csv, hists/, scatters/ from the notebooks",
    )
    p.add_argument(
        "--spectrum",
        choices=("eigenvector-matrix", "floquet"),
        default="eigenvector-matrix",
        help="eigenvector-matrix reproduces the notebook; floquet is the physical spectrum",
    )
    p.add_argument(
        "--pooling",
        choices=("pooled", "per-realization"),
        default="pooled",
        help="pooled reproduces the notebook; per-realization is statistically sound",
    )
    p.add_argument("--no-compare", action="store_true")
    args = p.parse_args(argv)

    if args.out.resolve() == args.reference.resolve():
        p.error("--out must differ from --reference (would overwrite the saved originals)")
    alphas = DEFAULT_ALPHAS
    df = build_dataset(alphas=alphas, kind=args.spectrum, pooling=args.pooling)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "DQKR_output.csv")
    figs = draw_hists(df, alphas, args.out / "hists") + draw_scatters(
        df, alphas, args.out / "scatters"
    )
    print(f"wrote {len(figs)} figures and DQKR_output.csv to {args.out}/")

    ref_csv = args.reference / "DQKR_output.csv"
    if args.no_compare:
        return 0
    if not ref_csv.exists():
        print(f"error: reference {ref_csv} not found (use --no-compare to skip)")
        return 2
    ref = load_reference_csv(ref_csv)
    data = compare_data(df, ref, alphas)
    imgs_new = compare_images(df, alphas, args.reference)
    imgs_ref = compare_images(ref, alphas, args.reference)
    with (args.out / "comparison.md").open("w", encoding="utf-8") as f:
        f.write(f"# Comparison with saved notebook output ({args.spectrum}, {args.pooling})\n\n")
        f.write("## Data (new vs DQKR_output.csv)\n\n" + data.to_markdown(index=False) + "\n\n")
        f.write(
            "## Figures rendered from NEW data vs saved PNGs\n\n"
            + imgs_new.to_markdown(index=False)
            + "\n\n"
        )
        f.write(
            "## Figures rendered from SAVED CSV vs saved PNGs (plotting code check)\n\n"
            + imgs_ref.to_markdown(index=False)
            + "\n"
        )
    print(data.to_string(index=False))
    print(f"full report: {args.out / 'comparison.md'}")
    return 0
