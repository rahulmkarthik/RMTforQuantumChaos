"""``rmt-figures``: build the dataset and figures and check them against random matrices.

``--preset notebook`` instead repeats the original notebook and compares with its saved output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rmt_dqkr.compare import compare_data, compare_images
from rmt_dqkr.figures import draw_hists, draw_scatters
from rmt_dqkr.pipeline import DEFAULT_ALPHAS, NOTEBOOK, build_dataset, load_reference_csv
from rmt_dqkr.reference import check_against_random_matrices


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument(
        "--preset",
        choices=("physical", "notebook"),
        default="physical",
        help="physical: corrected method (default); notebook: the original, for comparison only",
    )
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("archive/reference"),
        help="folder with the notebook's DQKR_output.csv, hists/, scatters/ (notebook preset)",
    )
    p.add_argument("--n", type=int, default=501, help="matrix size, physical preset; use odd")
    p.add_argument(
        "--kicks", type=int, default=30, help="number of kick strengths, physical preset"
    )
    p.add_argument("--no-compare", action="store_true", help="skip the comparison step")
    args = p.parse_args(argv)

    if args.out.resolve() == args.reference.resolve():
        p.error("--out must differ from --reference (would overwrite the saved originals)")
    alphas = DEFAULT_ALPHAS
    physical = args.preset == "physical"
    settings = {"n": args.n, "n_kicks": args.kicks} if physical else NOTEBOOK
    df = build_dataset(alphas=alphas, **settings)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "DQKR_output.csv")
    figs = draw_hists(df, alphas, args.out / "hists") + draw_scatters(
        df, alphas, args.out / "scatters"
    )
    print(f"wrote {len(figs)} figures and DQKR_output.csv to {args.out}/ ({args.preset} preset)")
    if args.no_compare:
        return 0

    if physical:
        table = check_against_random_matrices(df, alphas, args.n, args.kicks)
        path = args.out / "random_matrix_check.md"
        path.write_text(
            "# Rotor against random matrices of the same size\n\n"
            + table.to_markdown(index=False, floatfmt=".4f")
            + "\n",
            encoding="utf-8",
        )
        print(table.to_string(index=False, float_format="%.4f"))
        print(f"full report: {path}")
        return 0

    ref_csv = args.reference / "DQKR_output.csv"
    if not ref_csv.exists():
        print(f"error: reference {ref_csv} not found (use --no-compare to skip)")
        return 2
    ref = load_reference_csv(ref_csv)
    data = compare_data(df, ref, alphas)
    imgs_new = compare_images(df, alphas, args.reference)
    imgs_ref = compare_images(ref, alphas, args.reference)
    with (args.out / "comparison.md").open("w", encoding="utf-8") as f:
        f.write("# Comparison with saved notebook output (notebook preset)\n\n")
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
