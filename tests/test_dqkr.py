from pathlib import Path

import numpy as np
import pytest

from rmt_dqkr.cli import main
from rmt_dqkr.compare import compare_data
from rmt_dqkr.dqkr import floquet_operator, spectrum
from rmt_dqkr.pipeline import (
    DEFAULT_ALPHAS,
    NOTEBOOK,
    build_dataset,
    bulk_mask,
    load_reference_csv,
)
from rmt_dqkr.reference import check_against_random_matrices

REF = Path(__file__).resolve().parents[1] / "archive" / "reference"


def test_unitary_without_dissipation():
    u = floquet_operator(32, 50.0, 0, 0, 0.0)
    assert np.allclose(u.conj().T @ u, np.eye(32), atol=1e-9)


def test_dissipation_contracts_spectrum():
    ev = spectrum(32, 50.0, 0, 0, 0.05, kind="floquet")
    assert np.all(np.abs(ev) < 1.0)
    assert np.abs(ev).mean() < np.abs(spectrum(32, 50.0, 0, 0, 1e-8, kind="floquet")).mean()


def test_deterministic_and_bad_kind():
    assert np.array_equal(
        floquet_operator(16, 20, 0, 0, 0.01), floquet_operator(16, 20, 0, 0, 0.01)
    )
    with pytest.raises(ValueError):
        spectrum(8, 1, 0, 0, 0.1, kind="nope")


def test_dataset_shape():
    df = build_dataset(n=20, n_kicks=5, k=30.0)
    assert df.shape == (100, 9)
    assert df["R_0"].dropna().between(0, 1 + 1e-12).all()


@pytest.mark.skipif(not (REF / "DQKR_output.csv").exists(), reason="reference CSV absent")
def test_statistically_consistent_with_saved_notebook_output():
    ref = load_reference_csv(REF / "DQKR_output.csv")
    new = build_dataset(**NOTEBOOK)
    res = compare_data(new, ref, DEFAULT_ALPHAS)
    # Eigenvector-matrix eigenvalues depend on the LAPACK build, so keep CI bounds coarse.
    assert (res[["ks_p_R", "ks_p_theta", "ks_p_absK"]].min(axis=1) > 1e-4).all()
    assert (res["mean_r_new"] - res["mean_r_ref"]).abs().max() < 0.03


def test_cli_writes_figures_and_comparison(tmp_path):
    assert main(["--preset", "notebook", "--out", str(tmp_path), "--reference", str(REF)]) == 0
    assert (tmp_path / "DQKR_output.csv").exists()
    assert len(list(tmp_path.rglob("*.png"))) == 14
    report = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "scatters/CSR_Scatter_1E-02.png | Eig_Scatter_1E-02.png" in report.replace("  ", " ")
    assert "missing" not in report
    assert "shape-differs" not in report


def _notebook_floquet(n, k, a, b, alpha):
    """Verbatim copy of the original notebook's time_evo up to the eigendecomposition."""
    i = np.reshape(np.tile(np.arange(0, n), n), (n, n))
    j = np.reshape(np.repeat(np.arange(0, n), n), (n, n))
    m = np.arange(0, n)
    c = np.square(m + b) * (-1j * np.pi / n) * (1 - 1j * alpha)
    t = np.outer(i - j, m + b).reshape((n, n, n)) * (1j * 2 * np.pi / n)
    bmat = np.sum(np.exp(c + t), axis=2)
    amat = np.exp(-1j * n * k / (2 * np.pi) * np.cos((2 * np.pi / n) * (i + a))) / n
    return amat * bmat


@pytest.mark.parametrize("a,b,alpha", [(0, 0, 1e-2), (0.3, 0.7, 0.05), (0, 0.25, 0.0)])
def test_operator_matches_notebook_formula(a, b, alpha):
    got = floquet_operator(24, 37.5, a, b, alpha, centred=False)
    assert np.allclose(got, _notebook_floquet(24, 37.5, a, b, alpha), atol=1e-12)


def test_validation():
    with pytest.raises(ValueError):
        floquet_operator(8, 1.0, 0, 0, -0.1)
    with pytest.raises(ValueError):
        build_dataset(n=8, n_kicks=0)
    with pytest.raises(ValueError):
        build_dataset(n=8, n_kicks=2, pooling="x")


def test_per_realization_removes_cross_kick_bias():
    # Physical spectrum, strong dissipation: pooling across kicks gives a spurious <r> -> 1.
    kw = {"n": 60, "n_kicks": 30, "k": 300.0, "k_step": 1 / 300, "alphas": (1e-2,)}
    pooled = build_dataset(**kw, pooling="pooled")
    per = build_dataset(**kw)
    assert pooled["R_0"].mean() > per["R_0"].mean() + 0.05


def test_compare_data_flags_nan_and_row_mismatch():
    df = build_dataset(n=12, n_kicks=4, k=30.0, alphas=(1e-2,))
    bad = df.copy()
    bad.loc[0, "T_0"] = np.nan
    assert not compare_data(bad, df, (1e-2,))["stat_consistent"].iloc[0]
    with pytest.raises(ValueError):
        compare_data(df.iloc[:-1], df, (1e-2,))


def test_nonfinite_parameters_rejected():
    with pytest.raises(ValueError):
        floquet_operator(4, 1.0, 0.0, 0.0, float("nan"))
    with pytest.raises(ValueError):
        floquet_operator(4.5, 1.0, 0.0, 0.0, 0.1)


def test_operator_matches_published_formula():
    """Jaiswal, Prakash, Pandey, arXiv:1904.12484, eq. (20), hbar = 2*pi/n units, b = 0."""
    n, k, a, alpha = 15, 40.0, 0.2, 0.03
    half = (n - 1) // 2
    ls = np.arange(-half, half + 1)
    want = np.empty((n, n), dtype=complex)
    for row in range(n):
        for col in range(n):
            g = np.exp(
                -1j * np.pi / n * (1 - 1j * alpha) * ls**2 + 2j * np.pi / n * ls * (col - row)
            )
            kick = np.exp(-1j * n * k / (2 * np.pi) * np.cos(2 * np.pi * (col + a) / n))
            want[row, col] = kick * g.sum() / n
    assert np.allclose(floquet_operator(n, k, a, 0.0, alpha), want, atol=1e-12)


def test_zero_offsets_keep_parity_and_generic_offsets_break_it():
    n = 21
    flip = np.eye(n)[(-np.arange(n)) % n]  # position i -> -i
    sym = floquet_operator(n, 50.0, 0, 0, 0.01)
    assert np.allclose(flip @ sym @ flip, sym, atol=1e-9)
    broken = floquet_operator(n, 50.0, 0.23, 0.31, 0.01)
    assert not np.allclose(flip @ broken @ flip, broken, atol=1e-2)


def test_default_method_agrees_with_random_matrices():
    n, kicks = 201, 40
    df = build_dataset(n=n, n_kicks=kicks, alphas=(1e-8, 1e-2))
    res = check_against_random_matrices(df, (1e-8, 1e-2), n, kicks)
    assert list(res["ensemble"]) == ["CUE", "GinUE"]
    for stat in ("r", "cos"):  # within 4 combined standard errors; deterministic, so no flakes
        gap = (res[f"rotor_mean_{stat}"] - res[f"rmt_mean_{stat}"]).abs()
        assert (gap < 4 * np.hypot(res[f"rotor_se_{stat}"], res[f"rmt_se_{stat}"])).all(), stat


def test_trim_is_taken_from_the_dataset():
    df = build_dataset(n=41, n_kicks=3, alphas=(1e-2,), trim=0.2)
    assert df.attrs["trim"] == 0.2
    df.attrs.clear()
    with pytest.raises(ValueError, match="trim"):
        check_against_random_matrices(df, (1e-2,), 41, 3)


@pytest.mark.parametrize(
    "bad",
    [["--n", "40"], ["--n", "3001"], ["--kicks", "1"], ["--preset", "notebook", "--n", "41"]],
)
def test_cli_refuses_bad_sizes(tmp_path, bad):
    with pytest.raises(SystemExit) as e:
        main(["--out", str(tmp_path), *bad])
    assert e.value.code == 2


def test_notebook_method_does_not_agree_with_random_matrices():
    df = build_dataset(**NOTEBOOK)
    # Ginibre has <cos theta> near -0.24; the notebook's own numbers are near zero.
    assert abs(np.cos(df["T_2"]).mean()) < 0.1


def test_bulk_mask():
    ring = np.linspace(0.2, 1.0, 100).astype(complex)
    assert bulk_mask(ring, 0.1).sum() == 80
    assert bulk_mask(np.exp(1j * np.linspace(0, 6, 50)), 0.1).all()
    with pytest.raises(ValueError):
        bulk_mask(ring, 0.5)


def test_cli_physical_preset(tmp_path):
    assert main(["--out", str(tmp_path), "--n", "41", "--kicks", "3"]) == 0
    assert len(list(tmp_path.rglob("*.png"))) == 14
    report = (tmp_path / "random_matrix_check.md").read_text(encoding="utf-8")
    assert "GinUE" in report
    assert all(tag in report for tag in ("1e-08", "1e-05", "1e-02"))  # not rounded to 0.0000


def test_check_rejects_alphas_in_another_order():
    df = build_dataset(alphas=(1e-2, 1e-8), n=21, n_kicks=2)
    assert len(check_against_random_matrices(df, (1e-2, 1e-8), 21, 2)) == 2
    with pytest.raises(ValueError, match="order"):
        check_against_random_matrices(df, (1e-8, 1e-2), 21, 2)
