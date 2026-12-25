from pathlib import Path

import numpy as np
import pytest

from rmt_dqkr.cli import main
from rmt_dqkr.compare import compare_data
from rmt_dqkr.dqkr import floquet_operator, spectrum
from rmt_dqkr.pipeline import DEFAULT_ALPHAS, build_dataset, load_reference_csv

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
    assert df["R_0"].between(0, 1 + 1e-12).all()


@pytest.mark.skipif(not (REF / "DQKR_output.csv").exists(), reason="reference CSV absent")
def test_statistically_consistent_with_saved_notebook_output():
    ref = load_reference_csv(REF / "DQKR_output.csv")
    new = build_dataset()
    res = compare_data(new, ref, DEFAULT_ALPHAS)
    # Eigenvector-matrix eigenvalues depend on the LAPACK build, so keep CI bounds coarse.
    assert (res[["ks_p_R", "ks_p_theta", "ks_p_absK"]].min(axis=1) > 1e-4).all()
    assert (res["mean_r_new"] - res["mean_r_ref"]).abs().max() < 0.03


def test_cli_writes_figures_and_comparison(tmp_path):
    assert main(["--out", str(tmp_path), "--reference", str(REF)]) == 0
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
    got = floquet_operator(24, 37.5, a, b, alpha)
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
    pooled = build_dataset(n=60, n_kicks=30, k=300.0, alphas=(1e-2,), kind="floquet")
    per = build_dataset(
        n=60, n_kicks=30, k=300.0, alphas=(1e-2,), kind="floquet", pooling="per-realization"
    )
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
