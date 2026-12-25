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
    assert res["stat_consistent"].all()
    assert (res["mean_r_new"] - res["mean_r_ref"]).abs().max() < 0.02


def test_cli_writes_figures(tmp_path):
    assert main(["--out", str(tmp_path), "--no-compare"]) == 0
    assert (tmp_path / "DQKR_output.csv").exists()
    assert len(list(tmp_path.rglob("*.png"))) == 14
