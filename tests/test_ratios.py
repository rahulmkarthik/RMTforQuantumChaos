"""Complex spacing ratio tests, including known random-matrix results.

Sources
-------
Sa, Ribeiro, Prosen, "Complex Spacing Ratios: A Signature of Dissipative Quantum Chaos",
Phys. Rev. X 10, 021019 (2020), arXiv:1910.12784:
  * uncorrelated (2D Poisson) points: <r> = 2/3 exactly, <cos theta> = 0;
  * large-N complex Ginibre (GinUE): <r> = 0.73810(18), <-cos theta> = 0.24051(61).
"""

import numpy as np
import pytest

from rmt_dqkr.ratios import complex_spacing_ratios


def test_hand_worked_example():
    # lam = 0 has nearest neighbour 1 and next-nearest 2j  ->  z = 1 / (2j) = -0.5j
    z = complex_spacing_ratios(np.array([0, 1, 2j, 10 + 10j]))
    assert z[0] == pytest.approx(-0.5j)
    assert abs(z[0]) == pytest.approx(0.5)
    assert np.angle(z[0]) == pytest.approx(-np.pi / 2)


def test_ratio_modulus_at_most_one():
    rng = np.random.default_rng(0)
    z = complex_spacing_ratios(rng.normal(size=500) + 1j * rng.normal(size=500))
    assert np.all(np.abs(z) <= 1 + 1e-12)


def test_too_few_points():
    with pytest.raises(ValueError):
        complex_spacing_ratios(np.array([0, 1]))


def test_poisson_matches_sa_ribeiro_prosen():
    rng = np.random.default_rng(1)
    pts = rng.uniform(size=40000) + 1j * rng.uniform(size=40000)
    z = complex_spacing_ratios(pts)
    assert np.abs(z).mean() == pytest.approx(2 / 3, abs=0.01)
    assert np.cos(np.angle(z)).mean() == pytest.approx(0.0, abs=0.01)


def test_ginue_matches_sa_ribeiro_prosen():
    rng = np.random.default_rng(2)
    n, reps = 300, 20
    ratios = []
    for _ in range(reps):
        m = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
        ev = np.linalg.eigvals(m)
        # Spectrum is a uniform disc of radius sqrt(n): keep ratios of bulk points only
        # (neighbours are found among all eigenvalues, so the cut adds no bias).
        ratios.append(complex_spacing_ratios(ev)[np.abs(ev) < 0.8 * np.sqrt(n)])
    z = np.concatenate(ratios)
    assert np.abs(z).mean() == pytest.approx(0.7381, abs=0.01)
    assert -np.cos(np.angle(z)).mean() == pytest.approx(0.2405, abs=0.02)


def test_degenerate_and_nonfinite_inputs():
    z = complex_spacing_ratios(np.array([0, 0, 0, 1], dtype=complex))
    assert np.isnan(z[:3]).all()
    with pytest.raises(ValueError):
        complex_spacing_ratios(np.array([0, 1, np.nan]))


def test_affine_invariance():
    rng = np.random.default_rng(3)
    pts = rng.normal(size=60) + 1j * rng.normal(size=60)
    assert np.allclose(complex_spacing_ratios(pts), complex_spacing_ratios(2.5j * pts + 3 - 1j))


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_extreme_scales(scale):
    z = np.array([0, 1, 2.2j, 3 + 3j, -2 + 1j]) * scale
    ref = complex_spacing_ratios(np.array([0, 1, 2.2j, 3 + 3j, -2 + 1j]))
    assert np.allclose(complex_spacing_ratios(z), ref)


def test_cluster_far_from_origin_and_huge_range():
    r = complex_spacing_ratios(np.array([1e8, 0.0, 1e-10, 3e-10]))
    assert r[1] == pytest.approx(1 / 3) and r[2] == pytest.approx(-0.5)
    with np.errstate(all="ignore"):
        try:
            r = complex_spacing_ratios(np.array([0.0, 1e-200, 2.5e-200, 1e200]))
        except ValueError:
            return
    assert np.all(np.isnan(r) | (np.abs(r) <= 1 + 1e-9))
    r = complex_spacing_ratios(np.array([-1e308, 1e308, 0.0]))
    assert np.all(np.abs(r) <= 1 + 1e-9)


@pytest.mark.parametrize("gap", [1e-155, 1e-160, 1e-163])
def test_tiny_relative_gaps_raise_instead_of_returning_wrong_ratios(gap):
    rng = np.random.default_rng(4)
    pts = np.concatenate([[1.0 + 0j], 1.0 + gap * (rng.normal(size=4) + 1j * rng.normal(size=4))])
    with pytest.raises(ValueError):
        complex_spacing_ratios(pts)
