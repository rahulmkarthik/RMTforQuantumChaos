# RMTforQuantumChaos

Do the energy levels of a leaky quantum system look like random-matrix eigenvalues?
This package builds the **dissipative quantum kicked rotor** (DQKR) and measures its
**complex spacing ratios** to find out.

## The physics in plain English

* **Kicked rotor.** A spinning bar gets a sharp kick once per period. Classically it turns chaotic
  when the kicks are strong. Quantum mechanically, one period is a matrix `U` (the *Floquet
  operator*); its eigenvalues are the allowed "quasi-energies".
* **Dissipative.** Add a little friction `alpha`. `U` is no longer unitary, so its eigenvalues
  leave the unit circle and spread over the complex plane.
* **Random-matrix test.** Chaotic systems have eigenvalues that repel each other like those of a
  random matrix; regular systems have uncorrelated ("Poisson") eigenvalues. The raw spacing is
  hard to compare because the density varies. Sá, Ribeiro and Prosen's trick: for each
  eigenvalue `λ`, take its nearest neighbour `λ1` and next-nearest `λ2`, and form

  `z = (λ1 − λ) / (λ2 − λ)`,  `r = |z|`,  `θ = arg z`.

  The local density cancels. Uncorrelated points give a flat disc (`⟨r⟩ = 2/3`, `⟨cos θ⟩ = 0`);
  random non-Hermitian matrices (complex Ginibre) give `⟨r⟩ ≈ 0.738`, `⟨cos θ⟩ ≈ −0.24`
  (repulsion keeps `λ1` and `λ2` on opposite sides of `λ`).

### Worked example (also a unit test)

Eigenvalues `0`, `1`, `2i`, `10+10i`. Take `λ = 0`: nearest is `1`, next-nearest is `2i`. Then
`z = 1 / (2i) = −0.5i`, so `r = 0.5` and `θ = −90°`. Do that for every point and histogram
`r` and `θ`: that is the figure set below.

```python
from rmt_dqkr import complex_spacing_ratios
import numpy as np
print(complex_spacing_ratios(np.array([0, 1, 2j, 10 + 10j]))[0])   # -0.5j
```

## Result

With almost no friction the rotor's levels behave like those of a random unitary matrix. In a narrow
range of friction (tested: 5e-3 and 1e-2 at N = 501) they behave like those of a random non-Hermitian
matrix. Stronger friction breaks the agreement. Everything is compared with random matrices of the
same size, treated the same way; ± is one standard error over 30 matrices.

| friction α | compared with | ⟨r⟩ rotor / random | ⟨cos θ⟩ rotor / random |
|---|---|---|---|
| 1e-8 | unitary (CUE) | 0.616 ± 0.002 / 0.619 ± 0.002 | −0.600 ± 0.007 / −0.621 ± 0.007 |
| 1e-5 | unitary (CUE) | 0.616 ± 0.002 / 0.619 ± 0.002 | −0.600 ± 0.007 / −0.621 ± 0.007 |
| 1e-2 | Ginibre (GinUE) | 0.737 ± 0.002 / 0.739 ± 0.002 | −0.237 ± 0.007 / −0.246 ± 0.006 |

The first two rows are not independent: friction that weak changes almost nothing. `rmt-figures`
writes this table to `outputs/random_matrix_check.md`.

### Check on fresh data

The settings were chosen after trial runs, so they were frozen and tested once on 60 kick strengths
that had not been used, with the pass rule written first ([plan and result](docs/fresh_data_check.md)):

| friction α | ⟨r⟩ rotor / random | ⟨cos θ⟩ rotor / random | angle gap, standard errors |
|---|---|---|---|
| 1e-8 | 0.618 / 0.616 | −0.620 / −0.618 | 0.3 |
| 5e-3 | 0.739 / 0.735 | −0.238 / −0.245 | 1.1 |
| 1e-2 | 0.737 / 0.735 | −0.231 / −0.245 | 2.5 |
| 2e-2 | 0.739 / 0.735 | −0.184 / −0.245 | **10** |
| 3e-2 | 0.739 / 0.735 | −0.126 / −0.245 | **19** |

It passed (1e-8 and 1e-2 within 3 standard errors). From 2e-2 the angle clearly disagrees while ⟨r⟩
does not, so ⟨r⟩ alone would hide the failure. The cause has not been tested. In trial runs at
N = 201 the match needed stronger friction than at 501.

## What was wrong in the original, and the fix

| Original notebook | Problem | Now |
|---|---|---|
| Eigenvalues of the *eigenvector matrix* | Not a physical quantity; depends on the linear-algebra library | Eigenvalues of `U` itself |
| All 100 kicks pooled before finding neighbours | The nearest neighbour is often the same level in the next kick | Neighbours found within each kick |
| Kick strength changes by 0.001 | Levels move about 2% of a spacing, so the 100 samples are near copies | Steps of 1 |
| Offsets a = b = 0 | Parity and time-reversal symmetry survive, so unrelated level families overlap | a = 0.23, b = 0.31 |
| Momentum 0..N−1 | Friction damps only one end of the range | Centred on zero, odd N |
| Every level counted | Levels at the edge have neighbours on one side only | Smallest and largest 10% of \|λ\| dropped once friction opens a ring |

The operator and the symmetry offsets follow Jaiswal, Prakash and Pandey,
[arXiv:1904.12484](https://arxiv.org/abs/1904.12484), eq. (20), who also keep only a ring of the
spectrum. The friction values are the notebook's own and were not adjusted. The 10% trim, offsets,
step and N were set after trial runs on this system; the fresh-data check above is the unbiased test.

## Run it

```
uv sync && uv run rmt-figures
```

This writes `outputs/DQKR_output.csv`, 8 histograms (`outputs/hists/`), 6 polar scatters
(`outputs/scatters/`) and `outputs/random_matrix_check.md`. It takes about 50 s. Trimmed levels have an
empty ratio in the CSV. Options: `--n`, `--kicks`, `--out DIR`, `--no-compare`, and `--preset notebook` for the
original method. Tests: `uv run ruff check . && uv run pytest`.

Layout: `src/rmt_dqkr/` (`dqkr.py` operator, `ratios.py`, `pipeline.py`, `reference.py` random
matrices, `figures.py`, `compare.py`, `cli.py`), `tests/`, `archive/` (original notebooks and output).

## Test against a known random-matrix result

`tests/test_ratios.py` checks, with source Sá, Ribeiro & Prosen, *Phys. Rev. X* **10**, 021019
(2020), [arXiv:1910.12784](https://arxiv.org/abs/1910.12784):
uncorrelated points give `⟨r⟩ = 2/3`, `⟨cos θ⟩ = 0`; complex Ginibre matrices give
`⟨r⟩ = 0.7381`, `⟨−cos θ⟩ = 0.2405` (tolerances 0.01 / 0.02, finite size N=300). Both pass.

## Reproducing the original notebook (`--preset notebook`)

This section describes the **original, flawed method**, kept so the old output can be checked.
Do not read its numbers or the figures in `archive/` as random-matrix statistics.

N = 100, k = 1000 + i/k for i < 100, alpha = 1e-8, 1e-5, 1e-2. The computation is deterministic
(no random numbers).

| alpha | ⟨r⟩ new / saved | ⟨cos θ⟩ new / saved | ⟨\|K\|⟩ new / saved |
|---|---|---|---|
| 1e-8 | 0.5051 / 0.5007 | +0.022 / −0.009 | 1.000000 / 1.000000 |
| 1e-5 | 0.6786 / 0.6757 | +0.126 / +0.132 | 0.998461 / 0.998462 |
| 1e-2 | 0.6685 / 0.6688 | −0.003 / +0.013 | 0.558983 / 0.559061 |

**Matched**
* The Floquet matrix equals the notebook's formula to 1e-12 (tested against a verbatim copy, including a, b ≠ 0).
* Distributions agree statistically: two-sample KS tests on `R`, `θ` and `|K|` all give p > 0.4
  (threshold 0.01); means above agree to ≲ 0.005 in ⟨r⟩. (The KS tests treat points as independent and
  are uncorrected for multiple testing, so they are indicative only.)
* Plotting code: figures re-drawn from the *saved CSV* differ from the saved PNGs in ≈ 1.3 % of
  pixels for histograms and ≈ 6.6 % for the dense scatters (anti-aliasing / matplotlib version).

**Did not match**
1. **Row-by-row the CSV is not reproduced** (max |ΔK| ≈ 2 for every alpha, nearly every row differs).
   Cause: the notebook's `K` is the eigenvalues of the *eigenvector matrix* of `U`
   (`eig` applied to the output of `eig`), which depends on the arbitrary ordering and phases the
   linear-algebra library returns. The original run was on Windows (path in the notebook); this
   one on macOS/Accelerate. Only the statistics are portable.
2. **Consequently the regenerated PNGs are not pixel-identical.** Histograms drawn from new data
   differ from saved ones in 1–9 % of pixels (bar-height noise); scatter plots in 1–23 %
   (different point positions). Same look, same statistics, different realisation.
3. **The notebook's definition of the spectrum is probably not what was intended.** The physical
   spectrum is the eigenvalues of `U` itself, which is now the default.
4. **The notebook pools all 100 kicks before searching for neighbours** (found in review). Kick
   strengths differ by only 1/k = 0.001, so the same eigenvalue in the adjacent kick is often
   the nearest neighbour; this contaminates the ratios. The default now finds
   neighbours inside each kick. Effect on ⟨r⟩ / ⟨cos θ⟩:

   | spectrum, pooling | α=1e-8 | α=1e-5 | α=1e-2 |
   |---|---|---|---|
   | notebook (eigvec-matrix), pooled | 0.505 / +0.02 | 0.679 / +0.13 | 0.668 / −0.00 |
   | notebook (eigvec-matrix), per-kick | 0.619 / −0.62 | 0.615 / −0.59 | 0.738 / −0.11 |
   | physical (floquet), pooled | 0.509 / −0.20 | 0.539 / −0.16 | 0.941 / −0.93 |
   | physical (floquet), per-kick | 0.463 / −0.16 | 0.463 / −0.16 | 0.732 / −0.12 |

   So the pooled numbers (and the original figures) should not be read as random-matrix
   statistics. (Also inherited: momentum index m = 0..n−1 is not centred, so dissipation damps high m far more
   than low m.) Per-kick at α=1e-2 gives ⟨r⟩ ≈ 0.73–0.74, close to Ginibre's 0.738, but ⟨cos θ⟩ stays
   weaker than −0.24 until the other three problems in the table above are fixed too.
5. **Swapped file names in the original.** `scatters/Eig_Scatter_*.png` actually contain the
   ratio (CSR) plot and `CSR_Scatter_*.png` contain the eigenvalue plot. New outputs use
   correct names; `comparison.md` pairs them through the swap.
6. The notebook's per-point tie-breaking used a full 10⁴×10⁴ neighbour search; here a KD-tree
   (k = 3). Identical except for exactly tied distances.

Note: tiny floating-point differences (e.g. computing the operator as a matrix product instead
of the notebook's n³ tensor) already change the eigenvector-matrix numbers in the third decimal,
which again shows only statistics are portable.

Choices made without asking: moved the saved CSV/PNGs into `archive/reference/`; replaced
scikit-learn with SciPy's KD-tree; Python ≥ 3.11.
