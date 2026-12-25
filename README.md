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

## Run it

```
uv sync && uv run rmt-figures
```

This writes `outputs/DQKR_output.csv`, 6 histograms + 2 overlays (`outputs/hists/`), 6 polar
scatters (`outputs/scatters/`), and `outputs/comparison.md`, the full comparison with the saved
notebook results (`archive/reference/`). It takes about 25 s. Options: `--spectrum floquet`,
`--out DIR`, `--no-compare`. Tests: `uv run ruff check . && uv run pytest`.

Layout: `src/rmt_dqkr/` (`dqkr.py` operator, `ratios.py`, `pipeline.py`, `figures.py`,
`compare.py`, `cli.py`), `tests/`, `archive/` (original notebooks and their saved CSV/PNGs).

## Test against a known random-matrix result

`tests/test_ratios.py` checks, with source Sá, Ribeiro & Prosen, *Phys. Rev. X* **10**, 021019
(2020), [arXiv:1910.12784](https://arxiv.org/abs/1910.12784):
uncorrelated points give `⟨r⟩ = 2/3`, `⟨cos θ⟩ = 0`; complex Ginibre matrices give
`⟨r⟩ = 0.7381`, `⟨−cos θ⟩ = 0.2405` (tolerances 0.01 / 0.02, finite size N=300). Both pass.

## What matched and what did not (new run vs. saved notebook output)

N = 100, k = 1000 + i/k for i < 100, alpha = 1e-8, 1e-5, 1e-2. The computation is deterministic
(no random numbers).

| alpha | ⟨r⟩ new / saved | ⟨cos θ⟩ new / saved | ⟨\|K\|⟩ new / saved |
|---|---|---|---|
| 1e-8 | 0.5060 / 0.5007 | +0.009 / −0.009 | 1.000000 / 1.000000 |
| 1e-5 | 0.6749 / 0.6757 | +0.119 / +0.132 | 0.998462 / 0.998462 |
| 1e-2 | 0.6721 / 0.6688 | +0.008 / +0.013 | 0.558888 / 0.559061 |

**Matched**
* The Floquet matrix is bit-identical to the notebook's formula (checked against a verbatim copy).
* Distributions agree statistically: two-sample KS tests on `R`, `θ` and `|K|` all give p > 0.2
  (threshold 0.01); means above agree to ≲ 0.005 in ⟨r⟩.
* Plotting code: figures re-drawn from the *saved CSV* differ from the saved PNGs in ≤ 1.3 % of
  pixels for histograms and ≤ 6.6 % for the dense scatters (anti-aliasing / matplotlib version).

**Did not match**
1. **Row-by-row the CSV is not reproduced** (max |ΔK| ≈ 2 for every alpha, nearly every row differs).
   Cause: the notebook's `K` is the eigenvalues of the *eigenvector matrix* of `U`
   (`eig` applied to the output of `eig`), which depends on the arbitrary ordering and phases the
   linear-algebra library returns. The original run was on Windows (path in the notebook); this
   one on macOS/Accelerate. Only the statistics are portable.
2. **Consequently the regenerated PNGs are not pixel-identical.** Histograms drawn from new data
   differ from saved ones in 1–9 % of pixels (bar-height noise); scatter plots in 1–23 %
   (different point positions). Same look, same statistics, different realisation.
3. **That quantity is probably not what was intended.** The physical spectrum is the eigenvalues
   of `U` itself (`--spectrum floquet`). It gives clearly different statistics, e.g. at
   alpha = 1e-2: ⟨r⟩ = 0.94, ⟨cos θ⟩ = −0.93 (vs. 0.67 / +0.01 above). The default stays on the
   notebook's definition so the original figures can be reproduced; whether to switch is a
   physics decision for the author.
4. **Swapped file names in the original.** `scatters/Eig_Scatter_*.png` actually contain the
   ratio (CSR) plot and `CSR_Scatter_*.png` contain the eigenvalue plot. New outputs use
   correct names; `comparison.md` pairs them through the swap.
5. The notebook's per-point tie-breaking used a full 10⁴×10⁴ neighbour search; here a KD-tree
   (k = 3). Identical except for exactly tied distances.

Choices made without asking: moved the saved CSV/PNGs into `archive/reference/`; replaced
scikit-learn with SciPy's KD-tree; Python ≥ 3.11.
