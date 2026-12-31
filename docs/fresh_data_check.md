# Fresh-data check of the default method

**Written before the run.** The trim, offsets, kick step and N = 501 were set after trial runs on kick
strengths starting at 1000. This check freezes all of them and uses kick strengths and random matrices
that were never looked at.

- Main check: kick strengths 5000 to 5059 (60 systems), N = 501, friction 1e-8 and 1e-2, seed 1.
- Pass rule: for both friction values, the rotor and the random matrices differ by less than 3
  combined standard errors in both ⟨r⟩ and ⟨cos θ⟩.
- Also reported, with no pass rule: friction 5e-3, 2e-2 and 3e-2 at N = 501, and the correlation of
  ⟨r⟩ and ⟨cos θ⟩ between neighbouring kick strengths (the standard errors assume it is zero).
- The result is reported whatever it is. No setting is changed afterwards.

## Result (run once, 2026-12-30, after the plan above was committed in 3aac5ca)

**PASS.** Gaps between rotor and random matrices, in combined standard errors:

| friction | ensemble | ⟨r⟩ gap | ⟨cos θ⟩ gap | neighbouring-kick correlation, r / cos |
|---|---|---|---|---|
| 1e-8 (main) | CUE | 0.9 | −0.3 | +0.16 / −0.07 |
| 1e-2 (main) | GinUE | 0.7 | 2.5 | −0.06 / 0.00 |
| 5e-3 | GinUE | 1.7 | 1.1 | −0.01 / −0.12 |
| 2e-2 | GinUE | 2.0 | 10.1 | −0.02 / −0.01 |
| 3e-2 | GinUE | 1.6 | 19.5 | −0.06 / −0.23 |

- The 2-standard-error angle gap seen earlier at 1e-8 did not come back.
- The angle gap grows steadily with friction. The 2.5 at 1e-2 passes the rule but may be the start of it.
- With 60 kicks, a correlation needs to be about 0.25 in size to stand out from zero. None does, so the standard errors look fair.
- The four friction rows share one set of random GinUE matrices, so their gaps are not independent.

Rerun: `uv run python scripts/fresh_data_check.py` (about 2 minutes).
