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
