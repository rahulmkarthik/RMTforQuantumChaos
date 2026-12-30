"""Dissipative quantum kicked rotor on an N-dimensional Hilbert space.

The Floquet operator is U = A * B (element-wise). Defaults follow Jaiswal, Prakash and Pandey,
"Universality classes of quantum chaotic dissipative systems", arXiv:1904.12484, eq. (20):
the spectrum is the eigenvalues of U and momentum runs symmetrically about zero.

    B[j, i] = sum_m exp( -i*pi/N * (m+b)^2 * (1 - i*alpha) + 2*pi*i/N * (i-j)*(m+b) )
    (j = row, i = column)
    A[j, i] = exp( -i * N*k/(2*pi) * cos(2*pi/N * (i+a)) ) / N

``alpha`` is the dissipation strength (alpha = 0 is the unitary kicked rotor),
``k`` is the kick strength, and ``a``, ``b`` are offsets in position and momentum. With
a = b = 0 the system keeps parity and time-reversal symmetry, so independent level families
overlap; generic a and b break both. The original notebook (``archive/``) used m = 0..N-1,
a = b = 0 and the eigenvalues of the eigenvector matrix; that is available on request only.
"""

from __future__ import annotations

import numpy as np

SPECTRA = ("floquet", "eigenvector-matrix")


def floquet_operator(
    n: int, k: float, a: float, b: float, alpha: float, centred: bool = True
) -> np.ndarray:
    """Return the n x n DQKR Floquet matrix.

    centred=True: momentum m = -(n-1)//2 .. n//2, so friction exp(-pi*alpha*m^2/n) damps motion
    in both directions equally. Use odd n: the range is then exactly symmetric.
    centred=False: the notebook's m = 0..n-1, which damps only one end of the range.
    """
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError("n must be an integer >= 1")
    for name, val in (("k", k), ("a", a), ("b", b), ("alpha", alpha)):
        if not (np.isreal(val) and np.isfinite(val)):
            raise ValueError(f"{name} must be a finite real number")
    if alpha < 0:
        raise ValueError("alpha (dissipation) must be >= 0")
    idx = np.arange(n)
    # As in the notebook, i is the column index and j the row index.
    j, i = np.meshgrid(idx, idx, indexing="ij")
    m = np.arange(n) - ((n - 1) // 2 if centred else 0) + b
    # sum_m exp(c_m + 2*pi*i/n*(i-j)*m) as a matrix product (O(n^2) memory, no n^3 tensor).
    c = np.exp(np.square(m) * (-1j * np.pi / n) * (1 - 1j * alpha))
    phase = np.exp(2j * np.pi / n * np.outer(idx, m))  # phase[x, m] = exp(2*pi*i*x*m/n)
    bmat = (phase.conj() * c) @ phase.T  # B[j, i] = sum_m conj(ph[j,m]) c[m] ph[i,m]
    amat = np.exp(-1j * n * k / (2 * np.pi) * np.cos((2 * np.pi / n) * (i + a))) / n
    return amat * bmat


def spectrum(
    n: int,
    k: float,
    a: float,
    b: float,
    alpha: float,
    kind: str = "floquet",
    centred: bool = True,
) -> np.ndarray:
    """Return n complex numbers characterising one DQKR realisation.

    kind="floquet": the eigenvalues of the Floquet matrix (the physical spectrum).
    kind="eigenvector-matrix": eigenvalues of the *matrix of eigenvectors* of the
        Floquet matrix. This is what the original notebook computed (it called
        ``eig`` on the output of ``eig``). It has no physical meaning and is kept only to
        reproduce the saved data.
    """
    if kind not in SPECTRA:
        raise ValueError(f"kind must be one of {SPECTRA}, got {kind!r}")
    u = floquet_operator(n, k, a, b, alpha, centred=centred)
    if kind == "floquet":
        return np.linalg.eigvals(u)
    _, vecs = np.linalg.eig(u)
    return np.linalg.eigvals(vecs)
