"""Independent exact reference: chronological forward DP over the nF frame
sampling times.  State = (channel state, per-codeword error count 0..t).
Exact for any n; cost O(nF * 2 * (t+1)^F), i.e. exponential in F only."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import advanced_compute as ac  # noqa: E402


def fer_chrono(n, t, gaps, g, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    F = len(gaps) + 1
    _, _, pi_b, _, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    pe = np.array([p_g, p_b])
    shape = (2,) + (t + 1,) * F
    alpha = np.zeros(shape)
    idx0 = (slice(None),) + (0,) * F
    alpha[idx0] = [1 - pi_b, pi_b]
    Pc = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps) | {g}}
    first = True
    for j in range(n):
        for i in range(F):
            if not first:
                d = g if i == 0 else gaps[i - 1]
                alpha = np.tensordot(Pc[d].T, alpha, axes=([1], [0]))
            first = False
            # emission on codeword i: count stays (no error) or +1 (error), drop > t
            ax = 1 + i
            no_err = alpha * (1 - pe).reshape((2,) + (1,) * F)
            err = alpha * pe.reshape((2,) + (1,) * F)
            shifted = np.zeros_like(err)
            src = [slice(None)] * (F + 1); dst = [slice(None)] * (F + 1)
            src[ax] = slice(0, t); dst[ax] = slice(1, t + 1)
            shifted[tuple(dst)] = err[tuple(src)]
            alpha = no_err + shifted
    return 1.0 - alpha.sum()
