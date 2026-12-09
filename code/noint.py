"""Exact FER without interleaving (D=1), bounded-distance decoder."""
import numpy as np
import advanced_compute as ac


def fer_no_interleave(n, t, F, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    _, _, pi_b, _, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    pe = np.array([p_g, p_b])
    # M_ok[s0, s_end]: codeword has <= t errors, start state s0 (incl. its emission)
    M = np.zeros((2, 2))
    for s0 in range(2):
        a = np.zeros((2, t + 1)); a[s0, 0] = 1.0
        for j in range(n):
            if j: a = P.T @ a
            new = a * (1 - pe)[:, None]
            new[:, 1:] += (a * pe[:, None])[:, :-1]
            a = new
        M[s0] = a.sum(axis=1)
    v = np.array([1 - pi_b, pi_b]) @ M
    for _ in range(F - 1):
        v = v @ P @ M
    return 1 - v.sum()
