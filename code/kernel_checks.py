"""Two independent evaluations of the state-conditioned kernel, used to check state_kernel.py.

K[s, s'] = P(frame decodes, S_last = s' | S_first = s), L = P^span - K the failure kernel, where
S_first / S_last are the channel states at the first / last sampled time of the frame and
span = (n-1) D + F - 1 (contiguous rows).  K is computed with the link expansion of the paper
(2^(n-1) link subsets, 2^n-dimensional column vectors, so only for short codes here), with the first
column started from e_s and the last column ended in e_s'.  Checked against the chronological
recursion started in s and split by final state.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402


def kernel(n, t, F, D, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    """2x2 success kernel K by the link expansion (contiguous rows)."""
    _, _, pi_b, lam, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    h = ac.row_success_vec(n, t, p_g, p_b)
    pi_v = np.array([1 - pi_b, pi_b]); one = np.ones(2)
    r_v = np.array([-pi_b, 1 - pi_b]); l_v = np.array([-1.0, 1.0])
    e = np.eye(2)
    g = D - F + 1
    lg = lam ** g
    K = np.zeros((2, 2))
    cache = {}
    for M in product((0, 1), repeat=n - 1):  # M[j] = 1: link between column j and j+1 kept
        w_M = lg ** sum(M)
        if w_M == 0.0:
            continue
        for s in (0, 1):
            for s2 in (0, 1):
                starts = [e[s]] + [l_v if M[j - 1] else pi_v for j in range(1, n)]
                ends = [r_v if M[j] else one for j in range(n - 1)] + [e[s2]]
                key = (tuple(map(tuple, starts)), tuple(map(tuple, ends)))
                if key not in cache:
                    alpha = ac.outer_prod_vec(starts)
                    w = h * ac.outer_prod_vec(ends)
                    for _ in range(F - 1):
                        w = h * ac.kron_matvec(P, w, n)
                    cache[key] = float(alpha @ w)
                K[s, s2] += w_M * cache[key]
    return K


def kernel_chrono(n, t, F, D, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    """Same kernel by the chronological recursion (exponential in F)."""
    _, _, pi_b, _, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    pe = np.array([p_g, p_b])
    gaps = [1] * (F - 1); g = D - F + 1
    Pc = {d: np.linalg.matrix_power(P, d) for d in set(gaps) | {g}}
    K = np.zeros((2, 2))
    for s in (0, 1):
        alpha = np.zeros((2,) + (t + 1,) * F)
        alpha[(s,) + (0,) * F] = 1.0
        first = True
        for j in range(n):
            for i in range(F):
                if not first:
                    d = g if i == 0 else gaps[i - 1]
                    alpha = np.tensordot(Pc[d].T, alpha, axes=([1], [0]))
                first = False
                no = alpha * (1 - pe).reshape((2,) + (1,) * F)
                er = alpha * pe.reshape((2,) + (1,) * F)
                sh = np.zeros_like(er)
                src = [slice(None)] * (F + 1); dst = [slice(None)] * (F + 1)
                src[1 + i] = slice(0, t); dst[1 + i] = slice(1, t + 1)
                sh[tuple(dst)] = er[tuple(src)]
                alpha = no + sh
        K[s] = alpha.reshape(2, -1).sum(axis=1)
    return K


def kernels(n, t, F, D, L_B, **kw):
    _, _, pi_b, _, _, P = ac.ge_params(L_B, **{k: kw[k] for k in ("p_g", "p_b", "p_bar") if k in kw})
    K = kernel(n, t, F, D, L_B, **kw)
    span = (n - 1) * D + F - 1
    J = np.linalg.matrix_power(P, span)
    return K, J - K, np.array([1 - pi_b, pi_b]), P


if __name__ == "__main__":
    worst = 0.0
    for (n, t, F, D, L) in [(7, 1, 4, 4, 64), (7, 1, 6, 24, 256), (7, 1, 8, 8, 1024), (7, 1, 8, 64, 16),
                            (7, 1, 10, 40, 1024), (7, 1, 12, 12, 64)]:
        a = kernel(n, t, F, D, L); b = kernel_chrono(n, t, F, D, L)
        err = np.abs(a - b).max(); worst = max(worst, err)
        _, _, pi_b, _, _, _ = ac.ge_params(L)
        fer_from_K = 1 - np.array([1 - pi_b, pi_b]) @ a @ np.ones(2)
        from_paper = ac.exact_fer_spectral_orbits(n, t, D, F, 1, L_B=L)
        print(f"n={n} F={F} D={D} L_B={L}: max|K - K_chrono| = {err:.1e}; FER from K {fer_from_K:.10f} vs paper {from_paper:.10f}")
    print(f"worst kernel difference {worst:.1e}")
