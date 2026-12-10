"""Polynomial-complexity exact FER via spectral orbits + column-type lumping.

Each orbit (m,c) splits the n columns into four types with boundary pairs
  start (pi, r) x c,  mid (l, r) x (m-c),  end (l, 1) x c,  free (pi, 1) x (n-m-c).
H depends only on the total bad-state count and K(d)=(P^d)^{(x)n} acts column-wise,
so every intermediate vector is symmetric inside each type.  It is therefore a
function of the four counts (a1..a4): dimension prod(n_k+1) = O(n^4) instead of 2^n.
Per-type transfer: T[a,b] = sum_x C(a,x) C(N-a,b-x) Q11^x Q10^(a-x) Q01^(b-x) Q00^(N-a-b+x).
"""
from __future__ import annotations

import sys
import time
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import advanced_compute as ac  # noqa: E402


def h_by_weight(n, t, p_g, p_b):
    hk = np.zeros(n + 1)
    for k in range(n + 1):
        dist = np.array([1.0])
        for _ in range(k):
            dist = np.convolve(dist, [1 - p_b, p_b])[: t + 1]
        for _ in range(n - k):
            dist = np.convolve(dist, [1 - p_g, p_g])[: t + 1]
        hk[k] = dist.sum()
    return hk


def type_transfer(N, Q):
    T = np.zeros((N + 1, N + 1))
    for a in range(N + 1):
        for b in range(N + 1):
            s = 0.0
            for x in range(max(0, b - (N - a)), min(a, b) + 1):
                s += (comb(a, x) * comb(N - a, b - x) * Q[1, 1] ** x * Q[1, 0] ** (a - x)
                      * Q[0, 1] ** (b - x) * Q[0, 0] ** (N - a - b + x))
            T[a, b] = s
    return T


@lru_cache(maxsize=None)
def binom_row(N):
    return np.array([float(comb(N, x)) for x in range(N + 1)])


def apply_axis(T, f, axis):
    return np.moveaxis(np.tensordot(T, f, axes=([1], [axis])), 0, axis)


def tail_bounds(n, lg):
    """R[m] = sum_{m' >= m} C(n-1, m') (2|lambda^g|)^m'  bounds the magnitude of all orbit terms with
    m' >= m: the orbits of level m' contribute sum_c C(m'-1,c-1)C(n-m',c) = C(n-1,m') terms, each a
    sum over column state paths of products with |alpha|_1 |beta|_inf <= 2 per linked column and <= 1
    otherwise, stochastic transfers and factors h, 1-h in [0,1]."""
    x = 2.0 * abs(lg)
    R = np.zeros(n + 1)
    for m in range(n - 1, 0, -1):
        R[m] = R[m + 1] + comb(n - 1, m) * x ** m
    return R


def fer_poly(n, t, gaps, g, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE, tol=1e-17, return_kappa=False):
    """Exact FER for arbitrary within-column gaps and wrap gap g, O(poly(n)).
    The outer sum over m stops only when the bound tail_bounds()[m] on everything not yet added is
    at most tol times the partial sum (relative truncation error <= tol, rigorous)."""
    _, _, pi_b, lam, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    hk = h_by_weight(n, t, p_g, p_b)
    pi_v = np.array([1 - pi_b, pi_b]); one_v = np.ones(2)
    r_v = np.array([-pi_b, 1 - pi_b]); l_v = np.array([-1.0, 1.0])
    Qs = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps)}
    Tcache = {}

    def T(N, d):
        key = (N, d)
        if key not in Tcache:
            Tcache[key] = type_transfer(N, Qs[d])
        return Tcache[key]

    def orbit(c, mid, end, free):
        Ns = [c, mid, end, free]
        types = [(pi_v, r_v), (l_v, r_v), (l_v, one_v), (pi_v, one_v)]
        grids = np.meshgrid(*[np.arange(N + 1) for N in Ns], indexing="ij")
        total_w = sum(grids)
        Hs = hk[total_w]
        beta = np.ones_like(Hs)
        alpha = np.ones_like(Hs)
        for k, (N, (al, be)) in enumerate(zip(Ns, types)):
            a = grids[k]
            beta = beta * be[1] ** a * be[0] ** (N - a)
            mult = binom_row(N)[a]
            alpha = alpha * mult * al[1] ** a * al[0] ** (N - a)
        f = Hs * beta
        for d in reversed(gaps):
            for k, N in enumerate(Ns):
                if N > 0:
                    f = apply_axis(T(N, d), f, k)
            f = Hs * f
        return float(np.sum(alpha * f))

    total = orbit(0, 0, 0, n)
    abs_sum = abs(total)
    lg = lam ** g
    R = tail_bounds(n, lg)
    for m in range(1, n):
        if R[m] <= tol * abs(total):
            break
        lm = lg ** m
        for c in range(1, min(m, n - m) + 1):
            term = comb(m - 1, c - 1) * comb(n - m, c) * lm * orbit(c, m - c, c, n - m - c)
            total += term
            abs_sum += abs(term)
    if return_kappa:
        # a-posteriori condition number of the orbit sum (relative to the success probability)
        return 1.0 - total, abs_sum / abs(total)
    return 1.0 - total


def fer_poly_stride(n, t, D, F, s, L_B, **kw):
    return fer_poly(n, t, [s] * (F - 1), D - (F - 1) * s, L_B, **kw)


if __name__ == "__main__":
    # 1) agreement with the published 2^n orbit solver
    for (n, t, D, F, s, L) in [(7, 1, 32, 32, 1, 256), (7, 1, 128, 32, 4, 64), (7, 1, 1024, 32, 1, 256),
                               (15, 1, 64, 12, 1, 256), (15, 1, 256, 12, 21, 256), (15, 2, 64, 18, 1, 256)]:
        t0 = time.time(); a = fer_poly_stride(n, t, D, F, s, L); t1 = time.time()
        b = ac.exact_fer_spectral_orbits(n, t, D, F, s, L_B=L); t2 = time.time()
        print(f"n={n:3d} t={t} D={D:5d} F={F} s={s:3d} L={L}: poly={a:.13f} ({t1-t0:.2f}s)  2^n={b:.13f} ({t2-t1:.2f}s)  diff={abs(a-b):.1e}")
    # 2) beyond the 2^n wall: Golay(23,12), F=11, L_B=256 (paper only had DS/ind bounds)
    for D in [32, 64, 128, 256, 512, 1024]:
        t0 = time.time()
        adj = fer_poly_stride(23, 3, D, 11, 1, 256)
        st = fer_poly_stride(23, 3, D, 11, D // 11, 256)
        print(f"Golay(23,12) F=11 D={D:5d}: exact contiguous={100*adj:.4f}%  strided={100*st:.4f}%  ({time.time()-t0:.2f}s)")
