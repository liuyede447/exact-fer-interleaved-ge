"""State-conditioned frame kernel with the polynomial (column-type lumped) algorithm.

K[s, s'] = P(all F rows decode, S_last = s' | S_first = s), where S_first / S_last are the channel states
at the first / last sampled time of the frame.  In the link expansion of poly_exact, column 0 starts from
pi and column n-1 ends in 1.  For the kernel they start from e_s and end in e_s'; with
    e_s  = pi + c_s l,      c_0 = -pi_B,   c_1 = 1 - pi_B,
    e_s' = a_s' 1 + b_s' r, a_0 = 1 - pi_B, a_1 = pi_B, b_0 = -1, b_1 = 1,
each boundary choice (pi or l at the start, 1 or r at the end) acts like a virtual link into column 0
(x_0 = 1) or out of column n-1 (x_n = 1), without a lambda^g factor.  A column's type is fixed by its
(incoming, outgoing) link pair: (0,1) start, (1,1) mid, (1,0) end, (0,0) free, and H depends only on the
total bad-state count, so the orbit value depends only on the four type counts.  The number of link
strings x_0..x_n with fixed (x_0, x_n), m real links and u rising edges is counted by a small DP.
Cost: four boundary choices times the orbit sum of fer_poly, i.e. the same order O(F n^7).
"""
from __future__ import annotations

import sys
import time
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from poly_exact import apply_axis, binom_row, h_by_weight, type_transfer  # noqa: E402


def link_counts(n):
    """cnt[x0][xn][m][u]: number of strings x_0..x_n with given ends, m = sum(x_1..x_{n-1}) and u
    rising edges (pairs (x_j, x_{j+1}) = (0, 1), j = 0..n-1)."""
    cnt = np.zeros((2, 2, n + 1, n + 2), dtype=object)
    for x0 in (0, 1):
        # state after position j: dict (last bit, m, u) -> count
        st = {(x0, 0, 0): 1}
        for j in range(1, n + 1):
            new = {}
            for (b, m, u), c in st.items():
                for nb in (0, 1):
                    m2 = m + (nb if j < n else 0)
                    u2 = u + (1 if (b == 0 and nb == 1) else 0)
                    key = (nb, m2, u2)
                    new[key] = new.get(key, 0) + c
            st = new
        for (b, m, u), c in st.items():
            cnt[x0, b, m, u] += c
    return cnt


def tail_bounds_kernel(n, lg):
    """Bound on |any kernel entry contribution| of all orbit terms with m' >= m: the C(n-1, m') link
    subsets per level, |orbit| <= 2^(m'+2) (at most two extra virtual links), boundary coefficients <= 1,
    four boundary choices -> 16 C(n-1, m') (2|lambda^g|)^m'."""
    x = 2.0 * abs(lg)
    R = np.zeros(n + 2)
    for m in range(n - 1, -1, -1):
        R[m] = R[m + 1] + 16.0 * comb(n - 1, m) * x ** m
    return R


def kernel_poly(n, t, gaps, g, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE, tol=1e-17):
    """2x2 success kernel for within-column gaps `gaps` (F-1 of them) and wrap gap g.
    The m-sum stops when the rigorous tail bound is <= tol * min |K entry so far|."""
    _, _, pi_b, lam, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    hk = h_by_weight(n, t, p_g, p_b)
    pi_v = np.array([1 - pi_b, pi_b]); one_v = np.ones(2)
    r_v = np.array([-pi_b, 1 - pi_b]); l_v = np.array([-1.0, 1.0])
    Qs = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps)}
    Tcache, Ocache = {}, {}

    def T(N, d):
        if (N, d) not in Tcache:
            Tcache[(N, d)] = type_transfer(N, Qs[d])
        return Tcache[(N, d)]

    def orbit(n01, n11, n10, n00):
        key = (n01, n11, n10, n00)
        if key in Ocache:
            return Ocache[key]
        Ns = [n01, n11, n10, n00]
        types = [(pi_v, r_v), (l_v, r_v), (l_v, one_v), (pi_v, one_v)]
        grids = np.meshgrid(*[np.arange(N + 1) for N in Ns], indexing="ij")
        Hs = hk[sum(grids)]
        beta = np.ones_like(Hs); alpha = np.ones_like(Hs)
        for k, (N, (al, be)) in enumerate(zip(Ns, types)):
            a = grids[k]
            beta = beta * be[1] ** a * be[0] ** (N - a)
            alpha = alpha * binom_row(N)[a] * al[1] ** a * al[0] ** (N - a)
        f = Hs * beta
        for d in reversed(gaps):
            for k, N in enumerate(Ns):
                if N > 0:
                    f = apply_axis(T(N, d), f, k)
            f = Hs * f
        Ocache[key] = float(np.sum(alpha * f))
        return Ocache[key]

    cnt = link_counts(n)
    c0 = {0: 1.0, 1: None}
    start_coef = {(s, 0): 1.0 for s in (0, 1)}
    start_coef[(0, 1)] = -pi_b; start_coef[(1, 1)] = 1 - pi_b
    end_coef = {(0, 0): 1 - pi_b, (1, 0): pi_b, (0, 1): -1.0, (1, 1): 1.0}
    lg = lam ** g
    R = tail_bounds_kernel(n, lg)
    K = np.zeros((2, 2))
    for m in range(0, n):
        if m > 0 and R[m] <= tol * np.abs(K).min():
            break
        lm = lg ** m
        for x0 in (0, 1):
            for xn in (0, 1):
                val = 0.0
                for u in range(n + 2):
                    c = cnt[x0, xn, m, u]
                    if c == 0:
                        continue
                    n10 = u - (xn - x0)
                    n11 = m + xn - u
                    n00 = n - u - n10 - n11
                    val += float(c) * orbit(u, n11, n10, n00)
                if val == 0.0:
                    continue
                for s in (0, 1):
                    for s2 in (0, 1):
                        K[s, s2] += start_coef[(s, x0)] * end_coef[(s2, xn)] * lm * val
    return K


def kernel_contig(n, t, F, D, L_B, **kw):
    """Contiguous rows (stride 1): within-column gaps 1, wrap gap D - F + 1."""
    return kernel_poly(n, t, [1] * (F - 1), D - F + 1, L_B, **kw)


def kernels_contig(n, t, F, D, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    """Success kernel K, failure kernel L = P^span - K, pi and P; span = (n-1) D + F - 1."""
    _, _, pi_b, _, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    K = kernel_contig(n, t, F, D, L_B, p_g=p_g, p_b=p_b, p_bar=p_bar)
    J = np.linalg.matrix_power(P, (n - 1) * D + F - 1)
    return K, J - K, np.array([1 - pi_b, pi_b]), P


if __name__ == "__main__":
    from poly_exact import fer_poly_stride
    from kernel_checks import kernel as kernel_links, kernel_chrono
    worst = 0.0
    print("1) n = 7 against the 2^n link expansion and the chronological recursion")
    for (n, t, F, D, L) in [(7, 1, 4, 4, 64), (7, 1, 6, 24, 256), (7, 1, 8, 8, 1024), (7, 1, 8, 64, 16),
                            (7, 1, 12, 12, 64), (7, 1, 32, 32, 1024), (7, 1, 32, 2048, 4096)]:
        a = kernel_contig(n, t, F, D, L)
        b = kernel_links(n, t, F, D, L)
        err = np.abs(a - b).max()
        if F <= 12:
            err = max(err, np.abs(a - kernel_chrono(n, t, F, D, L)).max())
        worst = max(worst, err)
        print(f"  n={n} F={F} D={D} L_B={L}: max diff {err:.1e}")
    print("2) n = 15, 23, 31 against the chronological recursion (small F)")
    for (n, t, F, D, L) in [(15, 2, 4, 4, 64), (15, 2, 6, 48, 256), (15, 1, 8, 8, 1024), (23, 3, 4, 16, 128),
                            (31, 2, 4, 4, 256), (31, 2, 5, 40, 64)]:
        t0 = time.time(); a = kernel_contig(n, t, F, D, L); t1 = time.time()
        b = kernel_chrono(n, t, F, D, L)
        err = np.abs(a - b).max(); worst = max(worst, err)
        print(f"  n={n} t={t} F={F} D={D} L_B={L}: max diff {err:.1e} ({t1 - t0:.2f}s)")
    print("3) pi K 1 against fer_poly (BCH(31,21) F=6, BCH(63,45) F=6)")
    for (n, t, F, D, L) in [(31, 2, 6, 6, 64), (31, 2, 6, 384, 16), (63, 3, 6, 6, 256), (63, 3, 6, 768, 16)]:
        _, _, pi_b, _, _, _ = ac.ge_params(L)
        t0 = time.time(); K = kernel_contig(n, t, F, D, L); t1 = time.time()
        fer_K = 1 - np.array([1 - pi_b, pi_b]) @ K @ np.ones(2)
        fer = fer_poly_stride(n, t, D, F, 1, L)
        worst = max(worst, abs(fer_K - fer))
        print(f"  n={n} F={F} D={D} L_B={L}: FER from K {fer_K:.13f} vs fer_poly {fer:.13f} diff {abs(fer_K - fer):.1e} ({t1 - t0:.1f}s)")
    print(f"worst difference {worst:.1e}")
