"""Subtraction-free FER for the low-FER regime.
Telescoping: FER = sum_i E[h_0 ... h_{i-1} (1 - h_i)]  (rows after i marginalised).
poly version: same lumped orbit machinery, row i gets (1-H), rows > i get no H.
DP version: accumulate the probability mass that leaves the 'all counts <= t' set."""
from __future__ import annotations
import sys
from math import comb
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from poly_exact import h_by_weight, type_transfer, apply_axis, binom_row, tail_bounds  # noqa: E402


def fer_poly_direct(n, t, gaps, g, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE, tol=1e-17, return_kappa=False):
    """return_kappa: also return kappa = A/FER, where A is the same recursion run on |alpha|,|beta|,|orbit
    coefficients| (all transfers are nonnegative), i.e. a bound on the sum of magnitudes of every product
    that enters the result.  Floating-point relative error is O(n F u kappa)."""
    F = len(gaps) + 1
    _, _, pi_b, lam, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    hk = h_by_weight(n, t, p_g, p_b)
    fk = np.zeros(n + 1)  # 1 - h computed without subtraction: P(more than t errors | k bad)
    for k in range(n + 1):
        dist = np.array([1.0])
        for _ in range(k):
            dist = np.convolve(dist, [1 - p_b, p_b])
        for _ in range(n - k):
            dist = np.convolve(dist, [1 - p_g, p_g])
        fk[k] = dist[t + 1:].sum()
    pi_v = np.array([1 - pi_b, pi_b]); one_v = np.ones(2)
    r_v = np.array([-pi_b, 1 - pi_b]); l_v = np.array([-1.0, 1.0])
    Qs = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps)}
    Tc = {}

    def T(N, d):
        if (N, d) not in Tc:
            Tc[(N, d)] = type_transfer(N, Qs[d])
        return Tc[(N, d)]

    def orbit_terms(c, mid, end, free):
        Ns = [c, mid, end, free]
        types = [(pi_v, r_v), (l_v, r_v), (l_v, one_v), (pi_v, one_v)]
        grids = np.meshgrid(*[np.arange(N + 1) for N in Ns], indexing="ij")
        tot = sum(grids)
        Hs, Fs = hk[tot], fk[tot]
        beta = np.ones_like(Hs); alpha = np.ones_like(Hs)
        for k, (N, (al, be)) in enumerate(zip(Ns, types)):
            a = grids[k]
            beta = beta * be[1] ** a * be[0] ** (N - a)
            alpha = alpha * binom_row(N)[a] * al[1] ** a * al[0] ** (N - a)
        out = 0.0; outa = 0.0
        absb, absa = np.abs(beta), np.abs(alpha)
        for i in range(F):
            f = beta.copy(); fa = absb.copy()
            for row in range(F - 1, -1, -1):  # rows F-1 .. 0, applying factor of row then K(gap to previous row)
                if row > i:
                    pass
                elif row == i:
                    f = Fs * f; fa = Fs * fa
                else:
                    f = Hs * f; fa = Hs * fa
                if row > 0:
                    d = gaps[row - 1]
                    for k, N in enumerate(Ns):
                        if N > 0:
                            f = apply_axis(T(N, d), f, k); fa = apply_axis(T(N, d), fa, k)
            out += float(np.sum(alpha * f)); outa += float(np.sum(absa * fa))
        return out, outa

    total, abs_tot = orbit_terms(0, 0, 0, n)
    lg = lam ** g
    R = tail_bounds(n, lg)  # same bound: per path, sum_i h_0..h_{i-1}(1-h_i) = 1 - prod h lies in [0, 1]
    for m in range(1, n):
        if R[m] <= tol * abs(total):
            break
        lm = lg ** m
        for c in range(1, min(m, n - m) + 1):
            o, oa = orbit_terms(c, m - c, c, n - m - c)
            coef = comb(m - 1, c - 1) * comb(n - m, c) * lm
            total += coef * o; abs_tot += abs(coef) * oa
    if return_kappa:
        return total, abs_tot / abs(total)
    return total


def fer_chrono_direct(n, t, gaps, g, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    F = len(gaps) + 1
    _, _, pi_b, _, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    pe = np.array([p_g, p_b])
    alpha = np.zeros((2,) + (t + 1,) * F)
    alpha[(slice(None),) + (0,) * F] = [1 - pi_b, pi_b]
    Pc = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps) | {g}}
    fail = 0.0
    first = True
    for j in range(n):
        for i in range(F):
            if not first:
                d = g if i == 0 else gaps[i - 1]
                alpha = np.tensordot(Pc[d].T, alpha, axes=([1], [0]))
            first = False
            ax = 1 + i
            err = alpha * pe.reshape((2,) + (1,) * F)
            idx_top = [slice(None)] * (F + 1); idx_top[ax] = t
            fail += err[tuple(idx_top)].sum()          # count would exceed t -> frame fails
            shifted = np.zeros_like(err)
            src = [slice(None)] * (F + 1); dst = [slice(None)] * (F + 1)
            src[ax] = slice(0, t); dst[ax] = slice(1, t + 1)
            shifted[tuple(dst)] = err[tuple(src)]
            alpha = alpha * (1 - pe).reshape((2,) + (1,) * F) + shifted
    return fail


if __name__ == "__main__":
    from poly_exact import fer_poly
    kw = dict(p_g=1e-4, p_b=0.5)
    for n, t, pbar, D, L, gaps in [(31, 3, 0.002, 512, 64, [1]), (31, 5, 0.005, 512, 64, [1]), (31, 5, 0.002, 512, 64, [1]),
                                   (31, 5, 0.002, 512, 64, [256]), (31, 3, 0.015, 16, 256, [1]), (23, 3, 0.002, 1024, 256, [1, 1])]:
        g = D - sum(gaps)
        a = fer_poly_direct(n, t, gaps, g, L, p_bar=pbar, **kw)
        b = fer_chrono_direct(n, t, gaps, g, L, p_bar=pbar, **kw)
        c = fer_poly(n, t, gaps, g, L, p_bar=pbar, **kw)
        print(f"n={n} t={t} pbar={pbar} D={D} gaps={gaps}: direct-poly={a:.10e} direct-DP={b:.10e} rel={abs(a-b)/b:.1e} | old 1-x poly={c:.6e}")
