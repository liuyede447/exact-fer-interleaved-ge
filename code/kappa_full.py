"""Full magnitude certificate for the success-probability form S (FER = 1 - S).
kappa_S = A_S / S with A_S the same recursion on |alpha|,|beta|,|coef| (transfers are nonnegative).
Absolute error of S is O(nF u A_S); relative error of FER is O(nF u A_S / FER)."""
from __future__ import annotations
import sys
from math import comb
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from poly_exact import h_by_weight, type_transfer, apply_axis, binom_row, tail_bounds  # noqa: E402

def success_with_bound(n, t, gaps, g, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE, tol=1e-17):
    _, _, pi_b, lam, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    hk = h_by_weight(n, t, p_g, p_b)
    pi_v = np.array([1 - pi_b, pi_b]); one_v = np.ones(2)
    r_v = np.array([-pi_b, 1 - pi_b]); l_v = np.array([-1.0, 1.0])
    Qs = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps)}
    Tc = {}
    def T(N, d):
        if (N, d) not in Tc: Tc[(N, d)] = type_transfer(N, Qs[d])
        return Tc[(N, d)]
    def orbit(c, mid, end, free):
        Ns = [c, mid, end, free]
        types = [(pi_v, r_v), (l_v, r_v), (l_v, one_v), (pi_v, one_v)]
        grids = np.meshgrid(*[np.arange(N + 1) for N in Ns], indexing="ij")
        Hs = hk[sum(grids)]
        beta = np.ones_like(Hs); alpha = np.ones_like(Hs)
        for k, (N, (al, be)) in enumerate(zip(Ns, types)):
            a = grids[k]
            beta = beta * be[1] ** a * be[0] ** (N - a)
            alpha = alpha * binom_row(N)[a] * al[1] ** a * al[0] ** (N - a)
        f = Hs * beta; fa = Hs * np.abs(beta)
        for d in reversed(gaps):
            for k, N in enumerate(Ns):
                if N > 0:
                    f = apply_axis(T(N, d), f, k); fa = apply_axis(T(N, d), fa, k)
            f = Hs * f; fa = Hs * fa
        return float(np.sum(alpha * f)), float(np.sum(np.abs(alpha) * fa))
    S, A = orbit(0, 0, 0, n)
    lg = lam ** g
    R = tail_bounds(n, lg)
    for m in range(1, n):
        if R[m] <= tol * abs(S): break
        lm = lg ** m
        for c in range(1, min(m, n - m) + 1):
            o, oa = orbit(c, m - c, c, n - m - c)
            coef = comb(m - 1, c - 1) * comb(n - m, c) * lm
            S += coef * o; A += abs(coef) * oa
    return S, A

if __name__ == "__main__":
    import time
    from direct_fer import fer_poly_direct, fer_chrono_direct
    kw = dict(p_g=1e-4, p_b=0.5)
    print("case | FER | 1-S: rel_err, bound A_S/FER | direct: rel_err, bound kappa_D")
    for n, t, pbar, D, L, gaps in [(31,5,0.002,512,64,[1]),(31,3,0.015,16,256,[1]),(63,3,0.015,16,256,[1]),
                                   (63,5,0.002,512,64,[1]),(63,3,0.015,64,1024,[1]),(63,3,0.015,64,1024,[32]),(63,3,0.005,512,64,[1])]:
        g = D - sum(gaps)
        S, A = success_with_bound(n, t, gaps, g, L, p_bar=pbar, **kw)
        Fd, kd = fer_poly_direct(n, t, gaps, g, L, p_bar=pbar, return_kappa=True, **kw)
        ref = fer_chrono_direct(n, t, gaps, g, L, p_bar=pbar, **kw)
        Fs = 1 - S
        print(f"n={n} t={t} pbar={pbar} D={D} L={L} gaps={gaps} | {ref:.4e} | {abs(Fs-ref)/ref:.1e}, {A/ref:.2g} | {abs(Fd-ref)/ref:.1e}, {kd:.2g}")
