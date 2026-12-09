"""Depth law as a polynomial in x = lambda^g.
For fixed within-column gaps, S(g) = sum_{m=0}^{n-1} A_m x^m with x = lambda^g and
A_m = sum_c C(m-1,c-1) C(n-m,c) Phi(c, m-c, c, n-m-c)  (A_0 = Phi(0,0,0,n)).
Contiguous rows: g = D-F+1, so FER(D) = 1 - S(lambda^(D-F+1)).
Check: signs of A_m (m>=2) and convexity of S on [0, lambda]  ->  FER concave in x  ->  no interior minimum in D."""
import sys
from math import comb
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac
from poly_exact import h_by_weight, type_transfer, apply_axis, binom_row, fer_poly_stride

def coeffs(n, t, gaps, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    _, _, pi_b, lam, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    hk = h_by_weight(n, t, p_g, p_b)
    pi_v = np.array([1 - pi_b, pi_b]); one_v = np.ones(2)
    r_v = np.array([-pi_b, 1 - pi_b]); l_v = np.array([-1.0, 1.0])
    Qs = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps)}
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
        f = Hs * beta
        for d in reversed(gaps):
            for k, N in enumerate(Ns):
                if N > 0: f = apply_axis(type_transfer(N, Qs[d]), f, k)
            f = Hs * f
        return float(np.sum(alpha * f))
    A = np.zeros(n)
    A[0] = orbit(0, 0, 0, n)
    for m in range(1, n):
        A[m] = sum(comb(m - 1, c - 1) * comb(n - m, c) * orbit(c, m - c, c, n - m - c) for c in range(1, min(m, n - m) + 1))
    return A, lam

if __name__ == "__main__":
    for (name, n, t, F) in [("Hamming(7,4)", 7, 1, 32), ("BCH(15,11)", 15, 1, 12), ("BCH(15,7)", 15, 2, 18), ("Golay(23,12)", 23, 3, 11)]:
        for L in (16, 64, 256, 1024):
            A, lam = coeffs(n, t, [1] * (F - 1), L)
            x = np.linspace(0, lam, 4001)
            S = np.polyval(A[::-1], x)
            d2 = np.polyval(np.polyder(A[::-1], 2), x)
            # check against direct solver at D = F (g=1) and D = 4F
            chk = max(abs((1 - np.polyval(A[::-1], lam ** (D - F + 1))) - fer_poly_stride(n, t, D, F, 1, L)) for D in (F, 4 * F))
            neg = [m for m in range(2, n) if A[m] < -1e-15 * abs(A[0])]
            print(f"{name} L_B={L}: lam={lam:.5f} min S''={d2.min():.3e} convex={d2.min() >= -1e-12} "
                  f"neg A_m (m>=2) at {neg[:6]}{'...' if len(neg) > 6 else ''} | A1={A[1]:.3e} | check={chk:.1e}", flush=True)
