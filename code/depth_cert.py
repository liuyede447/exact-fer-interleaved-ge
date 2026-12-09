"""Certificate for the endpoint depth law: S(x) = sum A_m x^m has no interior local maximum on (0, lambda].
Equivalently FER(D) has no interior local minimum in the continuous wrap gap.  Exact via polynomial roots of S'."""
import sys
import numpy as np
from depth_poly import coeffs
def cert(A, lam):
    p = np.polynomial.Polynomial(A)
    dp, d2 = p.deriv(), p.deriv(2)
    roots = [r.real for r in dp.roots() if abs(r.imag) < 1e-9 and 0 < r.real < lam]
    maxima = [r for r in roots if d2(r) < 0]
    minima = [r for r in roots if d2(r) > 0]
    return maxima, minima
if __name__ == "__main__":
    import advanced_compute as ac
    rows = []
    for (name, n, t, F) in [("Hamming(7,4)", 7, 1, 32), ("BCH(15,11)", 15, 1, 12), ("BCH(15,7)", 15, 2, 18),
                            ("BCH(15,5)", 15, 3, 18), ("Golay(23,12)", 23, 3, 11), ("BCH(31,21)", 31, 2, 6), ("BCH(31,16)", 31, 3, 6)]:
        for L in (8, 16, 64, 256, 1024, 4096):
            for (pg, pb) in [(1e-3, 0.3), (1e-5, 0.5), (0.0, 1.0)]:
                A, lam = coeffs(n, t, [1] * (F - 1), L, p_g=pg, p_b=pb)
                mx, mn = cert(A, lam)
                ok = len(mx) == 0
                rows.append(ok)
                if not ok or L in (64, 1024):
                    D_of = lambda x: F - 1 + np.log(x) / np.log(lam)
                    print(f"{name} pG={pg} pB={pb} L_B={L}: interior S-max (FER-min) at D={[round(D_of(r),1) for r in mx]} "
                          f"| FER-peak at D={[round(D_of(r),1) for r in mn]} | endpoint law {'HOLDS' if ok else 'FAILS'}", flush=True)
    print(f"holds in {sum(rows)}/{len(rows)} cases")
