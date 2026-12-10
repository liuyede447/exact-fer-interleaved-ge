"""Exact-arithmetic version of the endpoint test (depth_cert.py).

The computed float coefficients A_m and lambda are converted to rationals without rounding, the real
roots of S'(x) in (0, lambda) are isolated exactly (sympy, Sturm-type root isolation on the
square-free part), and each root is classified by the sign of S' at the rational ends of its
isolating interval.  S has an interior local maximum iff S' changes sign from + to - at some root.
This removes the floating-point root finding of depth_cert.py; the test is exact for the computed
coefficients.  Runs on the 126 settings of depth_cert.py and the 76 polynomials of
../results/depth_coeffs.csv; writes ../results/depth_cert_exact.csv.
"""
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE))
from depth_poly import coeffs  # noqa: E402

x = sp.Symbol("x")


def exact_test(A, lam):
    S = sp.Poly([sp.Rational(Fraction(a)) for a in reversed(A)], x, domain=sp.QQ)
    dS = S.diff(x)
    if dS.is_zero:
        return 0, 0
    lamq = sp.Rational(Fraction(lam))
    sqf = sp.Poly(sp.quo(dS, sp.gcd(dS, dS.diff(x))), x, domain=sp.QQ)
    n_max = n_roots = 0
    for (a, b), _ in sqf.intervals(inf=0, sup=lamq):
        a, b = sp.Rational(a), sp.Rational(b)
        if a == b:  # exact rational root: step off it inside (0, lambda)
            if a <= 0 or a >= lamq:
                continue
            eps = min(a, lamq - a) / 10**6
            while True:
                lo, hi = a - eps, a + eps
                if not sqf.count_roots(lo, hi) > 1:
                    break
                eps /= 10
            a, b = lo, hi
        if b <= 0 or a >= lamq:
            continue
        while dS.eval(a) == 0 or dS.eval(b) == 0:
            a, b = (a + (b - a) / 3, b - (b - a) / 3)
        n_roots += 1
        if dS.eval(a) > 0 and dS.eval(b) < 0:
            n_max += 1
    return n_roots, n_max


def main():
    rows = []
    for (name, n, t, F) in [("Hamming(7,4)", 7, 1, 32), ("BCH(15,11)", 15, 1, 12), ("BCH(15,7)", 15, 2, 18),
                            ("BCH(15,5)", 15, 3, 18), ("Golay(23,12)", 23, 3, 11), ("BCH(31,21)", 31, 2, 6),
                            ("BCH(31,16)", 31, 3, 6)]:
        for L in (8, 16, 64, 256, 1024, 4096):
            for (pg, pb) in [(1e-3, 0.3), (1e-5, 0.5), (0.0, 1.0)]:
                A, lam = coeffs(n, t, [1] * (F - 1), L, p_g=pg, p_b=pb)
                nr, nm = exact_test(list(A), lam)
                rows.append(dict(grid="table", code=name, F=F, L_B=L, p_g=pg, p_b=pb, roots_in_interval=nr,
                                 interior_maxima=nm))
    with open(RESULTS / "depth_coeffs.csv") as fh:
        for r in csv.DictReader(fh):
            nr, nm = exact_test(json.loads(r["A"]), float(r["lam"]))
            rows.append(dict(grid="figure", code=r["code"], F=int(r["F"]), L_B=float(r["L_B"]), p_g=1e-3, p_b=0.3,
                             roots_in_interval=nr, interior_maxima=nm))
    with open(RESULTS / "depth_cert_exact.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for g in ("table", "figure"):
        sel = [r for r in rows if r["grid"] == g]
        ok = sum(r["interior_maxima"] == 0 for r in sel)
        print(f"{g}: endpoint test holds exactly in {ok}/{len(sel)}; "
              f"polynomials with a critical point inside: {sum(r['roots_in_interval'] > 0 for r in sel)}")


if __name__ == "__main__":
    main()
