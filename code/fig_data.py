"""Data for the redesigned figures (written to ../results).

indep_grid.csv   exact FER versus the independence estimate 1-(1-CWER)^F on a grid of
                 burst lengths and depths D = mF (contiguous rows, base channel).
depth_coeffs.csv coefficients A_m of the depth polynomial S(x) = sum A_m x^m, x = lambda^g,
                 for contiguous rows, with the endpoint certificate of Corollary 1 on (0, lambda)
                 and a check of the polynomial against the direct solver.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from depth_cert import cert  # noqa: E402
from depth_poly import coeffs  # noqa: E402
from poly_exact import fer_poly_stride  # noqa: E402

LB_GRID = [float(2 ** (k / 2)) for k in range(6, 25)]  # 8 ... 4096, half-octave steps
M_GRID = [1, 2, 4, 8, 16, 32, 64]
INDEP_CODES = [("Hamming(7,4)", 7, 1, 32), ("BCH(15,7)", 15, 2, 18),
               ("Golay(23,12)", 23, 3, 11), ("BCH(31,21)", 31, 2, 6)]
DEPTH_CODES = [("Hamming(7,4)", 7, 1, 32), ("BCH(15,11)", 15, 1, 12),
               ("BCH(15,7)", 15, 2, 18), ("Golay(23,12)", 23, 3, 11)]


def indep_grid():
    with open(RESULTS / "indep_grid.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "n", "t", "F", "L_B", "m", "D", "fer_exact", "cwer", "fer_indep", "ratio"])
        for name, n, t, F in INDEP_CODES:
            for L in LB_GRID:
                for m in M_GRID:
                    D = m * F
                    fe = fer_poly_stride(n, t, D, F, 1, L)
                    cw = ac.exact_cwer_dp(n, t, D, ac.PG_BASE, ac.PB_BASE, ac.PBAR_BASE, L)
                    fi = 1 - (1 - cw) ** F
                    w.writerow([name, n, t, F, L, m, D, fe, cw, fi, fi / fe])
            print("indep", name, flush=True)


def depth_table():
    with open(RESULTS / "depth_coeffs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "n", "t", "F", "L_B", "lam", "cert_holds", "n_interior_max",
                    "check_abs_err", "A"])
        for name, n, t, F in DEPTH_CODES:
            for L in LB_GRID:
                A, lam = coeffs(n, t, [1] * (F - 1), L)
                mx, _ = cert(A, lam)
                err = max(abs((1 - np.polyval(A[::-1], lam ** (D - F + 1))) - fer_poly_stride(n, t, D, F, 1, L))
                          for D in (F, 4 * F, 64 * F))
                w.writerow([name, n, t, F, L, lam, int(len(mx) == 0), len(mx), err, json.dumps(list(A))])
            print("depth", name, flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["indep", "depth"]
    if "indep" in which:
        indep_grid()
    if "depth" in which:
        depth_table()
