"""50-digit reference for the accuracy table (Table 1).

The chronological recursion of chrono_dp.py is rerun in mpmath with 50 significant digits (channel
parameters, matrix powers and emission probabilities all in mpmath), which is cheap for F = 2.  The two
double-precision forms of the lumped solver (1 - Sigma and the complement-free form) are compared with
it; their a-posteriori indicators kappa are reported alongside.  Writes ../results/hp_reference.csv.
"""
import csv
import sys
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE))
from kappa_full import success_with_bound  # noqa: E402
from direct_fer import fer_poly_direct  # noqa: E402

mp.mp.dps = 50
PG, PB = 1e-4, 0.5
CASES = [  # n, t, p_bar, D, L_B  (F = 2, contiguous rows)
    (31, 5, 0.002, 512, 64),
    (31, 3, 0.015, 16, 256),
    (63, 3, 0.015, 16, 256),
    (63, 5, 0.002, 512, 64),
    (63, 3, 0.005, 512, 64),
]


def chrono_mp(n, t, F, gaps, g, L_B, p_g, p_b, p_bar):
    p_g, p_b, p_bar, L_B = (mp.mpf(str(v)) for v in (p_g, p_b, p_bar, L_B))
    pi_b = (p_bar - p_g) / (p_b - p_g)
    b = 1 / L_B
    a = pi_b * b / (1 - pi_b)
    P = mp.matrix([[1 - a, a], [b, 1 - b]])
    Pc = {d: P ** int(d) for d in set(gaps) | {g}}
    pe = [p_g, p_b]
    # state: dict (s, counts tuple) -> prob
    alpha = {(0, (0,) * F): 1 - pi_b, (1, (0,) * F): pi_b}
    first = True
    for j in range(n):
        for i in range(F):
            if not first:
                d = g if i == 0 else gaps[i - 1]
                Q = Pc[d]
                new = {}
                for (s, c), v in alpha.items():
                    for s2 in (0, 1):
                        new[(s2, c)] = new.get((s2, c), 0) + v * Q[s, s2]
                alpha = new
            first = False
            new = {}
            for (s, c), v in alpha.items():
                new[(s, c)] = new.get((s, c), 0) + v * (1 - pe[s])
                if c[i] < t:
                    c2 = c[:i] + (c[i] + 1,) + c[i + 1:]
                    new[(s, c2)] = new.get((s, c2), 0) + v * pe[s]
            alpha = new
    return 1 - mp.fsum(alpha.values())


def main():
    rows = []
    for n, t, pbar, D, L in CASES:
        gaps, g = [1], D - 1
        ref = chrono_mp(n, t, 2, gaps, g, L, PG, PB, pbar)
        S, A = success_with_bound(n, t, gaps, g, L, p_g=PG, p_b=PB, p_bar=pbar)
        a = 1 - S
        ka = A / float(ref)  # magnitude indicator of the 1 - Sigma form, relative to the FER
        c, kc = fer_poly_direct(n, t, gaps, g, L, p_g=PG, p_b=PB, p_bar=pbar, return_kappa=True)
        ea = float(abs((mp.mpf(a) - ref) / ref))
        ec = float(abs((mp.mpf(c) - ref) / ref))
        rows.append(dict(n=n, t=t, p_bar=pbar, D=D, L_B=L, fer_ref=mp.nstr(ref, 20), err_complement=ea, kappa_complement=ka,
                         err_direct=ec, kappa_direct=kc))
        print(f"n={n} t={t} pbar={pbar} D={D}: FER {mp.nstr(ref, 6)} | 1-Sigma err {ea:.1e} kappa {ka:.1e} | "
              f"complement-free err {ec:.1e} kappa {kc:.1e}", flush=True)
    with open(RESULTS / "hp_reference.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
