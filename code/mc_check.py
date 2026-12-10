"""Independent Monte Carlo check of the exact FER.

The channel is simulated directly: for contiguous rows r = 0..F-1 of a D x n interleaver read out
column by column, bit (r, j) is sent at time j*D + r.  The GE state is sampled at these nF times in
order (one step of P^d between consecutive times d apart, started from the stationary law), each bit
is in error with probability p_G or p_B, and a codeword decodes when it has at most t errors.  No part
of the exact solver is used.  The exact value must fall inside the 99.9% Wilson interval.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from poly_exact import fer_poly_stride  # noqa: E402

CASES = [  # name, n, t, F, D, L_B
    ("Hamming(7,4)", 7, 1, 32, 32, 1024),
    ("Hamming(7,4)", 7, 1, 32, 2048, 1024),
    ("BCH(15,7)", 15, 2, 18, 72, 256),
    ("Golay(23,12)", 23, 3, 11, 44, 64),
    ("BCH(31,21)", 31, 2, 6, 6, 16),
    ("BCH(31,21)", 31, 2, 6, 1536, 256),
]
N_TRIALS = 10_000_000
BATCH = 200_000
Z = 3.2905  # two-sided 99.9 %


def simulate(n, t, F, D, L_B, trials, rng, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    _, _, pi_b, _, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    times = np.array(sorted(j * D + r for j in range(n) for r in range(F)))
    row_of = np.array([tm % D for tm in times])
    gaps = np.diff(times)
    Pd = {int(d): np.linalg.matrix_power(P, int(d))[:, 1] for d in set(gaps.tolist())}  # P(next bad | cur)
    lost = 0
    done = 0
    while done < trials:
        B = min(BATCH, trials - done)
        bad = rng.random(B) < pi_b
        errs = np.zeros((B, F), dtype=np.int16)
        e = rng.random(B) < np.where(bad, p_b, p_g)
        errs[:, row_of[0]] += e
        for k, d in enumerate(gaps, start=1):
            pb_next = Pd[int(d)]
            bad = rng.random(B) < np.where(bad, pb_next[1], pb_next[0])
            e = rng.random(B) < np.where(bad, p_b, p_g)
            errs[:, row_of[k]] += e
        lost += int(np.any(errs > t, axis=1).sum())
        done += B
    return lost


def wilson(k, N, z=Z):
    p = k / N
    den = 1 + z * z / N
    c = (p + z * z / (2 * N)) / den
    h = z * np.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / den
    return c - h, c + h


def main():
    rows = []
    for i, (name, n, t, F, D, L) in enumerate(CASES):
        rng = np.random.default_rng(np.random.SeedSequence([20261209, i]))
        k = simulate(n, t, F, D, L, N_TRIALS, rng)
        exact = fer_poly_stride(n, t, D, F, 1, L)
        lo, hi = wilson(k, N_TRIALS)
        ok = lo <= exact <= hi
        rows.append(dict(code=name, n=n, t=t, F=F, D=D, L_B=L, trials=N_TRIALS, lost=k, mc=k / N_TRIALS,
                         ci_lo=lo, ci_hi=hi, exact=exact, inside=ok))
        print(f"{name} F={F} D={D} L_B={L}: MC {100*k/N_TRIALS:.4f}% [{100*lo:.4f}, {100*hi:.4f}]  exact {100*exact:.4f}%"
              f"  {'inside' if ok else 'OUTSIDE'}", flush=True)
    with open(RESULTS / "mc_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
