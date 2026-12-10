"""Monte Carlo check of the exact residual loss of ARQ with a retry limit (state_kernel.py, harq_exact.py).

Simulates the GE channel through M attempts of one frame (contiguous rows, depth D), with G channel uses
from the last sample of an attempt to the first sample of the next, and counts frames for which every
attempt fails under bounded-distance decoding.  Writes ../results/mc_arq.csv (99.9 % Wilson intervals).
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from state_kernel import kernels_contig  # noqa: E402

CASES = [  # n, t, F, D, L_B, p_B, M, G, trials
    (31, 2, 6, 6, 1024, 0.3, 2, 101, 1_000_000),
    (15, 2, 6, 24, 256, 1.0, 3, 357, 1_000_000),
    (7, 1, 32, 32, 1024, 1.0, 3, 1125, 1_000_000),
]
BATCH = 50_000


def exact(n, t, F, D, L_B, p_b, M, G):
    _, Lk, pi, P = kernels_contig(n, t, F, D, L_B, p_b=p_b)
    v = pi @ Lk
    Pg = np.linalg.matrix_power(P, G)
    for _ in range(M - 1):
        v = v @ Pg @ Lk
    return float(v.sum())


def simulate(n, t, F, D, L_B, p_b, M, G, N, seed):
    _, _, pi_b, _, _, P = ac.ge_params(L_B, p_b=p_b)
    PG = np.linalg.matrix_power(P, G)
    span = (n - 1) * D + F
    times = np.array([j * D + r for j in range(n) for r in range(F)])
    rows = np.array([r for j in range(n) for r in range(F)])
    rng = np.random.default_rng(seed)
    fails = 0
    for _ in range(N // BATCH):
        s = (rng.random(BATCH) < pi_b).astype(np.int8)
        allfail = np.ones(BATCH, bool)
        for a in range(M):
            if a:
                u = rng.random(BATCH)
                s = np.where(s == 1, u < PG[1, 1], u < PG[0, 1]).astype(np.int8)
            st = np.empty((BATCH, span), np.int8); st[:, 0] = s
            uu = rng.random((BATCH, span))
            for k in range(1, span):
                st[:, k] = np.where(st[:, k - 1] == 1, uu[:, k] < P[1, 1], uu[:, k] < P[0, 1])
            s = st[:, -1]
            smp = st[:, times]
            err = rng.random(smp.shape) < np.where(smp == 1, p_b, ac.PG_BASE)
            w = np.stack([err[:, rows == r].sum(axis=1) for r in range(F)], axis=1)
            allfail &= (w > t).any(axis=1)
        fails += int(allfail.sum())
    return fails


def wilson(k, N, z=3.2905):
    p = k / N; d = 1 + z * z / N
    c = (p + z * z / (2 * N)) / d; h = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / d
    return p, c - h, c + h


if __name__ == "__main__":
    out = []
    for i, (n, t, F, D, L_B, p_b, M, G, N) in enumerate(CASES):
        ex = exact(n, t, F, D, L_B, p_b, M, G)
        p, lo, hi = wilson(simulate(n, t, F, D, L_B, p_b, M, G, N, seed=[7, i]), N)
        out.append(dict(n=n, t=t, F=F, D=D, L_B=L_B, p_b=p_b, M=M, G=G, trials=N, exact=ex, mc=p, lo999=lo, hi999=hi,
                        inside=lo <= ex <= hi))
        print(f"n={n} F={F} D={D} L_B={L_B} pB={p_b} M={M} G={G}: exact {ex:.5e} MC {p:.5e} "
              f"[{lo:.5e}, {hi:.5e}] {'inside' if lo <= ex <= hi else 'OUTSIDE'}", flush=True)
    with open(HERE.parent / "results" / "mc_arq.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
