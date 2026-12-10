"""Controlled comparison: list decoder without interleaving vs bounded-distance decoding with a block
interleaver, one code and one frame size, varying only the bad-state error probability p_B.

BCH(31,21), F = 6, mean BER p_bar = 0.015 and p_G fixed; for each p_B the stationary bad-state
probability is pi_B = (p_bar - p_G)/(p_B - p_G), so the mean BER and the mean bad sojourn L_B are
the same in every row and only the burst density p_B changes.

The list decoder guesses in exact decreasing GE likelihood over a candidate pool that is the union
of the soft-burst pool of grand_mo.py (all weight <= 4, one window <= 14, two windows <= 6) and the
solid-run pool of grand_solid.py (up to three runs).  With the whole pool as budget its FER is an
upper bound on the ideal unlimited-budget decoder over all patterns.  For a lower bound, the ideal
decoder can gain over the pool decoder, per syndrome, at most the probability of the best pattern
outside the pool, p_out (found by best-first search, max_prob_outside), so its codeword success
probability exceeds the pool decoder's by at most G = min(1 - pool_mass, 2^r p_out) and
    FER_lower = FER_pool - F * G
(the frame is lost by the pool decoder and kept by the ideal one only if some codeword gains).
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE))
import grand_mo as gm  # noqa: E402
from grand_solid import run_pool  # noqa: E402

CODE = "BCH(31,21)"
PBAR = 0.015
P_B = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
L_GRID = [8, 16, 32, 64, 256, 1024]
P_G = [1e-3, 0.0]


POOLS = {"BCH(31,21)": ((4, 14, 6), 3), "BCH(63,45)": ((4, 12, 5), 2)}


def union_pool(n, code=CODE):
    (w0, W1, W2), runs = POOLS[code]
    a = gm.candidate_pool(n, w0, W1, W2)
    b = run_pool(n, runs)
    allb = np.concatenate([a, b])
    packed = np.packbits(allb, axis=1)
    _, idx = np.unique(packed, axis=0, return_index=True)
    return allb[np.sort(idx)]


def max_prob_outside(n, P, pi_v, p_g, p_b, in_pool, max_pops=3_000_000):
    """Upper bound on max P(e) over error patterns e not in the pool (best-first search).

    U[j, s] bounds max over suffixes of P(e_{j+1..n-1} | S_j = s); v @ U is then an admissible bound
    for every completion of a prefix with forward vector v.  Patterns leave the heap in decreasing
    bound order, so the first complete pattern outside the pool is the exact maximum; if the pop cap
    is hit, the largest bound left on the heap is returned instead (still a valid upper bound).
    """
    em = np.array([[1 - p_g, 1 - p_b], [p_g, p_b]])  # em[e, s]
    U = np.ones((n, 2))
    for j in range(n - 2, -1, -1):
        U[j] = np.max([P @ (em[e] * U[j + 1]) for e in (0, 1)], axis=0)
    import heapq
    heap = []
    for e in (0, 1):
        v = pi_v * em[e]
        heapq.heappush(heap, (-(v @ U[0]), 0, v[0], v[1], e))
    pops = 0
    while heap and pops < max_pops:
        nub, pos, v0, v1, pat = heapq.heappop(heap)
        pops += 1
        if pos == n - 1:
            if pat not in in_pool:
                return -nub, pops, True
            continue
        nv = np.array([v0, v1]) @ P
        for e in (0, 1):
            w = nv * em[e]
            heapq.heappush(heap, (-(w @ U[pos + 1]), pos + 1, w[0], w[1], pat | (e << (pos + 1))))
    return (-heap[0][0] if heap else 0.0), pops, False


def main(pgs=P_G, pbs=P_B, Ls=L_GRID, code=CODE):
    n, k, t, g, F = gm.CODES[code]
    sb, r = gm.single_bit_syndromes(n, g)
    assert r == n - k
    t0 = time.time()
    pool = union_pool(n, code)
    print(f"{code}: F={F} pool={len(pool)} ({time.time() - t0:.0f}s)", flush=True)
    budgets = [10**3, 10**4, 10**5, len(pool)]
    in_pool = set(int("".join("1" if b else "0" for b in row[::-1]), 2) for row in pool) if n > 62 else         set((pool.astype(np.int64) @ (1 << np.arange(n, dtype=np.int64))).tolist())
    rows = []
    for pg in pgs:
        for pb in pbs:
            for L in Ls:
                t1 = time.time()
                rr = gm.evaluate(code, L, pg, pb, PBAR, budgets, pool, sb)
                fer_all = rr[f"K={len(pool)}"][1]
                _, _, pi_b, _, _, P = gm.ac.ge_params(L, pg, pb, PBAR)
                p_out, pops, exact_max = max_prob_outside(n, P, np.array([1 - pi_b, pi_b]), pg, pb, in_pool)
                gain = min(1.0 - rr["pool_mass"], (1 << r) * p_out)  # bound on CWER gain of the ideal decoder
                lower = max(0.0, fer_all - F * gain)
                row = dict(code=code, F=F, p_g=pg, p_b=pb, L_B=L, pool_mass=rr["pool_mass"],
                           fer_bd_d1=rr["BD,D=1"],
                           **{f"fer_list_K{K}": rr[f"K={K}"][1] for K in budgets[:3]},
                           fer_list_all=fer_all, fer_list_lower=lower,
                           p_out_max=p_out, p_out_exact=exact_max,
                           fer_bd_dF=rr["BD,D=F"], best_D=rr["BD,best"][0], fer_bd_best=rr["BD,best"][1])
                rows.append(row)
                verdict = ("list better" if fer_all < row["fer_bd_best"]
                           else "BD better" if lower > row["fer_bd_best"] else "uncertain")
                print(f"pG={pg:g} pB={pb:.1f} L_B={L:5d} mass={rr['pool_mass']:.10f} | list {100*lower:.3f}-{100*fer_all:.3f}% "
                      f"| BD D=1 {100*row['fer_bd_d1']:.2f}% D=F {100*row['fer_bd_dF']:.3f}% best D={row['best_D']} "
                      f"{100*row['fer_bd_best']:.3f}% -> {verdict} (p_out {p_out:.2e}{'' if exact_max else '*'}, {time.time() - t1:.0f}s)", flush=True)
                out = "grand_pb_sweep.csv" if code == CODE else "grand_pb_sweep_63.csv"
                with open(RESULTS / out, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pilot":
        main(pgs=[1e-3], pbs=[0.5], Ls=[64], code=sys.argv[2] if len(sys.argv) > 2 else CODE)
    elif len(sys.argv) > 1:
        main(pgs=[1e-3], code=sys.argv[1])
    else:
        main()
