"""P1b: solid-burst GE channel (p_G=0, p_B=1, the An-Medard-Duffy setting) at the same mean BER.

With p_G=0, p_B=1 the error pattern equals the bad-state indicator, so every pattern is a union of
solid runs.  Pool = empty + all single runs + all pairs of runs (+ all triples for n<=31), which is
nearly complete; its mass is printed.  Budgets include the whole pool (unlimited guessing).
Reports CWER and FER side by side for GRAND (ideal order) and BD at D=1, D=F and best deep D.
"""
from __future__ import annotations
import csv, itertools, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"  # all CSV outputs go to ../results
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
import grand_mo as gm  # noqa: E402

def run_pool(n, max_runs):
    runs = [(s, e) for s in range(n) for e in range(s, n)]  # inclusive
    pats = [()]
    pats += [tuple(range(s, e + 1)) for s, e in runs]
    by_start = sorted(runs)
    def extend(prefix_end, depth, acc):
        for (s, e) in by_start:
            if s > prefix_end + 1:
                cur = acc + tuple(range(s, e + 1))
                yield cur
                if depth > 1:
                    yield from extend(e, depth - 1, cur)
    for (s, e) in by_start:
        base = tuple(range(s, e + 1))
        if max_runs >= 2:
            pats.extend(extend(e, max_runs - 1, base))
    bits = np.zeros((len(pats), n), dtype=bool)
    for i, p in enumerate(pats):
        if p: bits[i, list(p)] = True
    return bits

if __name__ == "__main__":
    pg, pb, pbar = 0.0, 1.0, 0.015
    rows = []
    for code, max_runs in [("BCH(31,21)", 3), ("BCH(63,45)", 2)]:
        n, k, t, g, F = gm.CODES[code]
        sb, r = gm.single_bit_syndromes(n, g); assert r == n - k
        t0 = time.time(); pool = run_pool(n, max_runs)
        budgets = [10**3, 10**4, 10**5, len(pool)]
        print(f"{code}: F={F} pool={len(pool)} ({time.time()-t0:.0f}s)", flush=True)
        for L in [8, 16, 32, 64, 128, 256, 512, 1024]:
            rr = gm.evaluate(code, L, pg, pb, pbar, budgets, pool, sb)
            cw_bd1 = ac.exact_cwer_dp(n, t, 1, pg, pb, pbar, L)
            line = (f"  L_B={L:5d} mass={rr['pool_mass']:.8f} | BD D=1 CW {100*cw_bd1:.3f}% FER {100*rr['BD,D=1']:.2f}% | "
                    + " ".join(f"K={K}: CW {100*rr[f'K={K}'][0]:.3f}% FER {100*rr[f'K={K}'][1]:.2f}%" for K in budgets)
                    + f" | BD D=F {100*rr['BD,D=F']:.2f}% | BD best D={rr['BD,best'][0]} {100*rr['BD,best'][1]:.2f}%")
            print(line, flush=True)
            rows.append(dict(code=code, L_B=L, pool_mass=rr["pool_mass"], cwer_bd_d1=cw_bd1, fer_bd_d1=rr["BD,D=1"],
                             **{f"cwer_K{K}": rr[f"K={K}"][0] for K in budgets[:3]}, cwer_Kall=rr[f"K={budgets[-1]}"][0],
                             **{f"fer_K{K}": rr[f"K={K}"][1] for K in budgets[:3]}, fer_Kall=rr[f"K={budgets[-1]}"][1],
                             fer_bd_dF=rr["BD,D=F"], best_D=rr["BD,best"][0], fer_bd_best=rr["BD,best"][1]))
            with open(RESULTS / "grand_solid_results.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
