"""Local search over row mappings at large F (12..32) with the polynomial exact solver.

Gap vector: (Delta_1..Delta_{F-1}, g), all >= 1, summing to D.  Contiguous = (1,..,1, D-F+1).
Moves: shift k units from coordinate i to coordinate j (k in {1, 2, 4, ...}), first improvement.
Random restarts + structured starts (max stride, cyclic block, two clusters).
"""
from __future__ import annotations
import csv, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"  # all CSV outputs go to ../results
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from poly_exact import fer_poly  # noqa: E402

def f(n, t, v, L):
    return fer_poly(n, t, list(v[:-1]), int(v[-1]), L)

def local_descent(n, t, v, L, cache):
    v = list(v); best = cache.setdefault(tuple(v), f(n, t, v, L))
    F = len(v); improved = True
    while improved:
        improved = False
        for k in (8, 4, 2, 1):
            for i in range(F):
                if v[i] - k < 1: continue
                for j in range(F):
                    if j == i: continue
                    w = v.copy(); w[i] -= k; w[j] += k
                    key = tuple(w)
                    if key not in cache: cache[key] = f(n, t, w, L)
                    if cache[key] < best - 1e-15:
                        v, best, improved = w, cache[key], True
                        break
                if improved: break
            if improved: break
    return v, best

def random_comp(rng, D, F):
    cuts = np.sort(rng.choice(np.arange(1, D), F - 1, replace=False))
    return list(np.diff(np.concatenate([[0], cuts, [D]])).astype(int))

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    cases = []
    for (n, t, F) in [(7, 1, 12), (7, 1, 16), (7, 1, 32), (15, 1, 12)]:
        for mult in (2, 4, 8):
            for L in (16, 64, 256):
                cases.append((n, t, F, F * mult, L))
    rows = []
    for (n, t, F, D, L) in cases:
        t0 = time.time(); cache = {}
        contig = [1] * (F - 1) + [D - F + 1]
        fc = f(n, t, contig, L); cache[tuple(contig)] = fc
        q, r = divmod(D, F); maxs = [q + (1 if i < r else 0) for i in range(F)]
        h = F // 2; cyc = [1] * (F - 1) + [D - F + 1]; cyc[h - 1] = D - F + 1; cyc[-1] = 1  # block split across wrap
        starts = [maxs, cyc] + [random_comp(rng, D, F) for _ in range(6)]
        results = []
        for s in starts:
            v, b = local_descent(n, t, s, L, cache)
            results.append((b, v))
        bmin, vmin = min(results, key=lambda x: x[0])
        is_contig = tuple(vmin) == tuple(contig)
        line = (f"n={n} t={t} F={F} D={D} L={L}: contig={fc:.6e} best_found={bmin:.6e} "
                f"contig_is_best={is_contig or bmin >= fc - 1e-15} max_stride={cache[tuple(maxs)]:.6e} "
                f"evals={len(cache)} ({time.time()-t0:.0f}s)")
        if not (is_contig or bmin >= fc - 1e-15):
            line += f" BEST={vmin}"
        print(line, flush=True)
        rows.append(dict(n=n, t=t, F=F, D=D, L_B=L, fer_contig=fc, fer_best=bmin, fer_maxstride=cache[tuple(maxs)],
                         contig_best=int(is_contig or bmin >= fc - 1e-15), evals=len(cache), best_vec=" ".join(map(str, vmin))))
    with open(RESULTS / "row_local_search.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("saved row_local_search.csv")
