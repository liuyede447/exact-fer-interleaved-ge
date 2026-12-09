"""Exhaustive row-mapping search: all C(D-1,F-1) gap vectors (Delta_1..Delta_{F-1}, g), each >= 1, sum D.
Writes row_exhaustive_table.csv: rank of contiguous rows, best/2nd/worst FER, max-stride FER."""
import csv, itertools, sys, time
from pathlib import Path
from math import comb
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"  # all CSV outputs go to ../results
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac
from poly_exact import fer_poly
def comps(D, F):
    for cuts in itertools.combinations(range(1, D), F - 1):
        b = (0,) + cuts + (D,)
        yield tuple(b[i + 1] - b[i] for i in range(F))
cases = [  # n, t, F, D, L_B, p_g, p_b, p_bar
    (7, 1, 4, 24, 256, 1e-3, 0.3, 0.015), (7, 1, 4, 40, 64, 1e-3, 0.3, 0.015), (7, 1, 4, 40, 16, 1e-3, 0.3, 0.015),
    (7, 1, 4, 60, 16, 1e-3, 0.3, 0.015), (7, 1, 4, 48, 8, 1e-3, 0.3, 0.015), (7, 1, 5, 30, 8, 1e-3, 0.3, 0.015),
    (7, 1, 3, 64, 32, 1e-3, 0.3, 0.015), (7, 1, 4, 40, 16, 0.1, 0.5, 0.2), (7, 1, 4, 40, 16, 0.0, 0.5, 0.015),
    (7, 1, 4, 40, 16, 0.0, 1.0, 0.015), (15, 1, 4, 32, 8, 1e-3, 0.3, 0.015), (15, 1, 3, 48, 64, 1e-3, 0.3, 0.015),
    (15, 2, 3, 40, 32, 1e-3, 0.3, 0.015), (15, 2, 4, 32, 16, 1e-5, 0.5, 0.015)]
rows = []
for (n, t, F, D, L, pg, pb, pbar) in cases:
    t0 = time.time()
    tau = ac.ge_params(L, pg, pb, pbar)[4]
    res = sorted((fer_poly(n, t, list(v[:-1]), v[-1], L, p_g=pg, p_b=pb, p_bar=pbar), v) for v in comps(D, F))
    contig = tuple([1] * (F - 1) + [D - F + 1])
    rank = 1 + next(i for i, (_, v) in enumerate(res) if v == contig)
    q, r = divmod(D, F); ms = tuple(q + (1 if i < r else 0) for i in range(F))
    fms = next(f for f, v in res if v == ms)
    d = dict(n=n, t=t, F=F, D=D, L_B=L, p_g=pg, p_b=pb, p_bar=pbar, D_over_tau=D / tau, n_cfg=len(res), contig_rank=rank,
             fer_contig=res[rank - 1][0], fer_2nd=res[1][0], gaps_2nd=" ".join(map(str, res[1][1])), fer_maxstride=fms,
             fer_worst=res[-1][0], gaps_worst=" ".join(map(str, res[-1][1])))
    rows.append(d)
    print(f"n={n} t={t} F={F} D={D} L_B={L} pG={pg} pB={pb} pbar={pbar} D/tau={D/tau:.2f} cfg={len(res)} contig rank={rank} "
          f"{100*d['fer_contig']:.4f}% 2nd {100*d['fer_2nd']:.4f}% ({d['gaps_2nd']}) maxstride {100*fms:.4f}% worst {100*d['fer_worst']:.4f}% ({time.time()-t0:.0f}s)", flush=True)
with open(RESULTS / "row_exhaustive_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
