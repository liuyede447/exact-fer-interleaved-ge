"""Cross-layer design: choose depth D <= D_max (multiples of F, contiguous rows) to minimise FER.
Exact vs independence-approximation choice; report true FER, latency of the interleaving block (nD bit times),
selective-repeat goodput R(1-FER) and mean delivery time T_blk/(1-FER) in units of n*F bit times."""
import csv, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"  # all CSV outputs go to ../results
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac
from depth_poly import coeffs
rows = []
for (name, n, k, t, F) in [("Hamming(7,4)", 7, 4, 1, 32), ("BCH(15,11)", 15, 11, 1, 12), ("BCH(15,7)", 15, 7, 2, 18), ("Golay(23,12)", 23, 12, 3, 11)]:
    for L in (64, 256, 1024):
        A, lam = coeffs(n, t, [1] * (F - 1), L)
        for Dmax in (256, 2048):
            Ds = np.arange(F, Dmax + 1, F)
            ex = 1 - np.polyval(A[::-1], lam ** (Ds - F + 1.0))
            ind = np.array([1 - (1 - ac.exact_cwer_dp(n, t, int(D), ac.PG_BASE, ac.PB_BASE, ac.PBAR_BASE, L)) ** F for D in Ds])
            ie, ii = int(np.argmin(ex)), int(np.argmin(ind))
            R = k / n
            d = dict(code=name, L_B=L, D_max=Dmax, D_exact=int(Ds[ie]), fer_exact=ex[ie], D_indep=int(Ds[ii]),
                     fer_true_at_indep=ex[ii], fer_pred_indep=ind[ii], goodput_exact=R * (1 - ex[ie]), goodput_indep=R * (1 - ex[ii]),
                     latency_ratio=Ds[ii] / Ds[ie])
            rows.append(d)
            print(f"{name} L_B={L} Dmax={Dmax}: exact picks D={Ds[ie]} FER {100*ex[ie]:.2f}% | indep picks D={Ds[ii]} "
                  f"(predicts {100*ind[ii]:.2f}%, true {100*ex[ii]:.2f}%), latency x{Ds[ii]/Ds[ie]:.0f}")
with open(RESULTS / "crosslayer_design.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
