"""Runtime: chronological DP (exponential in F) vs polynomial solver.  Contiguous rows, D=4F, L_B=256
(lambda^g not negligible, so the polynomial solver sums many orbits: its slow case)."""
import csv, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"  # all CSV outputs go to ../results
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from poly_exact import fer_poly
from chrono_dp import fer_chrono
CAP = 2 ** 25  # DP state-size cap (2*(t+1)^F doubles)
rows = []
for (name, n, t, Fs) in [("Hamming(7,4)", 7, 1, [8, 12, 16, 20, 24, 32]), ("BCH(15,7)", 15, 2, [4, 8, 12, 15, 18]),
                         ("Golay(23,12)", 23, 3, [4, 8, 11, 16]), ("BCH(31,21)", 31, 2, [4, 8, 12, 16]),
                         ("BCH(63,51)", 63, 2, [2, 4, 8, 12])]:
    for F in Fs:
        D = 4 * F; gaps = [1] * (F - 1); g = D - F + 1
        t0 = time.time(); a = fer_poly(n, t, gaps, g, 256); tp = time.time() - t0
        states = 2 * (t + 1) ** F
        if states <= CAP:
            t0 = time.time(); b = fer_chrono(n, t, gaps, g, 256); td = time.time() - t0; rel = abs(a - b) / b
        else:
            td, rel = float("nan"), float("nan")
        print(f"{name} F={F}: DP states={states:.3g} DP {td:.2f}s | poly {tp:.2f}s | rel {rel:.1e}", flush=True)
        rows.append(dict(code=name, n=n, t=t, F=F, dp_states=states, dp_s=td, poly_s=tp, rel=rel))
with open(RESULTS / "runtime.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
