"""How wrong is the independence approximation FER ~ 1-(1-CWER(D))^F used in the literature
(e.g. Moltchanov et al. 2018) compared with the exact joint FER?  Contiguous rows, BD decoding."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac
from poly_exact import fer_poly_stride
for (name, n, t, F) in [("Hamming(7,4)", 7, 1, 32), ("BCH(15,7)", 15, 2, 18), ("Golay(23,12)", 23, 3, 11), ("BCH(31,21)", 31, 2, 6)]:
    for L in (16, 64, 256, 1024):
        out = []
        for m in (1, 4, 16, 64):
            D = F * m
            fe = fer_poly_stride(n, t, D, F, 1, L)
            cw = ac.exact_cwer_dp(n, t, D, ac.PG_BASE, ac.PB_BASE, ac.PBAR_BASE, L)
            ind = 1 - (1 - cw) ** F
            out.append(f"D={D}: exact {100*fe:.2f}% indep {100*ind:.2f}% (x{ind/fe:.2f})")
        print(f"{name} L_B={L}: " + " | ".join(out), flush=True)
