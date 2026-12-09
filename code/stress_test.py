"""P2: stress test of the orbit-sum numerics at p_B=0.5 and low FER, against the
independent chronological DP; reports the a-posteriori condition number kappa."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from poly_exact import fer_poly
from chrono_dp import fer_chrono
cases = []
for n, t in [(31, 3), (31, 5), (63, 3), (63, 5)]:
    for pbar in (0.015, 0.005, 0.002):
        for D, L, gaps in [(16, 256, [1]), (64, 1024, [1]), (64, 1024, [32]), (512, 64, [1])]:
            cases.append((n, t, pbar, D, L, gaps))
for n, t, pbar, D, L, gaps in cases:
    g = D - sum(gaps)
    kw = dict(p_g=1e-4, p_b=0.5, p_bar=pbar)
    t0 = time.time()
    a, kap = fer_poly(n, t, gaps, g, L, return_kappa=True, **kw)
    t1 = time.time()
    b = fer_chrono(n, t, gaps, g, L, **kw)
    print(f"n={n:3d} t={t} pbar={pbar} D={D:4d} L={L:4d} gaps={gaps}: FER_poly={a:.6e} FER_dp={b:.6e} rel={abs(a-b)/b:.1e} kappa={kap:.3g} ({t1-t0:.1f}s)", flush=True)
