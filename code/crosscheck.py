import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from poly_exact import fer_poly
from chrono_dp import fer_chrono
worst = 0
for (n, t) in [(7,1),(15,2),(23,3),(31,2),(63,2),(127,2),(127,3)]:
    for F in [2, 3]:
        for D, L in [(4,64),(16,256),(64,256),(256,64),(1024,256)]:
            for gaps in ([1]*(F-1), [D//F]*(F-1)):
                g = D - sum(gaps)
                if g < 1: continue
                t0=time.time(); a = fer_poly(n, t, gaps, g, L); t1=time.time()
                b = fer_chrono(n, t, gaps, g, L)
                rel = abs(a-b)/b
                worst = max(worst, rel)
                if n >= 63 or rel > 1e-9:
                    print(f"n={n:3d} t={t} F={F} D={D:4d} L={L} gaps={gaps}: poly={a:.12e} dp={b:.12e} rel={rel:.1e} ({t1-t0:.1f}s)", flush=True)
print("worst relative difference:", worst)
