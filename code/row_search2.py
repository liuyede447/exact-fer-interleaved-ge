import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from general_rows import fer_general, compositions
import advanced_compute as ac
cases = [  # n,t,D,F,L_B,p_g,p_b,p_bar
 (7,1,40,4,16,0.001,0.30,0.015),
 (7,1,60,4,16,0.001,0.30,0.015),
 (7,1,30,5,8,0.001,0.30,0.015),
 (7,1,48,4,8,0.001,0.30,0.015),
 (7,1,40,4,16,0.10,0.50,0.20),   # p_bar > t/(n-1)=1/6
 (7,1,40,4,16,0.0,0.50,0.015),   # p_g = 0
 (15,1,32,4,8,0.001,0.30,0.015),
]
for (n,t,D,F,L,pg,pb,pbar) in cases:
    tau = ac.ge_params(L,pg,pb,pbar)[4]
    t0=time.time(); res=[]
    for comp in compositions(D,F):
        res.append((fer_general(n,t,list(comp[:-1]),comp[-1],L,p_g=pg,p_b=pb,p_bar=pbar), comp[:-1], comp[-1]))
    res.sort()
    rank = [i for i,r in enumerate(res) if all(x==1 for x in r[1])][0]+1
    st = [r for r in res if len(set(r[1]))==1 and r[1][0]==D//F]
    print(f"n={n} D={D} F={F} L_B={L} D/tau={D/tau:.2f} pg={pg} pb={pb} pbar={pbar}: #cfg={len(res)} "
          f"best={100*res[0][0]:.4f}% {res[0][1]} g={res[0][2]} | contiguous rank={rank} {100*res[rank-1][0]:.4f}% | "
          f"max-stride={100*st[0][0] if st else float('nan'):.4f}% | worst={100*res[-1][0]:.4f}% {res[-1][1]} g={res[-1][2]} | 2nd={100*res[1][0]:.4f}% {res[1][1]} g={res[1][2]} ({time.time()-t0:.0f}s)", flush=True)
