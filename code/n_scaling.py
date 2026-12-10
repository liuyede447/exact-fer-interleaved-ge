"""Cost of the lumped solver against the code length n at fixed frame size F.

Contiguous rows, F = 8, D = 4F, L_B = 256 (lambda^g is not negligible, so every orbit is summed: the
slow case).  Each code runs in its own process with a time limit; time, peak traced memory and the
largest lumped state count prod(N_k + 1) are recorded.  Runs that exceed the limit are written as
not completed.
    python n_scaling.py            all codes, writes ../results/n_scaling.csv
    python n_scaling.py one n t    a single run (used internally)
"""
import csv
import json
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
F, L_B = 8, 256
CODES = [("Hamming(7,4)", 7, 1), ("BCH(15,7)", 15, 2), ("Golay(23,12)", 23, 3), ("BCH(31,21)", 31, 2),
         ("BCH(63,51)", 63, 2), ("BCH(127,113)", 127, 2)]
LIMIT_S = 7200
# one core: the BLAS library would otherwise use several threads for the larger codes
ONE_CORE = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}


def max_lumped_states(n):
    best = 0
    for m in range(0, n):
        for c in range(0, min(m, n - m) + 1):
            if (m == 0) != (c == 0):
                continue
            Ns = [c, m - c, c, n - m - c]
            prod = 1
            for N in Ns:
                prod *= N + 1
            best = max(best, prod)
    return best


def one(n, t):
    sys.path.insert(0, str(HERE))
    from poly_exact import fer_poly_stride
    t0, c0 = time.perf_counter(), time.process_time()
    fer = fer_poly_stride(n, t, 4 * F, F, 1, L_B)
    dt = time.perf_counter() - t0  # timed without memory tracing, which slows the solver about threefold
    cpu = time.process_time() - c0
    tracemalloc.start()
    fer_poly_stride(n, t, 4 * F, F, 1, L_B)
    peak = tracemalloc.get_traced_memory()[1]
    print(json.dumps(dict(fer=fer, seconds=dt, cpu_seconds=cpu, peak_mb=peak / 2**20)))


def main():
    rows = []
    for name, n, t in CODES:
        t0 = time.time()
        try:
            out = subprocess.run([sys.executable, __file__, "one", str(n), str(t)], capture_output=True,
                                 text=True, timeout=LIMIT_S, check=True, env={**os.environ, **ONE_CORE}).stdout
            r = json.loads(out.strip().splitlines()[-1])
            row = dict(code=name, n=n, t=t, F=F, L_B=L_B, completed=True, seconds=r["seconds"], cpu_seconds=r["cpu_seconds"],
                       peak_mb=r["peak_mb"], fer=r["fer"], max_lumped_states=max_lumped_states(n))
        except subprocess.TimeoutExpired:
            row = dict(code=name, n=n, t=t, F=F, L_B=L_B, completed=False, seconds=float("nan"), cpu_seconds=float("nan"),
                       peak_mb=float("nan"), fer=float("nan"), max_lumped_states=max_lumped_states(n))
        rows.append(row)
        print(f"{name}: {row} (wall {time.time() - t0:.0f}s)", flush=True)
        with open(RESULTS / "n_scaling.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        one(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
