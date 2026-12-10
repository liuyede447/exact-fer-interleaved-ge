"""Two checks of how far the results of the base channel carry over.

low : the 24 latency-constrained designs of crosslayer_design.py at two lower error rates
      (mean bit error rate 1e-3 with p_G = 1e-5, and 1e-4 with p_G = 1e-6; p_B = 0.3).
      The depth coefficients are exact. The FER and CWER are evaluated at 200 bits.
t   : overestimate of the independence product for a fixed code length, frame size, depth and channel
      while only the correction radius t changes (n = 15, F = 12 and n = 31, F = 6; base channel).
Writes ../results/lowerr_design.csv and ../results/t_effect.csv.
    python sensitivity.py {low,t}    (serial, restarts at the last completed setting)
"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

from bounded_sweep import check_headroom, checkpoint, limit_process

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

CODES = [("Hamming(7,4)", 7, 4, 1, 32), ("BCH(15,11)", 15, 11, 1, 12), ("BCH(15,7)", 15, 7, 2, 18), ("Golay(23,12)", 23, 12, 3, 11)]
LOW = [("1e-5", "0.3", "1e-3"), ("1e-6", "0.3", "1e-4")]


def indep(c, F):
    """1 - (1 - c)^F"""
    return 1 - (1 - c) ** F


def depth_coefficients(n, t, F, L, ch):
    from depth_coeffs_rational import coefficients
    from mp_coeffs import mp

    A, denominator, lam = coefficients(n, t, F, L, *ch)
    return [mp(Fraction(a, denominator)) for a in A], lam


def low(job):
    from mp_coeffs import cwer, fer_at

    (name, n, _, t, F), L, ch = job
    A, lam = depth_coefficients(n, t, F, L, ch)
    Ds = list(range(F, 2049, F))
    ex = [fer_at(A, lam, D, F) for D in Ds]
    ind = [indep(cwer(n, t, D, L, *ch), F) for D in Ds]
    out = []
    for Dmax in (256, 2048):
        m = sum(D <= Dmax for D in Ds)
        ie, ii = min(range(m), key=ex.__getitem__), min(range(m), key=ind.__getitem__)
        out.append(dict(code=name, p_g=ch[0], p_b=ch[1], p_bar=ch[2], L_B=L, D_max=Dmax, D_exact=Ds[ie], fer_exact=float(ex[ie]),
                        D_indep=Ds[ii], fer_true_at_indep=float(ex[ii]), fer_pred_indep=float(ind[ii]),
                        fer_ratio=float(ex[ii] / ex[ie]), latency_ratio=Ds[ii] / Ds[ie],
                        overestimate_max=float(max(ind[i] / ex[i] for i in range(m))),
                        exact_at_endpoint=Ds[ie] in (Ds[0], Ds[m - 1])))
    return out


def teff(job):
    from mp_coeffs import cwer, fer_at

    n, t, F, L = job
    ch = ("1e-3", "0.3", "0.015")
    A, lam = depth_coefficients(n, t, F, L, ch)
    rows = []
    for D in (F, 4 * F, 16 * F, 64 * F):
        exact = fer_at(A, lam, D, F)
        estimate = indep(cwer(n, t, D, L, *ch), F)
        rows.append(dict(n=n, t=t, F=F, L_B=L, D=D, fer_exact=float(exact), fer_indep=float(estimate),
                         ratio=float(estimate / exact)))
    return rows


def main(mode):
    if mode == "t":
        out, calculate = RESULTS / "t_effect.csv", teff
        key_columns = ("n", "t", "F", "L_B")
        jobs = [(n, t, F, L) for n, F in ((15, 12), (31, 6)) for t in (1, 2, 3) for L in (16, 64, 256, 1024)]
        keys = jobs
    else:
        out, calculate = RESULTS / "lowerr_design.csv", low
        key_columns = ("code", "L_B", "p_g", "p_b", "p_bar")
        jobs = [(c, L, ch) for ch in LOW for c in CODES for L in (64, 256, 1024)]
        keys = [(c[0], L, *ch) for c, L, ch in jobs]
    rows = []
    if out.exists():
        with out.open(newline="") as fh:
            rows.extend(csv.DictReader(fh))
    done = {tuple(row[k] for k in key_columns) for row in rows}
    for job, key in zip(jobs, keys):
        if tuple(map(str, key)) in done:
            continue
        check_headroom()
        new = calculate(job)
        rows.extend(new)
        checkpoint(out, list(new[0]), rows)
        print(f"{len(rows)} rows: {key}", flush=True)
    print(f"{out.name}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("t", "low"))
    args = parser.parse_args()
    job_handle = limit_process()
    main(args.mode)
