"""Two-sided bounds on the FER of the ideal likelihood-ordered list decoder (all 2^n patterns ranked).

A pool decoder knows only the candidate pool.  Ranking all patterns lowers the codeword error rate,
but it need not lower the FER, because it changes which codewords of a frame fail together.  (For the
cyclic Hamming(7,4) code, p_G = 1e-5, p_B = 0.5, p_bar = 0.015, L_B = 8 and F = 3, the pool of weight
<= 1 has FER 6.3044 % and the ideal decoder 6.3280 %; run with argument `example`.)  So both sides are
bounded, and for every way of breaking ties between equally likely patterns.

For syndrome s let p_s be the largest probability in the pool (0 if the pool has no such pattern) and
p_out an upper bound on the probability of every pattern outside the pool.  If p_s > p_out, the ideal
decoder corrects one of the pool patterns that attain p_s.  Let R be the other syndromes: there the
ideal decoder may correct a pattern outside the pool, of total probability at most
G = min(1 - mass, |R| p_out).  Let T_lo(s), T_hi(s) be the entrywise minimum and maximum of the path
matrices over the pool patterns that attain p_s.  All matrices are nonnegative, so with FER[M] the
frame error rate of a decoder whose corrected patterns have path matrices summing to M,
    FER[sum_all T_hi] - F G <= FER_ideal <= min(FER[sum_{s not in R} T_lo], FER[sum_all T_lo] + F (1 - mass)).
The last term holds because P(pool leaders given up) <= P(patterns gained) <= 1 - mass.  Frame
differences are bounded by a union over the F codewords.  If R is empty and there are no ties, both
ends coincide and the pool decoder is the ideal decoder.

Reads p_out from grand_pb_sweep.csv / grand_pb_sweep_63.csv; writes ../results/grand_bounds.csv.
The argument `solid` treats the pools of grand_solid.py (p_G = 0, p_B = 1) -> grand_bounds_solid.csv.
    python grand_bounds.py "BCH(31,21)" | "BCH(63,45)" | merge | solid | example
"""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
import grand_mo as gm  # noqa: E402

PBAR = 0.015
SWEEP = {"BCH(31,21)": "grand_pb_sweep.csv", "BCH(63,45)": "grand_pb_sweep_63.csv"}


def fer_of(M, P, pi_v, F):
    v = pi_v @ M
    for _ in range(F - 1):
        v = v @ P @ M
    return float(1 - v.sum())


def bounds(T, prob, S, n_syn, p_out, P, pi_v, F, tol=1e-9):
    """dict: lower and upper bound, syndromes whose pattern may lie outside the pool, tied patterns."""
    syn, inv = np.unique(S, return_inverse=True)
    top = np.zeros(len(syn)); np.maximum.at(top, inv, prob)
    first = prob >= top[inv] * (1 - tol)
    lo = np.full((len(syn), 2, 2), np.inf); hi = np.zeros((len(syn), 2, 2))
    np.minimum.at(lo, inv[first], T[first]); np.maximum.at(hi, inv[first], T[first])
    keep = top > p_out * (1 + tol)
    n_rep = n_syn - int(keep.sum())
    out = max(1 - float(prob.sum()), 0.0)
    return dict(lower=max(0.0, fer_of(hi.sum(axis=0), P, pi_v, F) - F * min(out, n_rep * p_out)),
                upper=min(fer_of(lo[keep].sum(axis=0), P, pi_v, F), fer_of(lo.sum(axis=0), P, pi_v, F) + F * out),
                replaceable=n_rep, ties=int(first.sum()) - len(syn))


def leaders(prob, S):
    order = np.argsort(-prob, kind="stable")
    _, first = np.unique(S[order], return_index=True)
    return order[first]


def sweep(code):
    from grand_pb_sweep import union_pool
    n, k, t, g, F = gm.CODES[code]
    sb, r = gm.single_bit_syndromes(n, g)
    pool = union_pool(n, code)
    S = gm.syndromes(pool, sb)
    out = []
    for row in csv.DictReader(open(RES / SWEEP[code])):
        pg, pb, L = float(row["p_g"]), float(row["p_b"]), float(row["L_B"])
        _, _, pi_b, _, _, P = ac.ge_params(L, pg, pb, PBAR)
        pi_v = np.array([1 - pi_b, pi_b])
        T = gm.path_matrices(pool, P, pg, pb)
        prob = (pi_v[None, :, None] * T).sum(axis=(1, 2))
        fer = fer_of(T[leaders(prob, S)].sum(axis=0), P, pi_v, F)
        b = bounds(T, prob, S, 1 << r, float(row["p_out_max"]), P, pi_v, F)
        assert abs(fer - float(row["fer_list_all"])) < 1e-9, (fer, row["fer_list_all"])
        out.append(dict(code=code, F=F, p_g=pg, p_b=pb, L_B=int(L), fer_pool=fer, ideal_lower=b["lower"],
                        ideal_upper=b["upper"], replaceable=b["replaceable"], ties=b["ties"], syndromes=1 << r))
        print(f"{code} pG={pg:g} pB={pb:g} L={L:g}: pool {100*fer:.4f}% ideal in [{100*b['lower']:.4f}, {100*b['upper']:.4f}]% "
              f"replaceable {b['replaceable']} ties {b['ties']}", flush=True)
        with open(RES / f"grand_bounds_{n}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


def solid():
    from grand_pb_sweep import max_prob_outside
    from grand_solid import run_pool
    out = []
    for code, runs in [("BCH(31,21)", 3), ("BCH(63,45)", 2)]:
        n, k, t, g, F = gm.CODES[code]
        sb, r = gm.single_bit_syndromes(n, g)
        pool = run_pool(n, runs)
        S = gm.syndromes(pool, sb)
        in_pool = set(int("".join("1" if b else "0" for b in row[::-1]), 2) for row in pool)
        for row in csv.DictReader(open(RES / "grand_solid_results.csv")):
            if row["code"] != code:
                continue
            L = float(row["L_B"])
            _, _, pi_b, _, _, P = ac.ge_params(L, 0.0, 1.0, PBAR)
            pi_v = np.array([1 - pi_b, pi_b])
            T = gm.path_matrices(pool, P, 0.0, 1.0)
            prob = (pi_v[None, :, None] * T).sum(axis=(1, 2))
            p_out, _, exact = max_prob_outside(n, P, pi_v, 0.0, 1.0, in_pool)
            fer = fer_of(T[leaders(prob, S)].sum(axis=0), P, pi_v, F)
            assert abs(fer - float(row["fer_Kall"])) < 1e-9, (fer, row["fer_Kall"])
            b = bounds(T, prob, S, 1 << r, p_out, P, pi_v, F)
            bF, bb = float(row["fer_bd_dF"]), float(row["fer_bd_best"])
            v = ["+" if b["upper"] < x else "-" if b["lower"] > x else "o" for x in (bF, bb)]
            out.append(dict(code=code, F=F, L_B=int(L), fer_pool=fer, ideal_lower=b["lower"], ideal_upper=b["upper"],
                            replaceable=b["replaceable"], ties=b["ties"], p_out=p_out, p_out_exact=exact,
                            bd_DF=bF, best_D=row["best_D"], bd_best=bb, vs_DF=v[0], vs_best=v[1]))
            print(out[-1], flush=True)
            with open(RES / "grand_bounds_solid.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


def example(trials=200, seed=1):
    """Exhaustive check on Hamming(7,4): the counterexample, and the bounds for random channels and pools."""
    n, r = 7, 3
    allp = np.array(list(itertools.product((0, 1), repeat=n)), dtype=bool)
    sb, _ = gm.single_bit_syndromes(n, 0b1011)
    S = gm.syndromes(allp, sb)
    w = allp.sum(axis=1)

    def one(pg, pb, L, F, wmax):
        _, _, pi_b, _, _, P = ac.ge_params(L, pg, pb, PBAR)
        pi_v = np.array([1 - pi_b, pi_b])
        T = gm.path_matrices(allp, P, pg, pb)
        prob = (pi_v[None, :, None] * T).sum(axis=(1, 2))
        ideal = fer_of(T[leaders(prob, S)].sum(axis=0), P, pi_v, F)
        idx = np.flatnonzero(w <= wmax)
        p_out = prob[w > wmax].max()
        fer = fer_of(T[idx[leaders(prob[idx], S[idx])]].sum(axis=0), P, pi_v, F)
        b = bounds(T[idx], prob[idx], S[idx], 1 << r, p_out, P, pi_v, F)
        return fer, ideal, b["lower"], b["upper"]

    fer, ideal, lo, hi = one(1e-5, 0.5, 8, 3, 1)
    print(f"counterexample: pool {100*fer:.4f}%, ideal {100*ideal:.4f}%, bounds [{100*lo:.4f}, {100*hi:.4f}]%")
    rng = np.random.default_rng(seed)
    worse = 0
    for _ in range(trials):
        fer, ideal, lo, hi = one(10 ** rng.uniform(-5, -2.2), rng.uniform(0.05, 1), 2 ** rng.uniform(1, 9),
                                 int(rng.integers(2, 12)), int(rng.integers(0, 4)))
        assert lo - 1e-12 <= ideal <= hi + 1e-12, (lo, ideal, hi)
        worse += ideal > fer + 1e-12
    print(f"{trials} random cases: ideal FER inside the bounds in all; ideal worse than the pool decoder in {worse}")


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "example":
        example()
    elif arg == "solid":
        solid()
    elif arg == "merge":
        rows = [r for n in (31, 63) for r in csv.DictReader(open(RES / f"grand_bounds_{n}.csv"))]
        with open(RES / "grand_bounds.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        for n in (31, 63):
            (RES / f"grand_bounds_{n}.csv").unlink()
    else:
        sweep(arg)
