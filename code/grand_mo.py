"""P1: idealised GRAND-MO with a finite guess budget on non-perfect BCH codes, evaluated exactly.

Decoder (no interleaving, D=1): guesses error patterns in decreasing GE likelihood
(stationary, consecutive bits) and stops at the first pattern whose syndrome matches;
after K guesses it abandons.  For a fixed list the decoder corrects exactly the set
L_K = {first list entry of each syndrome}, so
   CWER = 1 - sum_{e in L_K} P(e),
   1-FER (F codewords back to back) = pi M (P M)^{F-1} 1,  M = sum_{e in L_K} T_e .
The likelihood ordering is computed on a large candidate pool (all weight<=w0 patterns,
all patterns inside one window of length <=W1, all patterns inside two windows of
length <=W2); the pool's probability mass is reported so the truncation is visible.
This ordering is the ideal one; GRAND-MO's burst-structured schedule can only do worse
at the same budget, so the comparison favours the memory-aware decoder.
"""
from __future__ import annotations

import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"  # all CSV outputs go to ../results
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from poly_exact import fer_poly_stride  # noqa: E402
from noint import fer_no_interleave  # noqa: E402


def polymul2(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1; b >>= 1
    return r


def bch_generator(n, minpolys):
    g = 1
    for m in minpolys:
        g = polymul2(g, m)
    return g


CODES = {
    # name: (n, k, t, generator, F)
    "BCH(31,21)": (31, 21, 2, bch_generator(31, [0b100101, 0b111101]), 6),
    "BCH(63,45)": (63, 45, 3, bch_generator(63, [0b1000011, 0b1010111, 0b1100111]), 3),
}


def single_bit_syndromes(n, g):
    r = g.bit_length() - 1
    out = []
    for i in range(n):
        e = 1 << i
        for j in range(n - 1, r - 1, -1):
            if (e >> j) & 1:
                e ^= g << (j - r)
        out.append(e)
    return np.array(out, dtype=np.uint64), r


def syndromes(patterns_bits, sb):
    """patterns_bits: (N, n) bool array."""
    s = np.zeros(patterns_bits.shape[0], dtype=np.uint64)
    for i in range(patterns_bits.shape[1]):
        s ^= np.where(patterns_bits[:, i], sb[i], np.uint64(0))
    return s


def candidate_pool(n, w0, W1, W2):
    pats = set()
    for w in range(w0 + 1):
        for c in itertools.combinations(range(n), w):
            pats.add(c)
    for s in range(n):  # one window starting at s (first error at s)
        for L in range(1, W1 + 1):
            if s + L > n:
                break
            inner = range(s + 1, s + L - 1)
            last = s + L - 1
            if L == 1:
                pats.add((s,))
                continue
            for m in range(len(inner) + 1):
                for c in itertools.combinations(inner, m):
                    pats.add((s,) + c + (last,))
    # two short windows
    short = []
    for s in range(n):
        for L in range(1, W2 + 1):
            if s + L > n:
                break
            if L == 1:
                short.append((s,)); continue
            for m in range(L - 1):
                for c in itertools.combinations(range(s + 1, s + L - 1), m):
                    short.append((s,) + c + (s + L - 1,))
    for a, b in itertools.combinations(short, 2):
        if a[-1] < b[0] - 1:
            pats.add(a + b)
    bits = np.zeros((len(pats), n), dtype=bool)
    for i, p in enumerate(pats):
        bits[i, list(p)] = True
    return bits


def path_matrices(bits, P, p_g, p_b):
    N, n = bits.shape
    def emit(col):
        return np.stack([np.where(col, p_g, 1 - p_g), np.where(col, p_b, 1 - p_b)], axis=1)
    e0 = emit(bits[:, 0])
    T = np.zeros((N, 2, 2)); T[:, 0, 0] = e0[:, 0]; T[:, 1, 1] = e0[:, 1]
    for j in range(1, n):
        T = np.einsum("nab,bc->nac", T, P) * emit(bits[:, j])[:, None, :]
    return T


def evaluate(code, L_B, p_g, p_b, p_bar, budgets, pool_bits, sb):
    n, k, t, g, F = CODES[code]
    _, _, pi_b, lam, tau, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    pi_v = np.array([1 - pi_b, pi_b])
    T = path_matrices(pool_bits, P, p_g, p_b)
    prob = (pi_v[None, :, None] * T).sum(axis=(1, 2))
    order = np.argsort(-prob, kind="stable")
    S = syndromes(pool_bits[order], sb)
    res = {"pool_mass": float(prob.sum())}
    for K in budgets:
        Sk = S[:K]
        _, first_idx = np.unique(Sk, return_index=True)
        lead = order[first_idx]
        M = T[lead].sum(axis=0)
        cw = 1 - pi_v @ M @ np.ones(2)
        v = pi_v @ M
        for _ in range(F - 1):
            v = v @ P @ M
        res[f"K={K}"] = (float(cw), float(1 - v.sum()), int(len(lead)))
    # bounded-distance decoder without interleaving (exact)
    res["BD,D=1"] = fer_no_interleave(n, t, F, L_B, p_g, p_b, p_bar)
    # best block interleaver (contiguous rows, BD) within D_max, endpoints F and deep
    Ds = [F * m for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if F * m <= 2048]
    fi = {D: fer_poly_stride(n, t, D, F, 1, L_B, p_g=p_g, p_b=p_b, p_bar=p_bar) for D in Ds}
    res["BD,D=F"] = fi[F]
    Db = min(fi, key=fi.get)
    res["BD,best"] = (Db, fi[Db])
    res["tau"] = tau
    return res


if __name__ == "__main__":
    budgets = [10**3, 10**4, 10**5]
    rows = []
    for code, (w0, W1, W2) in [("BCH(31,21)", (4, 14, 6)), ("BCH(63,45)", (4, 12, 5))]:
        n, k, t, g, F = CODES[code]
        sb, r = single_bit_syndromes(n, g)
        assert r == n - k
        t0 = time.time()
        pool = candidate_pool(n, w0, W1, W2)
        # sanity: all patterns of weight <= t have distinct syndromes (t-error-correcting)
        w = pool.sum(axis=1)
        Sl = syndromes(pool[w <= t], sb)
        assert len(np.unique(Sl)) == len(Sl), "generator is not t-error-correcting"
        print(f"{code}: n={n} k={k} t={t} F={F}  pool={len(pool)} patterns ({time.time()-t0:.0f}s)", flush=True)
        for (pg, pb) in [(1e-3, 0.30), (1e-5, 0.50)]:
            for L in [8, 16, 32, 64, 128, 256, 512, 1024]:
                rr = evaluate(code, L, pg, pb, 0.015, budgets, pool, sb)
                line = (f"  pG={pg:g} pB={pb} L_B={L:5d}: pool mass={rr['pool_mass']:.6f} | BD D=1 {100*rr['BD,D=1']:.2f}% | "
                        + " ".join(f"GRAND K={K}: CW {100*rr[f'K={K}'][0]:.3f}% FER {100*rr[f'K={K}'][1]:.2f}%" for K in budgets)
                        + f" | BD D=F {100*rr['BD,D=F']:.2f}% | BD best D={rr['BD,best'][0]} {100*rr['BD,best'][1]:.2f}%")
                print(line, flush=True)
                rows.append(dict(code=code, p_g=pg, p_b=pb, L_B=L, pool_mass=rr["pool_mass"], fer_bd_d1=rr["BD,D=1"],
                                 **{f"cwer_grand_K{K}": rr[f"K={K}"][0] for K in budgets},
                                 **{f"fer_grand_K{K}": rr[f"K={K}"][1] for K in budgets},
                                 fer_bd_dF=rr["BD,D=F"], best_D=rr["BD,best"][0], fer_bd_best=rr["BD,best"][1]))
    with open(RESULTS / "grand_mo_results.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("saved grand_mo_results.csv")
