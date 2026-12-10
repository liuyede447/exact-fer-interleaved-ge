"""Exact analysis of ARQ with a retry limit (no combining) using the state-conditioned frame kernel.

A frame (F codewords, contiguous rows, depth D) spans s(D) = (n-1) D + F channel uses.  After a failure
the NACK arrives after f channel uses and the sender may wait w more; the next attempt starts
G = f + w + 1 channel uses after the last sample of the previous one.  Residual loss after M attempts
with depths D_1..D_M and gaps G_1..G_{M-1}:
    eps = pi L(D_1) P^{G_1} L(D_2) ... L(D_M) 1,   L(D) = P^{s(D)-1} - K(D).
Worst-case latency: Lambda = sum_i s(D_i) + sum_i (G_i - 1).
Policies, for a latency budget T:
  rule   the depth with the lowest single-shot FER among the depths whose immediate-retransmission
         latency fits in T (ties within TOL relative: the shallowest), with its best wait
  fixed  best stationary policy (one depth, one wait)
  open   best open-loop sequence (D_i, w_i); with ACK/NACK-only feedback this is the best policy of all
         (exact forward search with Pareto pruning over (time, unnormalised belief vector))
Ratios are evaluated exactly at every breakpoint of the step functions (max) and on a log-uniform grid
of NB budgets (median, 90 % quantile, share <= 1.5).
Outputs (../results): harq_exact.csv (one row per code, channel, f, M), harq_frontier.csv (step
functions on the budget grid, f = 100), harq_points.csv (per depth: FER and immediate retransmission).
  python harq_exact.py               main run
  python harq_exact.py --fine-depths depth grid F*2^k (Hamming, BCH(31,21)) -> harq_exact_finegrid.csv
  python harq_exact.py --selftest    Pareto search against brute force
"""
from __future__ import annotations

import bisect
import csv
import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import advanced_compute as ac  # noqa: E402
from state_kernel import kernels_contig  # noqa: E402

OUT = HERE.parent / "results"
FBS = [100, 1000]
WAITS = [0] + [int(round(x)) for x in np.geomspace(16, 32768, 23)]  # factor-1.41 grid
CODES = [("Hamming(7,4)", 7, 1, 32), ("BCH(31,21)", 31, 2, 6), ("BCH(63,45)", 63, 3, 6)]
DEPTH_MULT = [1, 4, 16, 64, 256]
LBS = [16, 64, 256, 1024, 4096]
MS = [2, 3, 4]
TOL = 0.01   # FER ties within 1 % (relative) are broken towards the shallower depth
NB = 400     # budgets on the log-uniform grid
CACHE_FILE = OUT / "harq_kernels.pkl"  # local cache only, not part of the data release
CACHE = pickle.load(open(CACHE_FILE, "rb")) if CACHE_FILE.exists() else {}


def step_min(times, vals):
    o = np.argsort(times, kind="stable")
    return np.asarray(times)[o], np.minimum.accumulate(np.asarray(vals, dtype=float)[o])


def eval_step(t_s, v_s, T):
    i = np.searchsorted(t_s, T, side="right") - 1
    return np.where(i >= 0, v_s[np.maximum(i, 0)], np.inf)


def pareto3(T, V):
    """Indices of the points not dominated in (T, V[:,0], V[:,1]), all minimised."""
    o = np.lexsort((V[:, 1], V[:, 0], T))
    xs, ys, keep = [], [], []
    for i in o:
        a, b = V[i]
        j = bisect.bisect_right(xs, a) - 1
        if j >= 0 and ys[j] <= b:
            continue
        k = bisect.bisect_left(xs, a)
        m = k
        while m < len(xs) and ys[m] >= b:
            m += 1
        xs[k:m] = [a]; ys[k:m] = [b]
        keep.append(i)
    return np.array(keep, dtype=int)


def openloop(pi, ker, span, Pg, FB, M):
    """Final (latency, residual) points of all non-dominated open-loop sequences of M attempts.
    A state (t, v) dominates (t', v') if t <= t' and v <= v' componentwise: every continuation of the
    second is feasible from the first and, all matrices being nonnegative, ends with a smaller loss."""
    acts = [(D, w) for D in ker for w in Pg]
    A = np.array([Pg[w] @ ker[D] for D, w in acts])
    dt = np.array([FB + w + span[D] for D, w in acts])
    T = np.array([span[D] for D in ker], dtype=np.int64)
    V = np.array([pi @ ker[D] for D in ker])
    for stage in range(2, M + 1):
        T = (T[:, None] + dt[None, :]).ravel()
        V = np.einsum("ni,aij->naj", V, A).reshape(-1, 2)
        if stage < M:
            k = pareto3(T, V); T, V = T[k], V[k]
    return T, V.sum(axis=1)


def shallowest_near_min(Ds, value):
    best = min(value(D) for D in Ds)
    return min(D for D in Ds if value(D) <= (1 + TOL) * best)


def load_kernels(name, n, t, F, L_B, p_b, DS):
    ker, fer, span = {}, {}, {}
    pi = P = None
    for D in DS:
        key = (name, p_b, L_B, D)
        if key not in CACHE:
            CACHE[key] = kernels_contig(n, t, F, D, L_B, p_b=p_b)
        K, Lk, pi, P = CACHE[key]
        ker[D] = Lk; fer[D] = float(pi @ Lk @ np.ones(2)); span[D] = (n - 1) * D + F
    return ker, fer, span, pi, P


def ratio_stats(r, prefix):
    return {f"{prefix}_median": float(np.median(r)), f"{prefix}_q90": float(np.quantile(r, 0.9)),
            f"{prefix}_share15": float(np.mean(r <= 1.5))}


def run(name, n, t, F, L_B, p_b, FB, depth_mult=DEPTH_MULT, keep_frontier=False):
    t0 = time.time()
    DS = [F * k for k in depth_mult]
    ker, fer, span, pi, P = load_kernels(name, n, t, F, L_B, p_b, DS)
    Pg = {w: np.linalg.matrix_power(P, FB + w + 1) for w in WAITS}
    Dstar = shallowest_near_min(DS, fer.get)

    def resid(D, w, M):
        v = pi @ ker[D]
        for _ in range(M - 1):
            v = v @ Pg[w] @ ker[D]
        return float(v.sum())

    def lat(D, w, M):
        return M * span[D] + (M - 1) * (FB + w)  # idle channel uses between attempts: G - 1

    rho = resid(Dstar, 0, 2) / fer[Dstar]
    rows, fr, pts_out = [], [], []
    for M in MS:
        r_star = resid(Dstar, 0, M)
        D_imm = shallowest_near_min(DS, lambda D: resid(D, 0, M))
        pts = [(lat(D, w, M), resid(D, w, M), D, w) for D in DS for w in WAITS]
        tf, vf = step_min([p[0] for p in pts], [p[1] for p in pts])
        by_D = {D: step_min([p[0] for p in pts if p[2] == D], [p[1] for p in pts if p[2] == D]) for D in DS}
        minlat = {D: lat(D, 0, M) for D in DS}

        def rule(T):
            DT = shallowest_near_min([D for D in DS if minlat[D] <= T], fer.get)
            return float(eval_step(*by_D[DT], T)), DT

        to, vo = step_min(*openloop(pi, ker, span, Pg, FB, M))
        # exact worst case: all breakpoints
        Tb = np.unique(np.concatenate([tf, to])); Tb = Tb[Tb >= tf[0]]
        rule_b = np.array([rule(T)[0] for T in Tb])
        fix_b, open_b = eval_step(tf, vf, Tb), eval_step(to, vo, Tb)
        # distribution over budgets: log-uniform grid
        Tg = np.unique(np.geomspace(tf[0], tf[-1], NB).astype(np.int64))
        rule_g = np.array([rule(T)[0] for T in Tg])
        fix_g, open_g = eval_step(tf, vf, Tg), eval_step(to, vo, Tg)
        T_deep = lat(D_imm, 0, M)
        row = dict(code=name, n=n, t=t, F=F, p_b=p_b, L_B=L_B, FB=FB, M=M, D_star=Dstar, fer_star=fer[Dstar],
                   rho=rho, resid_star_imm=r_star, indep_ratio=r_star / fer[Dstar] ** M, D_imm=D_imm,
                   resid_imm=resid(D_imm, 0, M), imm_gain=r_star / resid(D_imm, 0, M), T_deep=T_deep,
                   rule_at_T_deep=rule(T_deep)[0], open_at_T_deep=float(eval_step(to, vo, T_deep)),
                   rule_vs_fixed_max=float(np.max(rule_b / fix_b)), rule_vs_open_max=float(np.max(rule_b / open_b)),
                   fixed_vs_open_max=float(np.max(fix_b / open_b)),
                   **ratio_stats(rule_g / fix_g, "rule_vs_fixed"), **ratio_stats(rule_g / open_g, "rule_vs_open"),
                   **ratio_stats(fix_g / open_g, "fixed_vs_open"))
        rows.append(row)
        if keep_frontier:
            perD = {D: eval_step(*by_D[D], Tg) for D in DS}
            for i, T in enumerate(Tg):
                fr.append(dict(code=name, p_b=p_b, L_B=L_B, FB=FB, M=M, T=int(T), rule=rule_g[i], fixed=fix_g[i],
                               open=open_g[i], **{f"depth_{k}F": perD[F * k][i] for k in depth_mult}))
        for D in DS:
            pts_out.append(dict(code=name, p_b=p_b, L_B=L_B, FB=FB, M=M, D=D, fer=fer[D], resid_imm=resid(D, 0, M),
                                lat_imm=lat(D, 0, M), indep=fer[D] ** M))
        print(f"{name} pB={p_b} L_B={L_B:5d} f={FB:4d} M={M}: D*={Dstar} FER {100*fer[Dstar]:.2f}% rho={rho:.2f} "
              f"exact/indep={row['indep_ratio']:.1f} | imm best D={D_imm} gain {row['imm_gain']:.1f} | "
              f"rule/fixed max {row['rule_vs_fixed_max']:.2f} med {row['rule_vs_fixed_median']:.2f} | "
              f"rule/open max {row['rule_vs_open_max']:.2f} q90 {row['rule_vs_open_q90']:.2f} | "
              f"fixed/open max {row['fixed_vs_open_max']:.2f}  [{time.time()-t0:.0f}s]", flush=True)
    return rows, fr, pts_out


def write(path, data):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


def selftest():
    name, n, t, F, L, pb, FB = "BCH(31,21)", 31, 2, 6, 1024, 1.0, 100
    DS = [F * k for k in DEPTH_MULT]
    ker, fer, span, pi, P = load_kernels(name, n, t, F, L, pb, DS)
    W = WAITS[::3]
    Pg = {w: np.linalg.matrix_power(P, FB + w + 1) for w in W}
    for M in (2, 3):
        to, vo = step_min(*openloop(pi, ker, span, Pg, FB, M))
        bt, bv = [], []
        for seq in itertools.product(DS, repeat=M):
            for ws in itertools.product(W, repeat=M - 1):
                v = pi @ ker[seq[0]]; T = span[seq[0]]
                for D, w in zip(seq[1:], ws):
                    v = v @ Pg[w] @ ker[D]; T += FB + w + span[D]
                bt.append(T); bv.append(v.sum())
        tb, vb = step_min(bt, bv)
        Ts = np.unique(np.concatenate([to, tb]))
        err = np.max(np.abs(eval_step(to, vo, Ts) - eval_step(tb, vb, Ts)) / eval_step(tb, vb, Ts))
        print(f"selftest M={M}: {len(bt)} sequences, max relative difference Pareto vs brute force {err:.1e}")


def main(fine=False):
    allrows, allfr, allpts = [], [], []
    codes = CODES[:2] if fine else CODES
    dm = [1, 2, 4, 8, 16, 32, 64, 128, 256] if fine else DEPTH_MULT
    for FB in ([100] if fine else FBS):
        for (name, n, t, F) in codes:
            for p_b in [ac.PB_BASE, 1.0]:
                for L_B in LBS:
                    rows, fr, pts = run(name, n, t, F, L_B, p_b, FB, dm, keep_frontier=(FB == 100 and not fine))
                    pickle.dump(CACHE, open(CACHE_FILE, "wb"))
                    allrows += rows; allfr += fr; allpts += pts
                    if fine:
                        write(OUT / "harq_exact_finegrid.csv", allrows)
                    else:
                        write(OUT / "harq_exact.csv", allrows); write(OUT / "harq_points.csv", allpts)
                        if allfr:
                            write(OUT / "harq_frontier.csv", allfr)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main(fine="--fine-depths" in sys.argv)
