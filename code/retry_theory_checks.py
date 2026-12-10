"""Numerical checks of the retry-limit propositions (Section 7) and of the long-burst limits.

Uses the failure kernels of harq_exact.py (recomputed when the local cache is missing):
  1. prod FER(D_i) <= eps_M <= min FER(D_i) for every pair and triple of depths, with and without waits;
  2. the coefficient of lambda^G at any gap is nonnegative, so eps_M does not increase with a gap;
  3. for M = 3 and one depth, an equal split of the total wait minimises eps_3;
  4. the ratio eps_M / FER^M at D = F against its ceiling FER^(1-M) and against the long-burst limit.
Writes ../results/retry_limits.csv (item 4).    python retry_theory_checks.py
"""
import itertools

from bounded_sweep import check_headroom, checkpoint, limit_process

job_handle = limit_process() if __name__ == "__main__" else None

import numpy as np  # noqa: E402

import advanced_compute as ac  # noqa: E402
from harq_exact import CODES, DEPTH_MULT, LBS, MS, OUT, load_kernels  # noqa: E402
from poly_exact import h_by_weight  # noqa: E402

ONE = np.ones(2)


def power(P, h):
    return np.linalg.matrix_power(P, int(h))


def main():
    check_headroom()
    rows, low, up, slope, split, n_split = [], np.inf, -np.inf, np.inf, 0.0, 0
    for name, n, t, F in CODES:
        for p_b in (0.3, 1.0):
            h = h_by_weight(n, t, ac.PG_BASE, p_b)
            for L_B in LBS:
                DS = [F * k for k in DEPTH_MULT]
                ker, fer, _, pi, P = load_kernels(name, n, t, F, L_B, p_b, DS)
                lam = P[1, 1] - P[0, 1]
                r, l = np.array([-pi[1], pi[0]]), np.array([-1.0, 1.0])
                for M in (2, 3):
                    for Ds in itertools.product(DS, repeat=M):
                        for G in (101, 1001, 8293):
                            v = pi @ ker[Ds[0]]
                            for D in Ds[1:]:
                                v = v @ power(P, G) @ ker[D]
                            eps, prod = v.sum(), np.prod([fer[D] for D in Ds])
                            low, up = min(low, eps / prod), max(up, eps / min(fer[D] for D in Ds))
                            for i in range(1, M):       # slope in lambda^{G_i} with the other gaps fixed
                                a = pi @ ker[Ds[0]]
                                for D in Ds[1:i]:
                                    a = a @ power(P, G) @ ker[D]
                                b = ker[Ds[-1]] @ ONE
                                for D in reversed(Ds[i:-1]):
                                    b = ker[D] @ power(P, G) @ b
                                slope = min(slope, (a @ r) * (l @ b) / eps)
                for D in DS:
                    for total in (202, 1202, 8000):
                        eps3 = lambda G1: float(pi @ ker[D] @ power(P, G1) @ ker[D] @ power(P, total - G1) @ ker[D] @ ONE)
                        best = min(eps3(G1) for G1 in range(1, total, max(1, total // 40)))
                        split, n_split = max(split, eps3(total // 2) / best - 1), n_split + 1
                fail = 1 - np.array([h[0], h[n]]) ** F   # frame failure with the state frozen at good, bad
                q = fer[F]
                for M in MS:
                    v = pi @ ker[F]
                    for _ in range(M - 1):
                        v = v @ power(P, 101) @ ker[F]
                    rows.append(dict(code=name, F=F, p_b=p_b, L_B=L_B, M=M, fer_DF=q, eps_imm=v.sum(), ratio=v.sum() / q ** M,
                                     ceiling=q ** (1 - M), ratio_limit=float(pi @ fail ** M / (pi @ fail) ** M), fer_limit=float(pi @ fail)))
    print(f"1. eps/prod >= {low:.12f}, eps/min FER <= {up:.12f}")
    print(f"2. smallest relative coefficient of lambda^G: {slope:.3e}")
    print(f"3. equal split: largest relative excess over the scanned splits {split:.2e} ({n_split} cases)")
    checkpoint(OUT / "retry_limits.csv", list(rows[0]), rows)
    for r in rows:
        if r["M"] == 4:
            print(f"{r['code']:13} pB={r['p_b']} L_B={r['L_B']:5d} FER {100*r['fer_DF']:.2f}% (limit {100*r['fer_limit']:.2f}%)  "
                  f"ratio {r['ratio']:.3g}  ceiling {r['ceiling']:.3g}  limit {r['ratio_limit']:.3g}")


if __name__ == "__main__":
    main()
