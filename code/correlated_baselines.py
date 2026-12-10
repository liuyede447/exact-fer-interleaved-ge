"""Depth choice with approximations that keep part of the dependence between codewords.

The 24 base-channel designs of crosslayer_design.py (contiguous rows, D a multiple of F) are repeated with the
three interleaving models of Moltchanov, Kustarev and Kucheryavy, Computer Communications 118 (2018) 14-26,
numbered as in Section 4 of that paper:
  model 1  two-state chain over codeword outcomes, fitted to the joint law of two adjacent codewords;
  model 2  the same chain, with the lag-1 correlation of the codeword outcomes set to that of the bit errors;
  model 3  absorbing chain over the error count of successive codewords, fitted to the same joint law.
Adaptation: the bit-error process is the Gilbert-Elliott channel used here (their Section 2.1 allows a general
finite-state chain), the frame holds F <= D codewords instead of D, so each chain takes F - 1 steps after the
first codeword, and the joint counts of two codewords are normalised by the first count to give transitions.
The packet-level product of their Eq. (6) is not needed because the frame lies in one interleaver block.

Writes ../results/baseline_design.csv and resumes from it. One process, small memory:
    python correlated_baselines.py
"""
import csv
from pathlib import Path

from bounded_sweep import check_headroom, checkpoint, limit_process

job_handle = limit_process() if __name__ == "__main__" else None

import numpy as np  # noqa: E402

import advanced_compute as ac  # noqa: E402
from depth_poly import coeffs  # noqa: E402
from poly_exact import fer_poly  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
CODES = [("Hamming(7,4)", 7, 1, 32), ("BCH(15,11)", 15, 1, 12), ("BCH(15,7)", 15, 2, 18), ("Golay(23,12)", 23, 3, 11)]
PG, PB, PBAR = ac.PG_BASE, ac.PB_BASE, ac.PBAR_BASE
EMIT = np.array([PG, PB])


def channel(L_B):
    pi_b = (PBAR - PG) / (PB - PG)
    b = 1 / L_B
    return np.array([1 - pi_b, pi_b]), 1 - b - pi_b * b / (1 - pi_b)


def joint_counts(n, t, D, L_B):
    """J[i, j] = P(min(E_1, t+1) = i, min(E_2, t+1) = j) for the error counts of two adjacent rows."""
    pi, lam = channel(L_B)

    def power(h):
        return np.outer(np.ones(2), pi) + lam ** h * (np.eye(2) - np.outer(np.ones(2), pi))

    within, wrap = power(1), power(D - 1)
    f = np.zeros((2, t + 2, t + 2))
    f[:, 0, 0] = pi
    for j in range(n):
        if j:
            f = np.einsum("sij,sr->rij", f, wrap)
        ok, err = f * (1 - EMIT)[:, None, None], f * EMIT[:, None, None]
        ok[:, 1:] += err[:, :-1]
        ok[:, -1] += err[:, -1]
        f = np.einsum("sij,sr->rij", ok, within)
        ok, err = f * (1 - EMIT)[:, None, None], f * EMIT[:, None, None]
        ok[:, :, 1:] += err[:, :, :-1]
        ok[:, :, -1] += err[:, :, -1]
        f = ok
    return f.sum(0)


def estimates(n, t, F, D, L_B):
    """FER estimates (independence, model 1, model 2, model 3)."""
    c = ac.exact_cwer_dp(n, t, D, PG, PB, PBAR, L_B)
    J = joint_counts(n, t, D, L_B)
    h = J.sum(1)
    assert abs(h - J.sum(0)).max() < 1e-12 and abs(h[-1] - c) < 1e-12
    pi, lam = channel(L_B)
    stay = J[:-1, :-1].sum() / h[:-1].sum()             # P(codeword 2 decodes | codeword 1 decodes)
    bit_corr = lam * pi[0] * pi[1] * (PB - PG) ** 2 / (PBAR * (1 - PBAR))
    stay2 = (1 - c) + bit_corr * c
    Q = J[:-1, :-1] / h[:-1, None]
    return (1 - (1 - c) ** F, 1 - (1 - c) * stay ** (F - 1), 1 - (1 - c) * stay2 ** (F - 1),
            1 - float((h[:-1] @ np.linalg.matrix_power(Q, F - 1)).sum()))


NAMES = ("indep", "model1", "model2", "model3")


def main():
    with open(RESULTS / "crosslayer_design.csv", newline="") as fh:
        published = {(r["code"], int(r["L_B"]), int(r["D_max"])): r for r in csv.DictReader(fh)}
    out, rows = RESULTS / "baseline_design.csv", []
    if out.exists():
        with out.open(newline="") as fh:
            rows = [{k: v if k == "code" else int(v) if k in ("F", "L_B") or k.startswith("D_") else float(v)
                     for k, v in r.items()} for r in csv.DictReader(fh)]
    for name, n, t, F in CODES:
        for L in (64, 256, 1024):
            if any(r["code"] == name and r["L_B"] == L for r in rows):
                continue
            check_headroom()
            A, lam = coeffs(n, t, [1] * (F - 1), L)
            Ds = np.arange(F, 2049, F)
            exact = 1 - np.polyval(A[::-1], lam ** (Ds - F + 1.0))
            est = np.array([estimates(n, t, F, int(D), L) for D in Ds]).T
            for D in (int(Ds[0]), int(Ds[-1])):         # two-codeword marginal against the lumped algorithm
                pair = fer_poly(n, t, [1], D - 1, L)
                J = joint_counts(n, t, D, L)
                assert abs(1 - J[:-1, :-1].sum() - pair) < 1e-12
            for D_max in (256, 2048):
                k = Ds <= D_max
                e = int(np.argmin(exact[k]))
                ref = published[name, L, D_max]
                assert int(ref["D_exact"]) == Ds[e] and abs(float(ref["fer_exact"]) - exact[e]) < 1e-12
                row = dict(code=name, F=F, L_B=L, D_max=D_max, D_exact=int(Ds[e]), fer_exact=exact[e])
                for label, v in zip(NAMES, est):
                    i = int(np.argmin(v[k]))
                    ratio = v[k] / exact[k]
                    row |= {f"D_{label}": int(Ds[i]), f"fer_true_{label}": exact[i], f"penalty_{label}": exact[i] / exact[e],
                            f"ratio_min_{label}": ratio.min(), f"ratio_max_{label}": ratio.max()}
                assert row["D_indep"] == int(ref["D_indep"])
                rows.append(row)
            checkpoint(out, list(rows[0]), rows)
            print(name, L, "done", flush=True)
    wrong = {}
    for label in NAMES:
        wrong[label] = {(r["code"], r["L_B"], r["D_max"]) for r in rows if r[f"penalty_{label}"] > 1.01}
        print(f"{label}: higher FER in {len(wrong[label])} of {len(rows)}, max penalty {max(r[f'penalty_{label}'] for r in rows):.3f}, "
              f"estimate/exact {min(r[f'ratio_min_{label}'] for r in rows):.3f} to {max(r[f'ratio_max_{label}'] for r in rows):.3f}, "
              f"subset of indep: {wrong[label] <= wrong['indep']}")
        print("   ", sorted(wrong[label]))


if __name__ == "__main__":
    main()
