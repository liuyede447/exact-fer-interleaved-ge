"""Exact FER for arbitrary (non-uniform) row sets, plus exhaustive search for the
optimal row assignment.  Reuses the GE parametrisation of advanced_compute.py.

Gap vector convention: rows r_0<...<r_{F-1}; within-column gaps d_i=r_i-r_{i-1};
wrap gap g = D-(r_{F-1}-r_0).  The FER depends only on (d_1..d_{F-1}, g).
"""
from __future__ import annotations

import itertools
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import advanced_compute as ac  # noqa: E402


def fer_general(n, t, gaps, g, L_B, p_g=ac.PG_BASE, p_b=ac.PB_BASE, p_bar=ac.PBAR_BASE):
    """Exact FER via the spectral-orbit expansion with non-uniform within-column gaps."""
    _, _, pi_b, lam, _, P = ac.ge_params(L_B, p_g, p_b, p_bar)
    h = ac.row_success_vec(n, t, p_g, p_b)
    pi_v = np.array([1.0 - pi_b, pi_b])
    one_v = np.ones(2)
    r_v = np.array([-pi_b, 1.0 - pi_b])
    l_v = np.array([-1.0, 1.0])
    Pd = {d: np.linalg.matrix_power(P, int(d)) for d in set(gaps)}

    def orbit(ns, nm, ne):
        nf = n - ns - nm - ne
        alpha = ac.outer_prod_vec([pi_v] * ns + [l_v] * (nm + ne) + [pi_v] * nf)
        w = h * ac.outer_prod_vec([r_v] * (ns + nm) + [one_v] * (ne + nf))
        # W = H K(d_1) H ... K(d_{F-1}) H ; apply from the right (last gap first)
        for d in reversed(gaps):
            w = h * ac.kron_matvec(Pd[d], w, n)
        return float(alpha @ w)

    total = orbit(0, 0, 0)
    lg = lam ** g
    for m in range(1, n):
        lm = lg ** m
        if abs(lm) < 1e-17:
            break
        for c in range(1, min(m, n - m) + 1):
            total += comb(m - 1, c - 1) * comb(n - m, c) * lm * orbit(c, m - c, c)
    return 1.0 - total


def compositions(total, parts):
    """All tuples of `parts` positive ints summing to `total`."""
    for cuts in itertools.combinations(range(1, total), parts - 1):
        prev, out = 0, []
        for c in cuts + (total,):
            out.append(c - prev)
            prev = c
        yield tuple(out)


def search(n, t, D, F, L_B, **kw):
    res = []
    for comp in compositions(D, F):
        gaps, g = list(comp[:-1]), comp[-1]
        res.append((fer_general(n, t, gaps, g, L_B, **kw), tuple(gaps), g))
    res.sort()
    return res


if __name__ == "__main__":
    # sanity: uniform stride must reproduce the published solver
    for (D, F, s, L) in [(32, 4, 1, 64), (32, 4, 8, 64), (64, 8, 3, 256)]:
        a = fer_general(7, 1, [s] * (F - 1), D - (F - 1) * s, L)
        b = ac.exact_fer_spectral_orbits(7, 1, D, F, s, L_B=L)
        print(f"check D={D} F={F} s={s} L={L}: {a:.12f} {b:.12f} diff={abs(a-b):.2e}")
    for (n, t, D, F, L) in [(7, 1, 16, 4, 64), (7, 1, 24, 4, 16), (7, 1, 12, 4, 256),
                            (7, 1, 20, 5, 8), (15, 1, 16, 4, 64), (15, 2, 16, 4, 64)]:
        res = search(n, t, D, F, L)
        best = res[0]
        contig = [r for r in res if all(x == 1 for x in r[1])][0]
        print(f"n={n} t={t} D={D} F={F} L_B={L}: #cfg={len(res)} best FER={best[0]:.5f} gaps={best[1]} g={best[2]} | "
              f"contiguous FER={contig[0]:.5f} rank={res.index(contig)+1} | worst={res[-1][0]:.5f} gaps={res[-1][1]} g={res[-1][2]}")
