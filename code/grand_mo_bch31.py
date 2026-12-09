"""Exact Frame-Level GRAND-MO (Markov-ML) vs. Intra-Frame (D=F) & Deep Interleaving on BCH(31,21).

Key Algorithmic Trick (Zero Monte Carlo Noise!):
  BCH(31,21) has only r = n - k = 10 parity bits -> ONLY 2^10 = 1,024 syndromes!
  Using exact GE likelihood upper-bound A* / Best-First Search (or exact trellis-guided
  enumeration of all low-weight + burst patterns ordered by exact GE probability P(e)),
  the FIRST time every syndrome s in {0..1023} is hit in strictly decreasing order of P(e),
  we obtain the PROVABLY EXACT Markov-ML coset leader for every syndrome!
  Then exact frame-level FER at D=1 is computed via the 2x2 matrix product:
      1 - FER = pi @ M_ok @ (P @ M_ok)^{F-1} @ 1
  where M_ok = sum_{e in ML_leaders} T_e (exact 2x2 state-transition matrix of pattern e).
"""
from __future__ import annotations

import heapq
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import advanced_compute as ac
from poly_exact import fer_poly_stride

# BCH(31,21), t=2 generator polynomial:
# Primitive poly over GF(2^5): m_1(x) = x^5 + x^2 + 1 (0b100101)
# m_3(x) = x^5 + x^4 + x^3 + x^2 + 1 (0b111101)
# g(x) = m_1(x) * m_3(x) = x^10 + x^9 + x^8 + x^6 + x^5 + x^3 + 1 -> 0b11101101001
BCH31_21_G = int("11101101001", 2)  # degree 10


def verify_bch31_21():
    """Verify BCH(31,21) has minimum distance >= 5 (all weight <= 2 patterns have distinct nonzero syndromes)."""
    synds = set()
    # weight 0
    synds.add(0)
    # precompute single-bit syndromes
    bit_synd = []
    for i in range(31):
        e = 1 << i
        for pos in range(30, 9, -1):
            if (e >> pos) & 1:
                e ^= BCH31_21_G << (pos - 10)
        bit_synd.append(e)
    for i in range(31):
        assert bit_synd[i] not in synds
        synds.add(bit_synd[i])
    for i in range(31):
        for j in range(i + 1, 31):
            s = bit_synd[i] ^ bit_synd[j]
            assert s not in synds, f"Collision at ({i},{j})"
            synds.add(s)
    assert len(synds) == 1 + 31 + 31 * 30 // 2  # 497 distinct syndromes for w<=2
    return bit_synd


def backward_max_prob(n: int, P: np.ndarray, p_g: float, p_b: float) -> np.ndarray:
    """Exact upper bound B[j, s] = max_{e_{j+1}..e_n} P(e_{j+1}..e_n | S_j = s).
    Wait: for exact P(e) = sum_{s_1..s_n} pi_{s_1} prod P_{s_j,s_{j+1}} emit(e_j|s_j),
    an admissible upper bound for any partial prefix (v = row vector at step j after emitting e_j)
    is: for any remaining pattern e_{j+1}..e_n, its exact total prob is v @ R(e_{j+1}..e_n) @ 1.
    Since every entry of R(e_{j+1}..e_n) @ 1 is bounded by max_{e_{j+1}..e_n} (R @ 1)_s <= U[j, s],
    where U[n-1, s] = 1, and U[j-1, s] = max_{e in {0,1}} sum_{s'} P[s, s'] * emit(e|s') * U[j, s']!
    Wait: since sum_{s'} P[s,s'] emit(e|s') U[j,s'] is exact for the best single choice of e at step j
    (and upper bounds the max over sequences since max_e sum_{s'} >= sum_{s'} ... wait:
    actually max_{e_{j..n}} sum_{s_j} a(s_j) prod ... <= sum_{s_j} a(s_j) max_{e_{j..n}} P(e_{j..n}|S_j=s_j)!!).
    So computing U[j, s] = max_{e_{j+1}..e_n} P(e_{j+1}..e_n | S_j = s) is a STRICT ADMISSIBLE UPPER BOUND!
    Wait: for p_g < p_b <= 0.5, the all-zero suffix (e=0 everywhere) ALWAYS maximizes P(e_{j+1}..e_n | S_j = s)!!
    Let's verify that! Because 1 - p_g > p_g and 1 - p_b >= p_b (for p_b <= 0.5), flipping ANY bit from 1 to 0
    strictly (or weakly for p_b=0.5) increases EVERY path weight!
    Therefore, U[j, s] = P(0...0 | S_j = s) = ((P M_0)^{n-1-j} 1)_s is an EXACT, TIGHT ADMISSIBLE A* UPPER BOUND!!
    """
    M0 = np.diag([1.0 - p_g, 1.0 - p_b])
    PM0 = P @ M0
    U = np.ones((n, 2), dtype=np.float64)
    v = np.ones(2, dtype=np.float64)
    for j in range(n - 2, -1, -1):
        v = PM0 @ v
        U[j] = v
    return U


def exact_ml_leaders_astar(
    n: int, bit_synd: list[int], P: np.ndarray, pi_v: np.ndarray,
    p_g: float, p_b: float, max_pops: int = 400_000, verbose: bool = False
):
    """Provably exact best-first A* enumeration of error patterns in strictly decreasing order of P(e)!
    Stops as soon as all 2^r syndromes are filled (or max_pops reached).
    For every syndrome filled BEFORE termination, its leader is PROVABLY the exact global Markov-ML leader!
    """
    assert p_g <= 0.5 and p_b <= 0.5
    n_synd = 1 << 10  # 1024 for BCH(31,21)
    U = backward_max_prob(n, P, p_g, p_b)
    em0 = np.array([1.0 - p_g, 1.0 - p_b])
    em1 = np.array([p_g, p_b])
    P00, P01, P10, P11 = P[0, 0], P[0, 1], P[1, 0], P[1, 1]
    e00, e01 = em0[0], em0[1]
    e10, e11 = em1[0], em1[1]

    # Priority queue items: (-upper_bound, pos, v0, v1, pattern_int, synd)
    # pos = index of bit just emitted (0..n-1). Start with bit 0 = 0 or 1.
    heap = []
    # Bit 0 = 0
    v0, v1 = pi_v[0] * e00, pi_v[1] * e01
    ub = v0 * U[0, 0] + v1 * U[0, 1]
    heapq.heappush(heap, (-ub, 0, v0, v1, 0, 0))
    # Bit 0 = 1
    v0, v1 = pi_v[0] * e10, pi_v[1] * e11
    ub = v0 * U[0, 0] + v1 * U[0, 1]
    heapq.heappush(heap, (-ub, 0, v0, v1, 1, bit_synd[0]))

    leaders = {}  # synd -> (prob, pattern_int)
    pops = 0
    complete_hits = 0
    last_complete_prob = 1.0

    while heap and len(leaders) < n_synd and pops < max_pops:
        neg_ub, pos, v0, v1, pat, syn = heapq.heappop(heap)
        pops += 1
        if pos == n - 1:
            prob = v0 + v1
            complete_hits += 1
            last_complete_prob = prob
            if syn not in leaders:
                leaders[syn] = (prob, pat)
            continue
        nxt = pos + 1
        # Transition v @ P
        nv0 = v0 * P00 + v1 * P10
        nv1 = v0 * P01 + v1 * P11
        u0, u1 = U[nxt, 0], U[nxt, 1]
        # Branch e_nxt = 0
        w0, w1 = nv0 * e00, nv1 * e01
        heapq.heappush(heap, (-(w0 * u0 + w1 * u1), nxt, w0, w1, pat, syn))
        # Branch e_nxt = 1
        w0, w1 = nv0 * e10, nv1 * e11
        heapq.heappush(heap, (-(w0 * u0 + w1 * u1), nxt, w0, w1, pat | (1 << nxt), syn ^ bit_synd[nxt]))

    certified_exact = (len(leaders) == n_synd)
    if verbose:
        print(f"    A* finished: filled={len(leaders)}/{n_synd} certified={certified_exact} "
              f"pops={pops} complete_patterns={complete_hits} min_prob={last_complete_prob:.3e}")
    return leaders, certified_exact, pops, complete_hits


def pattern_matrix_2x2(n: int, pat: int, P: np.ndarray, p_g: float, p_b: float) -> np.ndarray:
    em0 = np.array([1.0 - p_g, 1.0 - p_b])
    em1 = np.array([p_g, p_b])
    b0 = pat & 1
    T = np.diag(em1 if b0 else em0)
    for j in range(1, n):
        bj = (pat >> j) & 1
        T = (T @ P) * (em1 if bj else em0)[None, :]
    return T


def eval_frame_from_patterns(n: int, F: int, patterns: list[int], P: np.ndarray, pi_v: np.ndarray, p_g: float, p_b: float):
    Mok = np.zeros((2, 2), dtype=np.float64)
    for pat in patterns:
        Mok += pattern_matrix_2x2(n, pat, P, p_g, p_b)
    cwer = 1.0 - float(pi_v @ Mok @ np.ones(2))
    # Exact frame survival: pi @ Mok @ (P @ Mok)^{F-1} @ 1
    succ = pi_v @ Mok
    for _ in range(F - 1):
        succ = succ @ P @ Mok
    fer = 1.0 - float(succ.sum())
    return cwer, fer, Mok


def main():
    bit_synd = verify_bch31_21()
    print("BCH(31,21) generator verified (t=2, 497 distinct weight<=2 syndromes).")
    n, F = 31, 6  # 126 information bits per frame!

    # Precompute all weight <= 2 patterns (497 patterns)
    bd_patterns = [0]
    for i in range(31):
        bd_patterns.append(1 << i)
    for i in range(31):
        for j in range(i + 1, 31):
            bd_patterns.append((1 << i) | (1 << j))

    for p_g, p_b in [(0.001, 0.30), (1e-5, 0.30), (1e-5, 0.50)]:
        print(f"\n================ BCH(31,21), F=6 (126 info bits) | p_G={p_g}, p_B={p_b}, p_bar=0.015 ================")
        for L_B in [16, 64, 256, 1024]:
            t0 = time.time()
            _, _, pi_b, _, _, P = ac.ge_params(L_B, p_g, p_b, ac.PBAR_BASE)
            pi_v = np.array([1.0 - pi_b, pi_b])
            leaders, cert, pops, hits = exact_ml_leaders_astar(
                n, bit_synd, P, pi_v, p_g, p_b, max_pops=1_200_000, verbose=False
            )
            ml_pats = [v[1] for v in leaders.values()]
            ml_cw, ml_fer, _ = eval_frame_from_patterns(n, F, ml_pats, P, pi_v, p_g, p_b)
            bd_cw, bd_fer, _ = eval_frame_from_patterns(n, F, bd_patterns, P, pi_v, p_g, p_b)
            # Exact polynomial FER for D=F=6, D=64, D=256, D=1024 (contiguous)
            fer_DF = fer_poly_stride(n, 2, F, F, 1, L_B, p_g=p_g, p_b=p_b)
            fer_64 = fer_poly_stride(n, 2, 64, F, 1, L_B, p_g=p_g, p_b=p_b)
            fer_256 = fer_poly_stride(n, 2, 256, F, 1, L_B, p_g=p_g, p_b=p_b)
            fer_1024 = fer_poly_stride(n, 2, 1024, F, 1, L_B, p_g=p_g, p_b=p_b)
            winner = "GRAND-MO(D=1)" if ml_fer < min(fer_DF, fer_64, fer_256, fer_1024) else (
                "BD(D=F=6)" if fer_DF <= min(fer_64, fer_256, fer_1024) else "BD(Deep)"
            )
            tag = "EXACT" if cert else f"part({len(leaders)}/1024)"
            print(f"L_B={L_B:4d} [{tag:5s}, {hits:6d} hits, {time.time()-t0:4.1f}s] | "
                  f"BD,D=1: {100*bd_fer:6.3f}% | ML(GRAND-MO),D=1: {100*ml_fer:6.3f}% (CW {100*ml_cw:.3f}%) | "
                  f"BD,D=F=6: {100*fer_DF:6.3f}% | D=64: {100*fer_64:6.3f}% | D=1024: {100*fer_1024:6.3f}%  --> {winner}",
                  flush=True)


if __name__ == "__main__":
    main()
