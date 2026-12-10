"""Exact contiguous-row depth coefficients for rational GE parameters.

The four count axes carry integer numerators. Scale each emission, transition,
and boundary probability by a common denominator before applying the row
recursion. The denominator is then the same for each orbit and each coefficient.
"""
from fractions import Fraction
from itertools import product
from math import comb, lcm

from flint import ctx, fmpz_mat
import numpy as np


def channel(L_B, p_g, p_b, p_bar):
    L_B, p_g, p_b, p_bar = map(Fraction, (L_B, p_g, p_b, p_bar))
    pi = (p_bar - p_g) / (p_b - p_g)
    b = 1 / L_B
    a = pi * b / (1 - pi)
    return pi, a, b, 1 - a - b


def coefficients(n, t, F, L_B, p_g, p_b, p_bar):
    """Return integer coefficients, their common denominator, and exact lambda."""
    ctx.threads = 1
    pi, a, b, lam = channel(L_B, p_g, p_b, p_bar)
    pg, pb = map(Fraction, (p_g, p_b))
    emission_den = lcm(pg.denominator, pb.denominator)
    pg, pb = int(pg * emission_den), int(pb * emission_den)
    h = []
    for bad in range(n + 1):
        dist = [1] + [0] * t
        for p in [pb] * bad + [pg] * (n - bad):
            dist = [d * (emission_den - p) + (dist[j - 1] * p if j else 0)
                    for j, d in enumerate(dist)]
        h.append(sum(dist))

    step_den = lcm(a.denominator, b.denominator)
    gb, bg = int(a * step_den), int(b * step_den)
    gg, bb = step_den - gb, step_den - bg
    transfers = {N: fmpz_mat([
        [sum(comb(i, k) * comb(N - i, j - k) * bb**k * bg**(i - k)
             * gb**(j - k) * gg**(N - i - j + k)
             for k in range(max(0, j - (N - i)), min(i, j) + 1))
         for j in range(N + 1)] for i in range(N + 1)]) for N in range(1, n + 1)}

    boundary_den = pi.denominator
    good, bad = boundary_den - pi.numerator, pi.numerator
    stationary = (good, bad)
    left = (-boundary_den, boundary_den)
    right = (-bad, good)
    ones = (boundary_den, boundary_den)
    types = [(stationary, right), (left, right), (left, ones), (stationary, ones)]

    def orbit(Ns):
        start, end = [], []
        for N, ((s0, s1), (e0, e1)) in zip(Ns, types):
            start.append([comb(N, i) * s0**(N - i) * s1**i for i in range(N + 1)])
            end.append([e0**(N - i) * e1**i for i in range(N + 1)])
        weights, alpha, f = [], [], []
        for i, j, k, l in product(*(range(N + 1) for N in Ns)):
            H = h[i + j + k + l]
            weights.append(H)
            alpha.append(start[0][i] * start[1][j] * start[2][k] * start[3][l])
            f.append(H * end[0][i] * end[1][j] * end[2][k] * end[3][l])
        size = len(f)
        indices = np.arange(size).reshape(tuple(N + 1 for N in Ns))
        axes = [(N, np.moveaxis(indices, axis, 0).ravel().tolist())
                for axis, N in enumerate(Ns) if N]
        for _ in range(F - 1):
            for N, order in axes:
                rows = fmpz_mat(N + 1, size // (N + 1), [f[i] for i in order])
                for i, value in zip(order, (transfers[N] * rows).entries()):
                    f[i] = value
            f = [H * value for H, value in zip(weights, f)]
        return int(sum(a * v for a, v in zip(alpha, f)))

    A = [orbit((0, 0, 0, n))]
    for m in range(1, n):
        A.append(sum(comb(m - 1, c - 1) * comb(n - m, c) * orbit((c, m - c, c, n - m - c))
                     for c in range(1, min(m, n - m) + 1)))
    denominator = emission_den**(n * F) * step_den**(n * (F - 1)) * boundary_den**(2 * n)
    return A, denominator, lam
