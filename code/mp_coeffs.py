"""MPFR evaluation of exact depth coefficients and single-codeword FER."""

from fractions import Fraction

import gmpy2
from gmpy2 import mpfr

from depth_coeffs_rational import channel

BITS = 200
gmpy2.get_context().precision = BITS


def mp(x):
    """Correctly rounded value of an exact rational, decimal string, int or float."""
    x = Fraction(x)
    return mpfr(gmpy2.mpq(x.numerator, x.denominator))


def cwer(n, t, D, L_B, p_g, p_b, p_bar):
    """Codeword error rate at depth D: forward recursion that accumulates the failing mass directly."""
    pi, _, _, lam = channel(L_B, p_g, p_b, p_bar)
    x = mp(lam) ** D
    piv = (mp(1 - pi), mp(pi))
    Q = [[piv[j] + x * ((1 if i == j else 0) - piv[j]) for j in (0, 1)] for i in (0, 1)]
    em = (mp(p_g), mp(p_b)); ok = (mp(1 - Fraction(p_g)), mp(1 - Fraction(p_b)))
    s = [[piv[j]] + [mpfr(0)] * t for j in (0, 1)]
    lost = mpfr(0)
    for pos in range(n):
        if pos:
            s = [[s[0][c] * Q[0][j] + s[1][c] * Q[1][j] for c in range(t + 1)] for j in (0, 1)]
        lost += s[0][t] * em[0] + s[1][t] * em[1]
        s = [[s[j][c] * ok[j] + (s[j][c - 1] * em[j] if c else 0) for c in range(t + 1)] for j in (0, 1)]
    return lost


def fer_at(A, lam, D, F):
    x = mp(lam) ** (D - F + 1)
    v = mpfr(0)
    for c in reversed(A):
        v = v * x + c
    return 1 - v
