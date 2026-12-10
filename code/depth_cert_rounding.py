"""Certify endpoint optimality using the true rational depth polynomial.

On each cell, the convex hull of the Bernstein coefficients of S' encloses
its values. Coefficients of one sign exclude an interior maximum of S.
Increasing coefficients give S'' > 0 in the cell's interior. If S' vanishes
at a cell boundary, the derivative signs on the two adjacent sides are checked
explicitly. Every operation is exact integer arithmetic.

Run `python depth_cert_rounding.py`. The strict CSV is separate from the old
double-precision results. A rerun continues from completed rows.
"""
import argparse
import csv
from fractions import Fraction
from math import comb, lcm
from pathlib import Path

from bounded_sweep import check_headroom, checkpoint, limit_process

RESULTS = Path(__file__).resolve().parent.parent / "results"
CODES = [("Hamming(7,4)", 7, 1, 32), ("BCH(15,11)", 15, 1, 12), ("BCH(15,7)", 15, 2, 18),
         ("BCH(15,5)", 15, 3, 18), ("Golay(23,12)", 23, 3, 11), ("BCH(31,21)", 31, 2, 6),
         ("BCH(31,16)", 31, 3, 6)]
LOW = [("1e-5", "0.3", "1e-3"), ("1e-6", "0.3", "1e-4")]
KEY = ("grid", "code", "n", "t", "F", "L_B", "p_g", "p_b", "p_bar")
FIELDS = (*KEY, "certified", "convex_cells", "cells", "max_subdivision")


def bernstein_derivative(A, lam):
    degree = len(A) - 2
    C = [comb(degree, j) for j in range(degree + 1)]
    scale = lcm(*C)
    terms = [(j + 1) * A[j + 1] * lam.numerator**j * lam.denominator**(degree - j) * (scale // C[j])
             for j in range(degree + 1)]
    return [sum(comb(k, j) * terms[j] for j in range(k + 1)) for k in range(degree + 1)]


def bisect(b):
    """de Casteljau at 1/2, with both halves scaled by the same power of 2."""
    degree = len(b) - 1
    left, right = [b[0] << degree], [b[-1] << degree]
    for i in range(1, degree + 1):
        b = [a + c for a, c in zip(b, b[1:])]
        left.append(b[0] << (degree - i))
        right.append(b[-1] << (degree - i))
    return left, right[::-1]


def certify(A, lam, max_depth=60):
    """Return pass status, convex-cell count, total cells and max split depth."""
    if lam < 0:
        raise ValueError("The endpoint test requires lambda >= 0")
    if lam == 0 or len(A) <= 1:
        return True, 0, 1, 0
    stack = [(bernstein_derivative(A, lam), 0)]
    convex = cells = deepest = previous_sign = 0
    while stack:
        b, depth = stack.pop()
        deepest = max(deepest, depth)
        if min(b) >= 0 or max(b) <= 0:
            pass
        elif all(a < c for a, c in zip(b, b[1:])):
            convex += 1
        elif depth == max_depth:
            return False, convex, cells, deepest
        else:
            left, right = bisect(b)
            stack.extend(((right, depth + 1), (left, depth + 1)))
            continue
        # The first/last nonzero coefficient determines the sign just inside each end.
        start = next((a for a in b if a), 0)
        end = next((a for a in reversed(b) if a), 0)
        if previous_sign > 0 and start < 0:
            return False, convex, cells, deepest
        previous_sign = (end > 0) - (end < 0)
        cells += 1
    return True, convex, cells, deepest


def jobs():
    for code in CODES:
        for length in (8, 16, 64, 256, 1024, 4096):
            for pg, pb in [("1e-3", "0.3"), ("1e-5", "0.5"), ("0", "1")]:
                yield ("table", *code, length, pg, pb, "0.015")
    by_name = {c[0]: c for c in CODES}
    with (RESULTS / "depth_coeffs.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            code = by_name[row["code"]]
            assert int(row["F"]) == code[3]
            yield ("figure", *code, row["L_B"], "1e-3", "0.3", "0.015")
    for name in ("Hamming(7,4)", "BCH(15,11)", "BCH(15,7)", "Golay(23,12)"):
        for length in (64, 256, 1024):
            for ch in LOW:
                yield ("low", *by_name[name], length, *ch)


def main():
    from depth_coeffs_rational import coefficients

    out = RESULTS / "depth_cert_strict.csv"
    rows = []
    if out.exists():
        with out.open(newline="") as fh:
            rows.extend(csv.DictReader(fh))
    done = {tuple(row[k] for k in KEY) for row in rows}
    # Integer-valued lengths can appear as both "16" and "16.0" in the input files.
    cache = {(*(row[k] for k in KEY[1:5]), *map(Fraction, (row[k] for k in KEY[5:]))):
             tuple(row[k] for k in FIELDS[len(KEY):]) for row in rows}
    for job in jobs():
        key = tuple(map(str, job))
        if key in done:
            continue
        check_headroom()
        _, _, n, t, F, length, pg, pb, pbar = job
        inputs = (*key[1:5], *map(Fraction, (length, pg, pb, pbar)))
        if inputs not in cache:
            A, _, lam = coefficients(n, t, F, length, pg, pb, pbar)
            cache[inputs] = certify(A, lam)
        result = cache[inputs]
        rows.append(dict(zip(FIELDS, (*key, *result))))
        checkpoint(out, FIELDS, rows)
        print(f"{len(rows)} {job[0]} {job[1]} L_B={length} p_G={pg} p_B={pb}: {result[0]}", flush=True)
    for grid in ("table", "figure", "low"):
        settings = [r for r in rows if r["grid"] == grid]
        print(f"{grid}: certified {sum(str(r['certified']) == 'True' for r in settings)}/{len(settings)}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    job_handle = limit_process()
    main()
