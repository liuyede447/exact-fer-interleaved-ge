"""Exact frame error under two row mappings, plus independent simulation.

Run from the manuscript directory with Python, NumPy and SciPy.
"""
import csv
import json
import os
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hamming_burst"))
import run_experiment as base

DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
STATES = base.MASKS.astype(int)
PI = np.array([1 - base.PI, base.PI])
EMISSION = np.array([base.PG, base.PB])[STATES]
PATTERN = np.prod(np.where(base.MASKS[None, :, :], EMISSION[:, None, :],
                           1 - EMISSION[:, None, :]), axis=2)
Q = PATTERN[:, ~base.CWLOSS].sum(axis=1)
DEPTHS = [32, 64, 128, 256, 512, 1024]
LENGTHS = [16, 64, 256]
REPS = 32


def channel_matrix(length):
    if length is None:
        return np.tile(PI, (2, 1))
    a, b, _ = base.parameters(length)
    return np.array([[1 - a, a], [b, 1 - b]])


@lru_cache(maxsize=None)
def transfer(length, stride, frame_words):
    within = (np.tile(PI, (2, 1)) if stride == np.inf
              else np.linalg.matrix_power(channel_matrix(length), int(stride)))
    joint = within
    for _ in range(6):
        joint = np.kron(joint, within)
    # STATES lists the 7-bit states in little-endian order. Equal factors
    # make the Kronecker product identical under reversal of bit order.
    return Q[:, None] * np.linalg.matrix_power(joint * Q[None, :], frame_words - 1)


def frame_error(length, depth, frame_words, stride):
    gap = depth - (frame_words - 1) * stride if depth != np.inf else np.inf
    if gap < 1:
        raise ValueError("The frame must fit within the interleaving block.")
    between = (np.tile(PI, (2, 1)) if gap == np.inf
               else np.linalg.matrix_power(channel_matrix(length), int(gap)))
    bridge = PI[STATES[:, 0], None].copy() * np.ones((1, 128))
    for j in range(6):
        bridge *= between[STATES[None, :, j], STATES[:, None, j + 1]]
    return float(1 - np.sum(transfer(length, stride, frame_words) * bridge))


def brute_two_words(length, depth, stride):
    """Enumerate all 2^14 sampled state paths in physical time order."""
    states = np.array(list(product((0, 1), repeat=14)), dtype=np.uint8)
    p = channel_matrix(length)
    weight = PI[states[:, 0]]
    for j in range(13):
        gap = stride if j % 2 == 0 else depth - stride
        weight *= np.linalg.matrix_power(p, gap)[states[:, j], states[:, j+1]]
    left = states[:, ::2] @ base.WEIGHTS
    right = states[:, 1::2] @ base.WEIGHTS
    return float(1 - np.sum(weight * Q[left] * Q[right]))


def validate():
    base.validate()
    for length in LENGTHS:
        for depth, stride in [(2, 1), (9, 3), (32, 11)]:
            assert abs(frame_error(length, depth, 2, stride)
                       - brute_two_words(length, depth, stride)) < 2e-12
        for depth in DEPTHS:
            assert abs(frame_error(length, depth, 1, 1)
                       - base.theory(depth, length)[1]) < 2e-12
        for words in [8, 32, 64]:
            want = 1 - (1 - base.theory(1)[1]) ** words
            assert abs(frame_error(None, 2*words, words, 2) - want) < 2e-12
            assert abs(frame_error(length, np.inf, words, np.inf) - want) < 2e-12


def simulation():
    records = []
    base.NWORDS = 131072
    for length in LENGTHS:
        for seed in range(REPS):
            rng = np.random.default_rng(np.random.SeedSequence([20261117, length, seed]))
            errors = base.channel(rng, length)[0]
            for depth in DEPTHS:
                words = errors.reshape(-1, 7, depth).transpose(0, 2, 1)
                masks = words @ base.WEIGHTS
                failures = base.CWLOSS[masks]
                ber = float(base.BITLOSS[masks].mean()/4)
                for frame in [32, 64]:
                    if depth < frame:
                        continue
                    for name, packed in [
                        ("adjacent", failures.reshape(-1, frame)),
                        ("strided", failures.reshape(-1, frame, depth//frame).transpose(0, 2, 1)),
                    ]:
                        records.append(dict(L=length, D=depth, F=frame, mapping=name,
                            seed=seed, raw_ber=float(errors.mean()), ber=ber,
                            fer=float(packed.any(axis=-1).mean())))
    base.write_csv(DATA / "replicates.csv", records)
    return records


def summaries(records):
    groups = {}
    for row in records:
        key = tuple(row[k] for k in ("L", "D", "F", "mapping"))
        groups.setdefault(key, []).append(row)
    results = []
    for (length, depth, frame, mapping), rows in groups.items():
        stride = 1 if mapping == "adjacent" else depth//frame
        exact_fer = frame_error(length, depth, frame, stride)
        exact_ber, exact_cwer = base.theory(depth, length)
        approx = 1 - (1 - exact_cwer)**frame
        values = np.array([r["fer"] for r in rows])
        se = values.std(ddof=1)/np.sqrt(REPS)
        results.append(dict(L=length, D=depth, F=frame, mapping=mapping,
            exact_ber=exact_ber, exact_cwer=exact_cwer, exact_fer=exact_fer, indep_fer=approx,
            mc_ber=float(np.mean([r["ber"] for r in rows])), mc_fer=float(values.mean()),
            fer_ci95=float(t.ppf(.975, REPS-1)*se), z=float((values.mean()-exact_fer)/se)))
    base.write_csv(DATA / "validation.csv", results)
    return results


def design():
    rows = []
    for length in LENGTHS:
        for depth in range(32, 2049, 32):
            ber, cwer = base.theory(depth, length)
            rows.append(dict(L=length, D=depth, ber=ber, independent_fer=1-(1-cwer)**32,
                adjacent_fer=frame_error(length, depth, 32, 1),
                strided_fer=frame_error(length, depth, 32, depth//32), block_ms=.007*depth))
    base.write_csv(DATA/"depth_scan.csv", rows)
    aims = dict(ber_limit=.003, fer_limit=.10, time_ms=2)
    choices = []
    for length in LENGTHS:
        for metric in ["adjacent_fer", "strided_fer", "independent_fer"]:
            pool = [r for r in rows if r["L"]==length and r["ber"]<=aims["ber_limit"]
                    and r[metric]<=aims["fer_limit"]]
            best = pool[0] if pool else None
            choices.append(dict(L=length, model=metric, D=best["D"] if best else None,
                block_ms=best["block_ms"] if best else None,
                within_budget=bool(best and best["block_ms"]<=aims["time_ms"])))
    base.write_csv(DATA/"design.csv", choices)
    return aims, choices


if __name__ == "__main__":
    validate()
    results = summaries(simulation())
    aims, choices = design()
    meta = dict(seed_family=20261117, repeats=REPS, information_bits_per_condition=4*base.NWORDS*REPS,
                fresh_channel_bits=7*base.NWORDS*REPS*len(LENGTHS),
                validation_cases=len(results), max_standardized_residual=max(abs(r["z"]) for r in results),
                outside_pointwise_95=sum(abs(r["mc_fer"]-r["exact_fer"])>r["fer_ci95"] for r in results),
                bsc_ber=base.theory(1)[0],
                bsc_fer=1-(1-base.theory(1)[1])**32,
                adjacent_limit={L:frame_error(L,np.inf,32,1) for L in LENGTHS},
                independent_state_path_checks="passed", design_targets=aims, choices=choices)
    (DATA/"metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
