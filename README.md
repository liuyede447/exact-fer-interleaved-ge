# Exact frame error rate of block-interleaved codes over Gilbert–Elliott channels

Code and computed results for the manuscript

> Y. Liu, "Exact frame error rate of block-interleaved codes over Gilbert–Elliott channels:
> polynomial-time evaluation and consequences for interleaver design", submitted to
> *Physical Communication*.

The scripts compute the exact probability that all F bounded-distance-decoded codewords of
a frame decode when they occupy rows of a D × n block interleaver over a two-state
Gilbert–Elliott channel. They reproduce every number, table and data figure of the
manuscript.

## Layout

```
code/      solvers, experiment scripts, table and figure scripts
results/   CSV files and logs written by the experiment scripts
figures/   Figs. 3–7 of the manuscript, drawn by code/make_figs.py from results/
LICENSE    GNU AGPL v3
```

## Requirements

Python 3.10 or later with NumPy, SciPy and Matplotlib (tested with Python 3.13.5,
NumPy 2.1.3, SciPy 1.15.3, Matplotlib 3.10.0):

```
pip install -r code/requirements.txt
```

Run every script from inside `code/`. Experiment scripts write to `../results`.
Importing `advanced_compute.py` creates two empty helper folders, `code/data/` and
`code/results/`; they can be ignored.

## Core solvers

| File | Content |
|---|---|
| `advanced_compute.py`, `compute.py`, `run_experiment.py` | channel parameters, bounded-distance success probabilities, exact codeword error rate |
| `poly_exact.py` | the lumped algorithm (`fer_poly`, `fer_poly_stride`), O(F n^7) time, independent of D |
| `direct_fer.py` | subtraction-free form (Section 3.3) |
| `kappa_full.py` | magnitude bound for both forms |
| `chrono_dp.py` | independent chronological recursion with 2(t+1)^F states, used as a reference |
| `depth_poly.py`, `depth_cert.py` | depth polynomial and endpoint test (Section 5) |
| `general_rows.py`, `noint.py` | arbitrary row sets; no interleaving (D = 1) |

## Manuscript items

| Manuscript item | Script | Output in `results/` |
|---|---|---|
| Table 1 (accuracy) | `stress_test.py`, `kappa_full.py`, `direct_fer.py` | `stress_test.out` |
| Section 3.4 cross-checks | `crosscheck_fast.py`, `crosscheck.py` | `crosscheck_fast.out` |
| Fig. 3 (running time) | `runtime.py` | `runtime.csv` |
| Fig. 4 (independence approximation) | `fig_data.py indep`, `indep_gap.py` | `indep_grid.csv` |
| Fig. 5, Table 2 (depth, endpoint test) | `fig_data.py depth`, `depth_table.py`, `depth_cert.py` | `depth_coeffs.csv` |
| Fig. 6 (depth selection) | `crosslayer_design.py` | `crosslayer_design.csv` |
| Tables 3–4 (row assignment) | `row_exhaustive_table.py`, `row_local_search.py`, `row_search2.py` | `row_exhaustive_table.csv`, `row_local_search.out`, `row_search2.out` |
| Fig. 7 (list decoder) | `grand_mo.py`, `grand_mo_bch31.py`, `grand_solid.py` | `grand_mo_results.csv`, `grand_solid_results.csv` |

`make_figs.py` redraws Figs. 3–7 into `figures/` and `make_tables.py` writes the LaTeX
table bodies into `tables/`, both from the files in `results/` and in a few seconds.
Figs. 1–2 of the manuscript are schematic drawings and are not part of this release.

Most experiment scripts finish in seconds to minutes on one CPU core;
`row_local_search.py`, `grand_mo.py` and `grand_solid.py` take hours.

## Quick check

```
cd code
python -c "import poly_exact as p; print(p.fer_poly_stride(7, 1, 32, 32, 1, 1024))"
```

prints `0.0536619...`, the exact FER of Hamming(7,4) with F = 32, D = 32 and mean bad-state
sojourn L_B = 1024 quoted in the manuscript (5.37%).

## Citation

Cite the manuscript and the archived release; the DOI is shown on the Zenodo badge of the
release and in `CITATION.cff`.

## License

GNU Affero General Public License v3.0 only (`AGPL-3.0-only`).
