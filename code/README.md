# Exact frame error rate of block-interleaved codes over Gilbert–Elliott channels: code

This folder reproduces every number, table and figure of the manuscript
"Exact frame error rate of block-interleaved codes over Gilbert–Elliott channels:
polynomial-time evaluation and consequences for interleaver design" (Y. Liu).

## Requirements

Python 3.10 or later with NumPy, SciPy and Matplotlib (tested with Python 3.13.5,
NumPy 2.1.3, SciPy 1.15.3, Matplotlib 3.10.0); PyMuPDF is optional and only used to
preview figures. `pip install -r requirements.txt`.

All scripts are plain Python, run from this folder, and write their results to
`../results`. Importing `advanced_compute.py` creates two empty helper folders,
`data/` and `results/`, next to it; they can be ignored.

## Core solvers

| File | Content |
|---|---|
| `advanced_compute.py`, `compute.py`, `run_experiment.py` | channel parameters, bounded-distance success probabilities, exact codeword error rate |
| `poly_exact.py` | the lumped algorithm (Theorem "Lumped evaluation") (`fer_poly`, `fer_poly_stride`) |
| `direct_fer.py` | complement-free form (Section 3.3) |
| `kappa_full.py` | error indicator κ for both forms |
| `chrono_dp.py` | independent chronological recursion with 2(t+1)^F states |
| `depth_poly.py`, `depth_cert.py`, `depth_cert_exact.py`, `depth_cert_rounding.py` | depth polynomial, root isolation for rounded coefficients, and a strict exact-integer endpoint certificate (Section 5) |
| `state_kernel.py`, `kernel_checks.py` | state-conditioned kernel (Section 7) and two independent evaluations used to check it |
| `general_rows.py`, `noint.py` | arbitrary row sets; no interleaving (D = 1) |

## Experiments behind the manuscript

| Manuscript item | Script | Output in `../results` |
|---|---|---|
| Table 1 (accuracy) | `hp_reference.py` (50-digit reference) | `hp_reference.csv` |
| Section 3.4 cross-checks | `crosscheck_fast.py`, `crosscheck.py`, `mc_check.py` (Monte Carlo) | `crosscheck_fast.out`, `mc_check.csv` |
| Fig. 3 (running time) | `runtime.py`, `n_scaling.py` | `runtime.csv`, `n_scaling.csv` |
| Fig. 4 (independence approximation) | `fig_data.py indep`, `indep_gap.py` | `indep_grid.csv` |
| Fig. 5, Table 2 (depth, endpoint test) | `fig_data.py depth`, `depth_table.py`, `depth_cert_exact.py`, `depth_cert_rounding.py` | `depth_coeffs.csv`, `depth_cert_exact.csv`, `depth_cert_strict.csv` |
| Fig. 6 (depth selection) | `crosslayer_design.py` | `crosslayer_design.csv` |
| Table 3, Table S7 (Markov approximations of Moltchanov et al. 2018) | `correlated_baselines.py` | `baseline_design.csv` |
| Proposition 4 (numerical checks), Table S8 | `retry_theory_checks.py` | `retry_limits.csv` |
| Fig. 7, Table 4 (retry limit) | `harq_exact.py` (`--fine-depths` for the finer depth grid), `mc_arq.py` | `harq_exact.csv`, `harq_exact_finegrid.csv`, `harq_points.csv`, `harq_frontier.csv`, `mc_arq.csv` |
| Tables 5–6 (row assignment) | `row_exhaustive_table.py`, `row_local_search.py`, `row_search2.py` | `row_exhaustive_table.csv`, `row_local_search.out`, `row_search2.out` |
| Fig. 8 (list decoder) | `grand_pb_sweep.py`, `grand_pb_sweep.py "BCH(63,45)"`, `grand_solid.py` (uses `grand_mo.py`), `grand_bounds.py` (two-sided bounds for the ideal decoder), `grand_verdicts.py` | `grand_pb_sweep.csv`, `grand_pb_sweep_63.csv`, `grand_bounds.csv`, `grand_bounds_solid.csv`, `grand_verdicts.csv`, `grand_solid_results.csv` |

`make_tables.py`, `make_table_arq.py` and `grand_verdicts.py` write the LaTeX table bodies;
Figs. 1–5, 7 and 8 are drawn by `mechanisms.py`, `evidence.py` and `extensions.py` in `../image2.6`, from copies of the files above in `../image2.6/data`. Fig. 6 is drawn by `fig6_unified.py`, which runs the plotting function in `../nanobanana_figures/src` with the colours of the other figures. `make_figs.py` and `make_fig_arq.py` draw an earlier version of the figures into `../results/figs_previous`.

Typical running times on one CPU core: most scripts take seconds to minutes;
`row_local_search.py`, `grand_mo.py` and `grand_solid.py` take hours.

## Resumable checks

Run the two commands sequentially from this folder:

```
python sensitivity.py t
python depth_cert_rounding.py
```

The first writes `t_effect.csv` for 24 settings at four depths each. The second uses FLINT integer matrix arithmetic for the depth coefficients and exact Bernstein subdivision to certify the endpoint property. It writes `depth_cert_strict.csv`. The previous `depth_cert_rounding.csv` is the double-precision result retained for reference. The optional command `python sensitivity.py low` completes missing low-error settings in `lowerr_design.csv`.

Both sweeps save each completed setting atomically, use one CPU thread, and can be rerun against the same CSV to continue. On Windows they run below normal priority inside a one-process job with a 192 MiB commit limit. They pause before the next setting if available RAM falls below 768 MiB (exit status 75).

## Quick check

```
python -c "import poly_exact as p; print(p.fer_poly_stride(7, 1, 32, 32, 1, 1024))"
```
prints `0.0536619...`, the exact FER of Hamming(7,4) with F = 32, D = 32 and L_B = 1024
quoted in the manuscript (5.37%).
