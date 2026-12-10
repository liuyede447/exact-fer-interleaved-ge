# Exact frame error rate of block-interleaved codes over Gilbert–Elliott channels

Reproducibility materials for Yede Liu's manuscript, *Exact frame error rate of
block-interleaved codes over Gilbert–Elliott channels: polynomial-time evaluation
and consequences for interleaver design*.

- `code/` contains the solvers, experiments and table-generation scripts.
- `results/` contains computed results, including the 226 strict endpoint certificates,
  96 fixed-radius observations and 48 lower-error-rate designs. Version 1.1.0 adds
  three Markov baselines over 24 depth-selection designs and retry-limit checks
  over 90 settings.
- `figures/` contains the eight figure PDFs used in the revised manuscript.
- `image2.6/` contains the plotting scripts and fixed input data for Figures 1–5, 7 and 8.
- `nanobanana_figures/src/` supplies the plotting function used by `code/fig6_unified.py`.

Install dependencies with `python -m pip install -r code/requirements.txt`. See
[the experiment index](code/README.md) for commands and outputs. Run the numerical
sweeps sequentially. Existing certificate and sensitivity CSVs act as checkpoints.

To regenerate figures, run `python image2.6/mechanisms.py`,
`python image2.6/evidence.py` and `python image2.6/extensions.py`.
The table scripts and Figure 6 use the original manuscript-relative output layout.
Before using them, create those directories with
`python -c "from pathlib import Path; Path('manuscript/figs').mkdir(parents=True, exist_ok=True)"`.
Then run `python code/fig6_unified.py`.

See [CITATION.cff](CITATION.cff) for citation metadata and [LICENSE](LICENSE) for
the GNU Affero General Public License v3.0 only.
