# Eventual Samplewise Monotonicity of Optimal Ridge Regression

Reproduce Figures 1–5, Tables 1–2 and the comparisons in Section 5.
Use Python 3.12, NumPy and a TeX installation with `pdflatex` and `pgfplots`.
Run from this directory:

```sh
python -m pip install numpy==2.3.5
python reproduce.py
```

The default command uses the two CSV files in `data/` and writes to `output/`:

- `figures.pdf`: Figures 1–5, one per page.
- `table1.csv` and `table2.csv`: model settings and sufficient sample sizes.
  Table 2 uses population parameters, not simulated risks.
- `comparisons.csv`: the 2,976 comparisons in Section 5.
- `replay_summary.csv`: the three pairs in Appendix D.4 for all four methods.
  Each `*_gap` is the gain recomputed by SVD at the original penalties.
  Each `*_change` is the retuned gain minus that gain, in units of 10⁻¹⁰.

To regenerate results from the seeds in `study.py`, choose one command:

```sh
python reproduce.py --replay     # Recompute the three pairs in Appendix D.4 and retune
python reproduce.py --simulate   # Rerun all six models and the three checks
```

The full run uses 5,000 tuning designs per sample size and 50,000 independent
evaluation paths per model. It is computationally intensive. Both commands
write to `output/` without changing the supplied data. Floating-point differences
across platforms can affect the selected penalties and small retuning changes.

The estimates cover the full simulation grid. Some plot inputs also retain
dropout rows for n < 5. At any fixed, finite positive dropout penalty, the
conditional risk and the paired difference have infinite second moments
for n ≤ 4 and infinite means at n = 2 (Proposition D.1). Do not interpret
the dropout standard errors or lower bounds for n < 5. The figures omit
these dropout results, and
`comparisons.csv` uses the common ranges in Table 1. The nominal lower
bounds use the full family size within each model and apply to the selected
penalties, not the oracle minima.
