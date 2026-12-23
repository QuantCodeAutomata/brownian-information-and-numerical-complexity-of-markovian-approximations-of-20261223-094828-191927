# Brownian Information and Numerical Complexity of Markovian Approximations of the Volterra Square-Root Process

Akihiro Tanaka, arXiv:2612.37253v1 [q-fin.CP], 2026.

Numerical replication of the paper's statements about exponential-sum (Markovian)
regularisations of the Volterra square-root process. All data are synthetic
Brownian paths (`data/generate_synthetic.py`); no market data are used. The paper
reports no numerical experiments, so the results check theorems (signs, scalings,
bounds, thresholds) rather than published numbers. Findings and deviations are in
[`results/RESULTS.md`](results/RESULTS.md).

## Experiments

| Module | Content | Paper reference |
|---|---|---|
| `exp.exp1` | Brownian information of terminal and integrated variance | Theorem 2.1, Corollary 2.2, Theorem B.2 |
| `exp.exp2` | Strong error of the signed and positive-part Euler schemes | Theorem 5.3, Proposition 5.2, Lemma 5.1 |
| `exp.exp3` | Boundary-window phase transition of positive-part Euler | Theorem 2.3, Lemma 6.3, Corollary 6.5 |
| `exp.exp4` | Frozen-memory and conditional-mean CIR schemes | Theorems 6.6-6.11, Corollary 6.10 |
| `exp.exp5` | Signed Euler: negative moments, step counts, Wasserstein distance | Lemma 6.1, Corollary 6.2 |
| `exp.exp6` | Multilevel level variances and work bounds | Corollaries 2.4, 7.1, 7.3, Theorem 7.2 |
| `exp.exp7` | Terminal splitting stages and shrinking-strike variance puts | Theorem 6.12, Proposition 6.13, Section 6.6 |
| `exp.exp8` | Local CIR / squared-Bessel estimates | Lemmas 3.1, 3.2, A.1, A.2, Theorem A.3 |

## Setup and usage

Python 3.12. Run all commands from the repository root.

```bash
pip install -r requirements.txt
python -m pytest
python -m exp.exp1          # likewise exp2 ... exp8
python -m exp.exp1 --full   # large configuration of src/config.py
./reproduce.sh              # tests and all experiments
```

The experiments take about 8 hours in total on 4 CPUs in the default configuration (run times per
experiment are listed in `results/RESULTS.md`).

Each experiment writes aggregate tables (`.csv`), a summary (`.json`) and static
figures (`.png`) named `expN_*` to `results/`.

## Layout

- `src/config.py` – all parameters; `*_RUN` values are executed by default,
  `*_FULL` values with `--full`.
- `src/kernel.py` – positive exponential-sum kernels, resolvent data (Lemma 4.1).
- `src/schemes.py`, `src/cir.py`, `src/splitting.py` – Euler, CIR and splitting schemes.
- `src/coupling.py` – conditionally independent bridges and nested meshes.
- `src/transforms.py` – exact Laplace transforms (backward Riccati system) and inversion.
- `src/local_cir.py` – local CIR / squared-Bessel estimates.
- `data/generate_synthetic.py` – the Brownian increments that drive every simulated path.
- `exp/` – experiment scripts; `tests/` – pytest tests.
