# Guide for coding agents and contributors

Implements numerical checks of A. Tanaka, "Brownian Information and Numerical
Complexity of Markovian Approximations of the Volterra Square-Root Process"
(arXiv:2612.37253v1). Synthetic data only; no API keys are needed.

## Layout
- `src/` flat library modules; parameters only in `src/config.py`.
- `exp/exp1.py` ... `exp/exp8.py` experiment scripts calling `src/`.
- `tests/` all pytest tests.
- `results/` aggregate tables, summaries, static `.png` figures and `RESULTS.md`.
- `data/generate_synthetic.py` Brownian increments driving every simulated path; the
  exact CIR transitions are part of the schemes in `src/`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (equivalently `python -m pytest -m "not market_data"`)
- Experiments: `python -m exp.expN`; large configuration: `python -m exp.expN --full`

## Conventions
- Run everything from the repository root; do not modify `sys.path`.
- Brownian increments are drawn only through `data/generate_synthetic.py`.
- Keep per-process memory below 4 GiB: simulate in chunks and keep running sums.
- Never store simulated paths or other series in `results/`.
- Rerunning an experiment overwrites its files in `results/`; the numbers and
  verdicts in `results/RESULTS.md` must then be checked and updated by hand.
