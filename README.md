# MountainCar Q-Learning

Tabular Q-learning agent with state discretization for Gymnasium `MountainCar-v0`.
University ML project based on *"Modelling a Reinforcement Learning Agent for Mountain
Car Problem Using Q-Learning With Tabular Discretization"* (IEEE MysuruCon 2022).

## Requirements

Python 3.11+ and the packages in `requirements.txt`.

## Installation

```bash
python -m venv .venv
# Windows:    .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest tests/ -v
```

Expected: **26 tests pass** (Phases 2–6).

## Reproduce all results (run in order)

```bash
# 1. Verify environment facts + random baseline  (~5 s)
python -m src.explore_env --episodes 100 --seed 0

# 2. Quick sanity-check: 3 000-episode training + evaluation  (~30 s)
python -m src.run_quick

# 3. Baseline experiment: 5 seeds × 5 000 episodes  (~3–5 min)
python -m src.experiments --tag baseline --seeds 0 1 2 3 4

# 4. Hyperparameter study: one variable at a time  (~30–60 min)
python -m src.study_hyperparams

# 5. Discretization study: vary n_bins  (~30–60 min)
python -m src.study_bins

# 6. Generate all figures from the CSVs  (~5 min for heatmaps)
python -m src.plots

# 7. Final evaluation on held-out seeds 100–109  (~10 min)
#    (update BEST_CONFIG in src/final_eval.py first)
python -m src.final_eval
```

> **Seeds convention:** tune on seeds 0–4; report all final numbers on seeds 100–109.
> Never mix tuning and reporting seeds.

## Expected runtimes (seed 0, default Config, Python 3.13)

| Step | Approx. time |
|------|-------------|
| Single 5 000-ep training run | 20–40 s |
| Full baseline (5 seeds) | 2–4 min |
| Hyperparameter study (18 configs × 5 seeds) | 30–60 min |
| Discretization study (10 configs × 5 seeds) | 30–60 min |

## Repository structure

```
src/
  explore_env.py        Phase 1 — env facts + random baseline
  discretize.py         Phase 2 — Discretizer class
  agent.py              Phase 3–4 — QAgent (Q-table, epsilon-greedy, Bellman update)
  schedules.py          Phase 4 — logarithmic epsilon / alpha decay schedules
  train.py              Phase 4 — training loop
  evaluate.py           Phase 5 — greedy evaluation (no Q-table updates)
  config.py             Phase 6 — frozen Config dataclass
  pipeline.py           Phase 6 — build → train → evaluate
  experiments.py        Phase 7 — multi-seed runner with CSV persistence
  study_hyperparams.py  Phase 8 — one-variable-at-a-time grid search
  study_bins.py         Phase 9 — discretization resolution study (original contribution)
  plots.py              Phase 10 — all figures (learning curves, heatmaps, bar charts)
  final_eval.py         Phase 11a — final results on FINAL_SEEDS
  run_quick.py          Quick sanity-check script
tests/
  test_discretize.py    9 tests
  test_agent.py         6 tests
  test_update.py        5 tests
  test_evaluate.py      3 tests
  test_reproducibility.py  3 tests
results/                Generated CSVs and figures/
notebooks/              summary.ipynb — loads CSVs, no training
report/                 outline.md — 9-section report structure
slides/                 outline.md — 12-slide presentation outline
docs/                   defense_notes.md — per-phase defense Q&A
```

## Verifying a clean install

```bash
# In a fresh virtual environment:
pip install -r requirements.txt
python -m pytest tests/ -v          # 26 passed
python -m src.explore_env           # prints env facts + baseline
python -m src.run_quick             # trains 3 000 eps, evaluates
```
