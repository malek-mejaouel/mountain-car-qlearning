"""Phase 11a: final evaluation on held-out FINAL_SEEDS (100–109).

Run AFTER reviewing Phase 8 and Phase 9 results:
    python -m src.final_eval

Update BEST_CONFIG with the values chosen after the hyperparameter and
discretization studies before running this script.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Config
from src.experiments import run_seeds, FINAL_SEEDS, RESULTS_DIR
from src.study_bins import convergence_stats

# ── Chosen config ─────────────────────────────────────────────────────────────
# Chosen after reviewing results/hyperparam_summary.csv and results/bins_summary.csv
# (tuning seeds 0-4). Each value is justified by the study that supports it.
BEST_CONFIG = Config(
    alpha_min=0.1,    # best of [0.008..0.3] in hyperparam study (-154.7); 0.008 too slow in 5k eps
    gamma=0.99,       # best; low gamma (0.55) can't value a reward ~100 steps away (-180.9)
    eps_min=0.01,     # best, but 0.001/0.1 within noise (+/-20 across seeds)
    decay=100.0,      # best; differences across decay values mostly within noise
    n_bins=30,        # bins study: best at 15k episodes (-128.5 +/- 6.6 vs -143.6 for 20 bins)
    episodes=15000,   # larger tables need more experience; 30 bins fails at 5k (-188.8)
    seed=0,           # overridden by FINAL_SEEDS 100-109
)

# Paper-like config — from Section III of the reference paper
PAPER_CONFIG = Config(
    alpha_min=0.008,
    gamma=0.99,
    eps_min=0.01,
    decay=100.0,
    n_bins=12,
    episodes=5000,
    seed=0,
)


def _load_summary(tag: str) -> dict:
    eval_df = pd.read_csv(RESULTS_DIR / f"{tag}_eval.csv")
    eval_df = eval_df[eval_df["tag"] == tag]
    n_total = len(eval_df)
    train_df = pd.read_csv(RESULTS_DIR / f"{tag}_train.csv")
    conv = convergence_stats(train_df[train_df["tag"] == tag], n_total)
    return {
        "eval_mean": round(eval_df["eval_mean"].mean(), 2),
        "eval_std": round(eval_df["eval_mean"].std(), 2),
        "success_rate": round(eval_df["success_rate"].mean(), 3),
        **conv,
        "train_seconds_mean": round(eval_df["train_seconds"].mean(), 1),
    }


def main() -> None:
    print("Running best config on FINAL_SEEDS (100–109) …")
    run_seeds(BEST_CONFIG, FINAL_SEEDS, "final")
    print("Running paper-like config on FINAL_SEEDS …")
    run_seeds(PAPER_CONFIG, FINAL_SEEDS, "paper_like")

    best = _load_summary("final")
    paper = _load_summary("paper_like")

    rows = [
        ("Our best config",
         best["eval_mean"], best["eval_std"], best["success_rate"],
         best["reliable_episode_mean"], best["reliable_seeds"],
         best["convergence_episode_mean"], best["convergence_seeds"], best["train_seconds_mean"]),
        ("Paper-like config",
         paper["eval_mean"], paper["eval_std"], paper["success_rate"],
         paper["reliable_episode_mean"], paper["reliable_seeds"],
         paper["convergence_episode_mean"], paper["convergence_seeds"], paper["train_seconds_mean"]),
        ("Paper (single run)", -108, "—", "—", "—", "—", "—", "—", "—"),
    ]
    df = pd.DataFrame(rows, columns=[
        "Config", "Eval mean", "Eval std", "Success rate",
        "90%-success ep.", "90% seeds", "-110 MA ep.", "-110 seeds", "Train time (s)"
    ])
    print("\n" + df.to_string(index=False))

    md = df.to_markdown(index=False)
    out = RESULTS_DIR / "final_table.md"
    out.write_text(md, encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
