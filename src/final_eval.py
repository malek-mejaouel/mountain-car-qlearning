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
from src.study_bins import convergence_episode

# ── Chosen config ─────────────────────────────────────────────────────────────
# TODO: replace with values chosen after reviewing Phase 8 & 9 results.
# Each value should be justified with a one-line comment referencing the study.
BEST_CONFIG = Config(
    alpha_min=0.1,    # baseline default; update after hyperparam study
    gamma=0.99,       # baseline default; update after hyperparam study
    eps_min=0.01,     # baseline default; update after hyperparam study
    decay=100.0,      # baseline default; update after hyperparam study
    n_bins=20,        # baseline default; update after bins study
    episodes=5000,
    seed=0,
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
    train_path = RESULTS_DIR / f"{tag}_train.csv"
    conv_eps: list[int] = []
    n_total = len(eval_df)
    if train_path.exists():
        train_df = pd.read_csv(train_path)
        train_df = train_df[train_df["tag"] == tag]
        for _, grp in train_df.groupby("seed"):
            ep = convergence_episode(grp.sort_values("episode")["reward"].tolist())
            if ep is not None:
                conv_eps.append(ep)
    return {
        "eval_mean": round(eval_df["eval_mean"].mean(), 2),
        "eval_std": round(eval_df["eval_mean"].std(), 2),
        "success_rate": round(eval_df["success_rate"].mean(), 3),
        "convergence_episode": int(round(sum(conv_eps) / len(conv_eps))) if conv_eps else None,
        "convergence_seeds": f"{len(conv_eps)}/{n_total}",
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
         best["convergence_episode"], best["convergence_seeds"], best["train_seconds_mean"]),
        ("Paper-like config",
         paper["eval_mean"], paper["eval_std"], paper["success_rate"],
         paper["convergence_episode"], paper["convergence_seeds"], paper["train_seconds_mean"]),
        ("Paper (single run)", -108, "—", "—", "—", "—", "—"),
    ]
    df = pd.DataFrame(rows, columns=[
        "Config", "Eval mean", "Eval std", "Success rate",
        "Convergence ep.", "Conv. seeds", "Train time (s)"
    ])
    print("\n" + df.to_string(index=False))

    md = df.to_markdown(index=False)
    out = RESULTS_DIR / "final_table.md"
    out.write_text(md, encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
