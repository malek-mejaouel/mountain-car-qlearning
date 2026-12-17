"""Phase 9: discretization study — vary n_bins (original contribution).

Run:
    python -m src.study_bins
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config
from src.experiments import run_seeds, TUNING_SEEDS, RESULTS_DIR

BINS_SHORT: list[int] = [8, 10, 15, 20, 30, 40, 60]   # 5 000 episodes each
BINS_LONG: list[int] = [30, 40, 60]                    # 15 000 episodes


def _tag(n_bins: int, long: bool = False) -> str:
    return f"bins_{n_bins}_long" if long else f"bins_{n_bins}"


def convergence_episode(
    rewards: list[float],
    threshold: float = -110.0,
    window: int = 100,
) -> int | None:
    """First episode where the 100-ep moving average reaches `threshold`."""
    for i in range(window - 1, len(rewards)):
        if float(np.mean(rewards[i - window + 1 : i + 1])) >= threshold:
            return i
    return None


def run_all() -> None:
    for n in BINS_SHORT:
        run_seeds(Config(n_bins=n), TUNING_SEEDS, _tag(n))
    for n in BINS_LONG:
        run_seeds(Config(n_bins=n, episodes=15_000), TUNING_SEEDS, _tag(n, long=True))


def _add_row(rows: list[dict], n_bins: int, long: bool) -> None:
    tag = _tag(n_bins, long)
    eval_path = RESULTS_DIR / f"{tag}_eval.csv"
    train_path = RESULTS_DIR / f"{tag}_train.csv"
    if not eval_path.exists():
        return

    eval_df = pd.read_csv(eval_path)
    eval_df = eval_df[eval_df["tag"] == tag]

    conv_eps: list[int] = []
    n_total = len(eval_df)
    if train_path.exists():
        train_df = pd.read_csv(train_path)
        train_df = train_df[train_df["tag"] == tag]
        for _, grp in train_df.groupby("seed"):
            ep = convergence_episode(grp.sort_values("episode")["reward"].tolist())
            if ep is not None:
                conv_eps.append(ep)

    rows.append({
        "tag": tag,
        "n_bins": n_bins,
        "episodes": 15_000 if long else 5_000,
        "table_size": n_bins * n_bins * 3,
        "eval_mean": round(eval_df["eval_mean"].mean(), 2),
        "eval_std": round(eval_df["eval_mean"].std(), 2),
        "success_rate": round(eval_df["success_rate"].mean(), 3),
        "visited_fraction_mean": round(eval_df["visited_fraction"].mean(), 3),
        "train_seconds_mean": round(eval_df["train_seconds"].mean(), 1),
        "convergence_episode_mean": round(float(np.mean(conv_eps)), 0) if conv_eps else None,
        "convergence_seeds": f"{len(conv_eps)}/{n_total}",
    })


def build_summary() -> pd.DataFrame:
    rows: list[dict] = []
    for n in BINS_SHORT:
        _add_row(rows, n, long=False)
    for n in BINS_LONG:
        _add_row(rows, n, long=True)
    return pd.DataFrame(rows)


def main() -> None:
    run_all()
    summary = build_summary()
    out = RESULTS_DIR / "bins_summary.csv"
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
