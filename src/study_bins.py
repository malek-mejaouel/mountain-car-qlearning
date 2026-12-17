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
BINS_LONG: list[int] = [20, 30, 40, 60]                    # 15 000 episodes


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


def reliable_success_episode(
    rewards: list[float],
    rate: float = 0.9,
    window: int = 100,
) -> int | None:
    """First episode at which >= `rate` of the last `window` episodes reached the flag.

    Success is read from the training reward: reward > -200 means the episode
    terminated before the 200-step limit. (An episode that reaches the flag on
    exactly step 200 also scores -200 and is counted as a failure; this edge
    case is rare and only makes the measure slightly conservative.)
    """
    success = np.asarray(rewards, dtype=float) > -200.0
    if len(success) < window:
        return None
    rolling = np.convolve(success, np.ones(window), mode="valid") / window
    hits = np.flatnonzero(rolling >= rate)
    return int(hits[0] + window - 1) if hits.size else None


def convergence_stats(train_df: pd.DataFrame, n_total: int) -> dict:
    """Both convergence measures for one tag's training CSV (one row per episode per seed).

    - threshold: first episode where the 100-ep moving average reaches -110
    - reliable:  first episode where >= 90% of the last 100 episodes succeeded
    Means are over the seeds that converged; the "x/n" counts say how many did.
    """
    thr: list[int] = []
    rel: list[int] = []
    for _, grp in train_df.groupby("seed"):
        r = grp.sort_values("episode")["reward"].tolist()
        if (ep := convergence_episode(r)) is not None:
            thr.append(ep)
        if (ep := reliable_success_episode(r)) is not None:
            rel.append(ep)
    mean = lambda xs: int(round(float(np.mean(xs)))) if xs else None
    return {
        "convergence_episode_mean": mean(thr),
        "convergence_seeds": f"{len(thr)}/{n_total}",
        "reliable_episode_mean": mean(rel),
        "reliable_episode_std": round(float(np.std(rel)), 0) if rel else None,
        "reliable_seeds": f"{len(rel)}/{n_total}",
    }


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

    n_total = len(eval_df)
    conv = {"convergence_episode_mean": None, "convergence_seeds": f"0/{n_total}",
            "reliable_episode_mean": None, "reliable_episode_std": None,
            "reliable_seeds": f"0/{n_total}"}
    if train_path.exists():
        train_df = pd.read_csv(train_path)
        conv = convergence_stats(train_df[train_df["tag"] == tag], n_total)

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
        **conv,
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
