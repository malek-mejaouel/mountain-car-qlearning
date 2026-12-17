"""Phase 10: generate all figures from results/ CSVs.

Run:
    python -m src.plots
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
THRESHOLD = -110.0
FLOOR = -200.0


def _ensure() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _smooth(values: list[float], window: int = 100) -> np.ndarray:
    arr = np.array(values, dtype=float)
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def _load_smoothed(tag: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = RESULTS_DIR / f"{tag}_train.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["tag"] == tag]
    pivot = df.pivot_table(index="episode", columns="seed", values="reward", aggfunc="mean")
    smoothed = pivot.apply(lambda col: pd.Series(_smooth(col.dropna().tolist())), axis=0)
    return smoothed.mean(axis=1).values, smoothed.std(axis=1).values


def learning_curve(tags: str | list[str], filename: str | None = None) -> None:
    """Mean ± 1 std learning curve, 100-ep moving average."""
    _ensure()
    if isinstance(tags, str):
        tags = [tags]
    fig, ax = plt.subplots(figsize=(10, 5))
    for tag in tags:
        result = _load_smoothed(tag)
        if result is None:
            continue
        mean, std = result
        ep = np.arange(len(mean))
        ax.plot(ep, mean, label=tag)
        ax.fill_between(ep, mean - std, mean + std, alpha=0.2)
    ax.axhline(THRESHOLD, color="green", linestyle="--", linewidth=1, label="Threshold (−110)")
    ax.axhline(FLOOR, color="red", linestyle=":", linewidth=1, label="Floor (−200)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (100-ep MA)")
    ax.set_title("Learning curve" + (f": {tags[0]}" if len(tags) == 1 else "s"))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    out = FIGURES_DIR / (filename or f"{'_'.join(tags)}_curve.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def compare_curves(
    tags: list[str], labels: list[str], title: str, filename: str
) -> None:
    """Several smoothed learning curves on the same axes."""
    _ensure()
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(tags), 1)))
    for tag, label, color in zip(tags, labels, colors):
        result = _load_smoothed(tag)
        if result is None:
            continue
        mean, std = result
        ep = np.arange(len(mean))
        ax.plot(ep, mean, label=label, color=color)
        ax.fill_between(ep, mean - std, mean + std, alpha=0.15, color=color)
    ax.axhline(THRESHOLD, color="green", linestyle="--", linewidth=1, label="−110 threshold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (100-ep MA)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def hyperparam_bars() -> None:
    """Bar charts of eval mean ± std and success rate for each hyperparameter."""
    _ensure()
    path = RESULTS_DIR / "hyperparam_summary.csv"
    if not path.exists():
        print("hyperparam_summary.csv not found — run study_hyperparams first.")
        return
    df = pd.read_csv(path)
    for param in df["parameter"].unique():
        sub = df[df["parameter"] == param].copy()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        x = np.arange(len(sub))
        ax1.bar(x, sub["eval_mean_mean"], yerr=sub["eval_mean_std"],
                capsize=4, color="steelblue")
        ax1.axhline(THRESHOLD, color="green", linestyle="--", linewidth=1,
                    label="Threshold")
        ax1.set_xticks(x); ax1.set_xticklabels(sub["value"].astype(str))
        ax1.set_xlabel(param); ax1.set_ylabel("Eval mean reward")
        ax1.set_title(f"{param}: reward")
        ax2.bar(x, sub["success_rate_mean"], yerr=sub["success_rate_std"],
                capsize=4, color="coral")
        ax2.set_xticks(x); ax2.set_xticklabels(sub["value"].astype(str))
        ax2.set_xlabel(param); ax2.set_ylabel("Success rate"); ax2.set_ylim(0, 1)
        ax2.set_title(f"{param}: success rate")
        fig.suptitle(f"Effect of {param} (5 seeds, 5 000 episodes)")
        out = FIGURES_DIR / f"hyperparam_{param}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")


def bins_tradeoff() -> None:
    """Score vs n_bins and training cost vs n_bins — two panels."""
    _ensure()
    path = RESULTS_DIR / "bins_summary.csv"
    if not path.exists():
        print("bins_summary.csv not found — run study_bins first.")
        return
    df = pd.read_csv(path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for label, sub in df.groupby("episodes"):
        ax1.errorbar(sub["n_bins"], sub["eval_mean"], yerr=sub["eval_std"],
                     marker="o", capsize=4, label=f"{int(label)} eps")
    ax1.axhline(THRESHOLD, color="green", linestyle="--", linewidth=1,
                label="Threshold (−110)")
    ax1.set_xlabel("n_bins"); ax1.set_ylabel("Eval mean reward")
    ax1.set_title("Score vs discretization resolution")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2b = ax2.twinx()
    ax2.plot(df["n_bins"], df["train_seconds_mean"], "o-", color="steelblue",
             label="Train time (s)")
    ax2b.plot(df["n_bins"], df["table_size"], "s--", color="coral",
              label="Table entries")
    ax2.set_xlabel("n_bins")
    ax2.set_ylabel("Training time (s)", color="steelblue")
    ax2b.set_ylabel("Q-table entries", color="coral")
    ax2.set_title("Cost vs discretization resolution")
    lines = ax2.get_lines() + ax2b.get_lines()
    ax2.legend(lines, [l.get_label() for l in lines])
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out = FIGURES_DIR / "bins_tradeoff.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def policy_heatmap(config=None) -> None:
    """Train the agent (config or Config()), plot greedy action and max-Q."""
    _ensure()
    import gymnasium as gym
    from src.config import Config
    from src.discretize import Discretizer
    from src.agent import QAgent
    from src.train import train as _train

    cfg = config or Config()
    env = gym.make("MountainCar-v0")
    disc = Discretizer(env.observation_space.low, env.observation_space.high, cfg.n_bins)
    agent = QAgent(disc, seed=cfg.seed)
    _train(env, agent, disc, cfg.episodes, cfg.alpha_min, cfg.gamma,
           cfg.eps_min, cfg.decay, seed=cfg.seed)
    env.close()

    centers = disc.bin_centers()
    action_grid = np.array([[agent.greedy_action((i, j)) for j in range(cfg.n_bins)]
                             for i in range(cfg.n_bins)])
    maxq_grid = np.array([[float(np.max(agent.q[i, j])) for j in range(cfg.n_bins)]
                          for i in range(cfg.n_bins)])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ext = [centers[0, 0], centers[0, -1], centers[1, 0], centers[1, -1]]

    im1 = ax1.imshow(action_grid.T, origin="lower", aspect="auto",
                     cmap=plt.get_cmap("RdYlGn", 3), vmin=-0.5, vmax=2.5, extent=ext)
    cb1 = fig.colorbar(im1, ax=ax1, ticks=[0, 1, 2])
    cb1.set_ticklabels(["0 left", "1 none", "2 right"])
    ax1.set_xlabel("Position (m)"); ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title("Greedy policy: action per state")

    im2 = ax2.imshow(maxq_grid.T, origin="lower", aspect="auto", extent=ext)
    fig.colorbar(im2, ax=ax2, label="max Q(s,a)")
    ax2.set_xlabel("Position (m)"); ax2.set_ylabel("Velocity (m/s)")
    ax2.set_title("Max Q-value per state")

    fig.suptitle(f"Policy heatmap (n_bins={cfg.n_bins}, seed={cfg.seed})")
    out = FIGURES_DIR / "policy_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def visit_heatmap(config=None) -> None:
    """Train the agent and visualise state visit frequency."""
    _ensure()
    import gymnasium as gym
    from src.config import Config
    from src.discretize import Discretizer
    from src.agent import QAgent
    from src.train import train as _train

    cfg = config or Config()
    env = gym.make("MountainCar-v0")
    disc = Discretizer(env.observation_space.low, env.observation_space.high, cfg.n_bins)
    agent = QAgent(disc, seed=cfg.seed)
    visit_counts = np.zeros((cfg.n_bins, cfg.n_bins))
    _train(env, agent, disc, cfg.episodes, cfg.alpha_min, cfg.gamma,
           cfg.eps_min, cfg.decay, seed=cfg.seed, visit_counts=visit_counts)
    env.close()

    centers = disc.bin_centers()
    ext = [centers[0, 0], centers[0, -1], centers[1, 0], centers[1, -1]]

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(np.log1p(visit_counts.T), origin="lower", aspect="auto", extent=ext)
    fig.colorbar(im, ax=ax, label="log(1 + visits)")
    ax.set_xlabel("Position (m)"); ax.set_ylabel("Velocity (m/s)")
    ax.set_title(f"State visit frequency (n_bins={cfg.n_bins}, {cfg.episodes} eps)")
    out = FIGURES_DIR / "visit_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    """Regenerate every figure that has supporting CSV data."""
    from src.study_hyperparams import GRID
    from src.study_bins import BINS_SHORT, _tag as btag

    # Per-tag learning curves
    for p in RESULTS_DIR.glob("*_train.csv"):
        tag = p.stem.replace("_train", "")
        learning_curve(tag, filename=f"{tag}_curve.png")

    # Hyperparameter comparison groups
    for param, values in GRID.items():
        pairs = [(f"{param}_{v}", str(v)) for v in values]
        present = [(t, l) for t, l in pairs if (RESULTS_DIR / f"{t}_train.csv").exists()]
        if present:
            p_tags, p_labels = zip(*present)
            compare_curves(list(p_tags), list(p_labels),
                           title=f"Effect of {param}",
                           filename=f"compare_{param}.png")

    # Bins comparison
    present_bins = [btag(n) for n in BINS_SHORT
                    if (RESULTS_DIR / f"{btag(n)}_train.csv").exists()]
    if present_bins:
        compare_curves(present_bins, [t.replace("bins_", "") for t in present_bins],
                       title="Effect of n_bins (5 000 episodes)",
                       filename="compare_bins.png")

    hyperparam_bars()
    bins_tradeoff()
    from src.final_eval import BEST_CONFIG
    policy_heatmap(BEST_CONFIG)
    visit_heatmap(BEST_CONFIG)


if __name__ == "__main__":
    main()
