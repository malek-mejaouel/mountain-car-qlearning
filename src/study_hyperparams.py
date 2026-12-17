"""Phase 8: one-variable-at-a-time hyperparameter study.

Run:
    python -m src.study_hyperparams
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Config
from src.experiments import run_seeds, TUNING_SEEDS, RESULTS_DIR

# One variable at a time; all others stay at Config() defaults.
GRID: dict[str, list] = {
    "alpha_min": [0.008, 0.02, 0.05, 0.1, 0.3],
    "gamma":     [0.55, 0.8, 0.9, 0.99],
    "eps_min":   [0.001, 0.01, 0.05, 0.1],
    "decay":     [10.0, 25.0, 50.0, 100.0, 200.0],
}


_DEFAULTS = Config()


def _tag(param: str, value: float) -> str:
    return f"{param}_{value}"


def _alias_baseline(tag: str) -> None:
    """Copy baseline CSV rows under tag to skip re-running the default value."""
    for suffix in ("train", "eval"):
        src = RESULTS_DIR / f"baseline_{suffix}.csv"
        dst = RESULTS_DIR / f"{tag}_{suffix}.csv"
        if not src.exists() or dst.exists():
            return
        df = pd.read_csv(src)
        df["tag"] = tag
        df.to_csv(dst, index=False)


def run_all() -> None:
    for param, values in GRID.items():
        for value in values:
            tag = _tag(param, value)
            if value == getattr(_DEFAULTS, param):
                _alias_baseline(tag)
            else:
                run_seeds(Config(**{param: value}), TUNING_SEEDS, tag)


def build_summary() -> pd.DataFrame:
    rows = []
    for param, values in GRID.items():
        for value in values:
            tag = _tag(param, value)
            path = RESULTS_DIR / f"{tag}_eval.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df = df[df["tag"] == tag]
            rows.append({
                "parameter": param,
                "value": value,
                "eval_mean_mean": round(df["eval_mean"].mean(), 2),
                "eval_mean_std": round(df["eval_mean"].std(), 2),
                "success_rate_mean": round(df["success_rate"].mean(), 3),
                "success_rate_std": round(df["success_rate"].std(), 3),
                "train_seconds_mean": round(df["train_seconds"].mean(), 1),
                "reached_threshold": bool(df["eval_mean"].mean() >= -110),
            })
    return pd.DataFrame(rows)


def main() -> None:
    run_all()
    summary = build_summary()
    out = RESULTS_DIR / "hyperparam_summary.csv"
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print("\nBest value per parameter:")
    for param in GRID:
        sub = summary[summary["parameter"] == param]
        if sub.empty:
            continue
        best = sub.loc[sub["eval_mean_mean"].idxmax()]
        print(f"  {param:12s}: {best['value']}  "
              f"(eval_mean={best['eval_mean_mean']:.1f}, "
              f"success={best['success_rate_mean']:.0%})")


if __name__ == "__main__":
    main()
