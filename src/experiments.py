"""Phase 7: multi-seed experiment runner with CSV persistence.

Usage:
    python -m src.experiments --tag baseline --seeds 0 1 2 3 4
    python -m src.experiments --tag test_bins --seeds 0 1 2 --n_bins 10
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import typing
from pathlib import Path

import pandas as pd

from src.config import Config
from src.pipeline import run

# Tune on TUNING_SEEDS; report final numbers on FINAL_SEEDS only.
TUNING_SEEDS: list[int] = [0, 1, 2, 3, 4]
FINAL_SEEDS: list[int] = list(range(100, 110))

RESULTS_DIR = Path("results")


def _load_done(eval_path: Path) -> set[tuple[str, int]]:
    if not eval_path.exists():
        return set()
    with eval_path.open(newline="") as f:
        return {(row["tag"], int(row["seed"])) for row in csv.DictReader(f)}


def _append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_seeds(config: Config, seeds: list[int], tag: str) -> None:
    """Run pipeline.run for each seed and append results to per-tag CSVs.

    Skips (tag, seed) pairs already present in the eval CSV so interrupted
    runs can be resumed without duplicating work.
    """
    train_path = RESULTS_DIR / f"{tag}_train.csv"
    eval_path = RESULTS_DIR / f"{tag}_eval.csv"
    done = _load_done(eval_path)

    for seed in seeds:
        if (tag, seed) in done:
            print(f"[{tag}] seed={seed} already done, skipping.")
            continue

        cfg = config.replace(seed=seed)
        print(f"[{tag}] seed={seed} ...")
        result = run(cfg)
        cfg_dict = cfg.to_dict()

        train_rows = [
            {"tag": tag, "seed": seed, "episode": ep, "reward": r, **cfg_dict}
            for ep, r in enumerate(result["train_rewards"])
        ]
        _append_rows(train_path, train_rows)

        eval_row = {
            "tag": tag,
            "seed": seed,
            "eval_mean": result["eval"]["mean"],
            "eval_std": result["eval"]["std"],
            "success_rate": result["eval"]["success_rate"],
            "train_seconds": result["train_seconds"],
            "visited_fraction": result["visited_fraction"],
            **cfg_dict,
        }
        _append_rows(eval_path, [eval_row])
        print(f"  eval_mean={result['eval']['mean']:.1f}  "
              f"success={result['eval']['success_rate']:.0%}  "
              f"time={result['train_seconds']:.1f}s")


def summarize(tag: str) -> pd.DataFrame:
    """Return mean ± std across seeds for eval_mean and success_rate."""
    df = pd.read_csv(RESULTS_DIR / f"{tag}_eval.csv")
    df = df[df["tag"] == tag]
    return pd.DataFrame([{
        "tag": tag,
        "eval_mean_mean": round(df["eval_mean"].mean(), 2),
        "eval_mean_std": round(df["eval_mean"].std(), 2),
        "success_rate_mean": round(df["success_rate"].mean(), 3),
        "success_rate_std": round(df["success_rate"].std(), 3),
        "n_seeds": len(df),
    }])


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run experiments and save CSVs to results/.")
    p.add_argument("--tag", required=True, help="Experiment label")
    p.add_argument("--seeds", nargs="+", type=int, default=TUNING_SEEDS)
    hints = typing.get_type_hints(Config)
    for field in dataclasses.fields(Config):
        p.add_argument(f"--{field.name}", type=hints[field.name], default=None,
                       metavar=str(field.default),
                       help=f"Config override (default {field.default})")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    changes = {f.name: getattr(args, f.name)
               for f in dataclasses.fields(Config)
               if getattr(args, f.name) is not None}
    config = Config(**changes)
    run_seeds(config, args.seeds, args.tag)
    print(summarize(args.tag).to_string(index=False))


if __name__ == "__main__":
    main()
