"""Quick sanity-check: train 3 000 episodes, then evaluate.

Run from the repository root:
    python -m src.run_quick
"""
from src.config import Config
from src.pipeline import run


def main() -> None:
    cfg = Config(episodes=3000)
    print(f"Training {cfg.episodes} episodes (n_bins={cfg.n_bins}, seed={cfg.seed}) …")
    result = run(cfg)
    ev = result["eval"]
    last100 = sum(result["train_rewards"][-100:]) / 100
    print(f"\nMean last-100 training reward : {last100:.1f}")
    print(f"Evaluation (100 eps, eps=0)   : mean={ev['mean']:.1f}  std={ev['std']:.1f}")
    print(f"Success rate                  : {ev['success_rate']:.0%}")
    status = "PASS" if ev["mean"] >= -110.0 else "below threshold"
    print(f"vs threshold -110             : {status}")
    print(f"Training time                 : {result['train_seconds']:.1f}s")


if __name__ == "__main__":
    main()
