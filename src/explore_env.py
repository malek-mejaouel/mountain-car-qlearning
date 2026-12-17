"""Phase 1: explore MountainCar-v0 and measure a random-policy baseline.

Run from the repository root:
    python -m src.explore_env --episodes 100 --seed 0
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

ENV_ID = "MountainCar-v0"
RESULTS_DIR = Path("results")


def describe_env(env: gym.Env) -> None:
    """Print the environment facts we rely on, and assert them (no assumptions)."""
    obs_space, act_space, spec = env.observation_space, env.action_space, env.spec
    print(f"Environment        : {ENV_ID}")
    print(f"Observation space  : {obs_space}")
    print(f"  low  (pos, vel)  : {obs_space.low}")
    print(f"  high (pos, vel)  : {obs_space.high}")
    print(f"Action space       : {act_space}  (0=push left, 1=no push, 2=push right)")
    print(f"max_episode_steps  : {spec.max_episode_steps}")
    print(f"reward_threshold   : {spec.reward_threshold}")

    assert np.allclose(obs_space.low, [-1.2, -0.07]), obs_space.low
    assert np.allclose(obs_space.high, [0.6, 0.07]), obs_space.high
    assert act_space.n == 3
    assert spec.max_episode_steps == 200
    assert spec.reward_threshold == -110.0
    print("All environment facts verified.\n")


def run_random_episode(env: gym.Env, seed: int, rng: np.random.Generator) -> dict:
    """Play one episode with uniformly random actions and return its statistics."""
    obs, _ = env.reset(seed=seed)
    total_reward, steps = 0.0, 0
    terminated = truncated = False
    max_pos = float(obs[0])
    while not (terminated or truncated):
        action = int(rng.integers(env.action_space.n))
        obs, reward, terminated, truncated, _ = env.step(action)
        assert reward == -1.0, reward  # reward is -1 on every step
        total_reward += float(reward)
        steps += 1
        max_pos = max(max_pos, float(obs[0]))
    # Only `terminated` means the car reached the flag; `truncated` = time limit.
    return {"episode_seed": seed, "reward": total_reward, "steps": steps,
            "terminated": bool(terminated), "max_position": max_pos}


def random_baseline(episodes: int, seed: int) -> list[dict]:
    """Run `episodes` random episodes; episode i resets with seed + i."""
    env = gym.make(ENV_ID)
    describe_env(env)
    rng = np.random.default_rng(seed)
    rows = [run_random_episode(env, seed + i, rng) for i in range(episodes)]
    env.close()
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    """Write the per-episode results to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = random_baseline(args.episodes, args.seed)
    rewards = np.array([r["reward"] for r in rows])
    success = np.mean([r["terminated"] for r in rows])
    max_pos = np.array([r["max_position"] for r in rows])

    print(f"Random baseline over {args.episodes} episodes (seed {args.seed}):")
    print(f"  mean reward   : {rewards.mean():.2f} +/- {rewards.std():.2f}")
    print(f"  min / max     : {rewards.min():.0f} / {rewards.max():.0f}")
    print(f"  success rate  : {success:.0%}")
    print(f"  best position reached: {max_pos.max():.3f} (goal is 0.5)")

    out = RESULTS_DIR / "random_baseline.csv"
    save_csv(rows, out)
    print(f"Saved per-episode results to {out}")


if __name__ == "__main__":
    main()
