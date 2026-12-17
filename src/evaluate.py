"""Phase 5: evaluate a trained agent with no learning."""
from __future__ import annotations

import numpy as np
import gymnasium as gym

from src.agent import QAgent
from src.discretize import Discretizer


def evaluate(
    env: gym.Env,
    agent: QAgent,
    discretizer: Discretizer,
    episodes: int = 100,
    seed_offset: int = 10_000,
) -> dict:
    """Run the greedy policy for `episodes` fixed, deterministic episodes.

    Returns
    -------
    dict:
      rewards               : list[float]
      mean, std             : float
      success_rate          : fraction of episodes ending by `terminated`
      mean_steps_on_success : float | None
    """
    rewards: list[float] = []
    success_steps: list[int] = []

    for i in range(episodes):
        obs, _ = env.reset(seed=seed_offset + i)
        state = discretizer(obs)
        total_reward = 0.0
        steps = 0
        terminated = truncated = False

        while not (terminated or truncated):
            action = agent.greedy_action(state)
            obs, reward, terminated, truncated, _ = env.step(action)
            state = discretizer(obs)
            total_reward += float(reward)
            steps += 1

        rewards.append(total_reward)
        if terminated:
            success_steps.append(steps)

    return {
        "rewards": rewards,
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards)),
        "success_rate": len(success_steps) / episodes,
        "mean_steps_on_success": float(np.mean(success_steps)) if success_steps else None,
    }
