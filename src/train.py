"""Phase 4: Q-learning training loop."""
from __future__ import annotations

import numpy as np
import gymnasium as gym

from src.agent import QAgent
from src.discretize import Discretizer
from src.schedules import epsilon_schedule, alpha_schedule


def train(
    env: gym.Env,
    agent: QAgent,
    discretizer: Discretizer,
    episodes: int,
    alpha_min: float,
    gamma: float,
    eps_min: float,
    decay: float,
    seed: int | None = None,
    visit_counts: np.ndarray | None = None,
) -> list[float]:
    """Run the Q-learning training loop and return per-episode total rewards.

    Parameters
    ----------
    seed          : if given, env.reset(seed=seed+episode) for reproducibility
    visit_counts  : optional pre-allocated (n_bins, n_bins) array; each state
                    visit increments the corresponding cell (used by plots)
    """
    rewards: list[float] = []

    for episode in range(episodes):
        eps = epsilon_schedule(episode, eps_min, decay)
        alpha = alpha_schedule(episode, alpha_min, decay)

        obs, _ = env.reset(seed=None if seed is None else seed + episode)
        state = discretizer(obs)
        total_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            if visit_counts is not None:
                visit_counts[state] += 1
            action = agent.select_action(state, eps)
            obs, reward, terminated, truncated, _ = env.step(action)
            next_state = discretizer(obs)
            agent.update(state, action, float(reward), next_state, terminated, alpha, gamma)
            state = next_state
            total_reward += float(reward)

        rewards.append(total_reward)

        if (episode + 1) % 500 == 0:
            mean100 = float(np.mean(rewards[-100:]))
            print(f"  ep {episode + 1:5d} | last-100 mean: {mean100:7.1f} | eps: {eps:.4f}")

    return rewards
