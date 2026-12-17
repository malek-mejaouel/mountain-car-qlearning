"""Phase 6: end-to-end pipeline — build, train, evaluate."""
from __future__ import annotations

import time

import numpy as np
import gymnasium as gym

from src.config import Config
from src.discretize import Discretizer
from src.agent import QAgent
from src.train import train
from src.evaluate import evaluate


def run(config: Config) -> dict:
    """Build one agent, train it, and evaluate it.

    Returns
    -------
    dict:
      config             : config.to_dict()
      train_rewards      : list[float]
      eval               : evaluate() result dict
      train_seconds      : float
      visited_fraction   : fraction of Q-table cells that are non-zero after training
    """
    env = gym.make("MountainCar-v0")
    disc = Discretizer(env.observation_space.low, env.observation_space.high, config.n_bins)
    agent = QAgent(disc, seed=config.seed)

    t0 = time.perf_counter()
    train_rewards = train(
        env, agent, disc,
        episodes=config.episodes,
        alpha_min=config.alpha_min,
        gamma=config.gamma,
        eps_min=config.eps_min,
        decay=config.decay,
        seed=config.seed,
    )
    train_seconds = time.perf_counter() - t0

    eval_result = evaluate(env, agent, disc)
    env.close()

    visited_fraction = float(np.count_nonzero(agent.q) / agent.q.size)
    # Sum of all Q-values: a cheap fingerprint used to verify different seeds
    # produce genuinely different Q-tables without returning the whole array.
    q_checksum = float(np.sum(agent.q))

    return {
        "config": config.to_dict(),
        "train_rewards": train_rewards,
        "eval": eval_result,
        "train_seconds": train_seconds,
        "visited_fraction": visited_fraction,
        "q_checksum": q_checksum,
    }
