"""Phase 5 tests: evaluate() must not modify the Q-table."""
import numpy as np
import pytest
import gymnasium as gym

from src.discretize import Discretizer
from src.agent import QAgent
from src.evaluate import evaluate


@pytest.fixture(scope="module")
def env_disc():
    env = gym.make("MountainCar-v0")
    disc = Discretizer(env.observation_space.low, env.observation_space.high, n_bins=20)
    return env, disc


def test_q_table_unchanged_after_evaluate(env_disc):
    env, disc = env_disc
    agent = QAgent(disc, seed=0)
    q_before = agent.q.copy()
    evaluate(env, agent, disc, episodes=10)
    assert np.array_equal(agent.q, q_before)


def test_untrained_agent_scores_near_minus_200(env_disc):
    env, disc = env_disc
    result = evaluate(env, QAgent(disc, seed=0), disc, episodes=20)
    assert result["mean"] <= -180.0
    assert result["success_rate"] < 0.1


def test_evaluate_is_deterministic(env_disc):
    env, disc = env_disc
    agent = QAgent(disc, seed=0)
    r1 = evaluate(env, agent, disc, episodes=20)
    r2 = evaluate(env, agent, disc, episodes=20)
    assert r1["rewards"] == r2["rewards"]
