"""Phase 3 tests: QAgent Q-table, epsilon-greedy selection, and tie-breaking."""
import numpy as np
import pytest
import gymnasium as gym

from src.discretize import Discretizer
from src.agent import QAgent


@pytest.fixture(scope="module")
def disc():
    env = gym.make("MountainCar-v0")
    d = Discretizer(env.observation_space.low, env.observation_space.high, n_bins=20)
    env.close()
    return d


# ── Q-table initialization ──────────────────────────────────────────────────

def test_q_table_shape(disc):
    agent = QAgent(disc)
    n = disc._n_bins
    assert agent.q.shape == (n, n, 3)


def test_q_table_initial_zeros(disc):
    assert np.all(QAgent(disc).q == 0.0)


# ── epsilon = 0: always greedy ──────────────────────────────────────────────

def test_epsilon_zero_returns_argmax(disc):
    agent = QAgent(disc, seed=0)
    state = (5, 7)
    agent.q[state] = [0.0, 5.0, 2.0]
    for _ in range(100):
        assert agent.select_action(state, epsilon=0.0) == 1


# ── epsilon = 1: uniform random over all actions ────────────────────────────

def test_epsilon_one_all_actions_seen(disc):
    agent = QAgent(disc, seed=42)
    state = (3, 3)
    counts = [0, 0, 0]
    for _ in range(3000):
        counts[agent.select_action(state, epsilon=1.0)] += 1
    for i, c in enumerate(counts):
        assert c > 700, f"action {i}: count={c}, expected ≈1000 for uniform selection"


# ── tie-breaking: all-zero row must expose all three actions ────────────────

def test_tiebreak_greedy_all_zero(disc):
    agent = QAgent(disc, seed=0)
    state = (0, 0)
    seen = set()
    for _ in range(500):
        seen.add(agent.greedy_action(state))
    assert seen == {0, 1, 2}, f"tie-breaking should visit all 3 actions, got {seen}"


# ── reproducibility: same seed → same action sequence ──────────────────────

def test_same_seed_same_sequence(disc):
    a1 = QAgent(disc, seed=7)
    a2 = QAgent(disc, seed=7)
    state = (10, 10)
    for _ in range(200):
        assert a1.select_action(state, 0.3) == a2.select_action(state, 0.3)
