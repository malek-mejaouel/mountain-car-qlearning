"""Phase 3: Q-table and epsilon-greedy action selection."""
from __future__ import annotations

import numpy as np

from src.discretize import Discretizer


class QAgent:
    """Tabular Q-learning agent for a 2-D discretized state space.

    Parameters
    ----------
    discretizer : Discretizer — provides the bin count for the table shape
    n_actions   : int, default 3
    seed        : int, default 0 — seeds the agent's private RNG
    """

    def __init__(self, discretizer: Discretizer, n_actions: int = 3, seed: int = 0) -> None:
        n = discretizer._n_bins
        # Zeros = optimistic init: every true return is negative, so 0 looks
        # attractive everywhere and encourages the agent to visit all states.
        self.q: np.ndarray = np.zeros((n, n, n_actions))
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self._n_actions = n_actions

    def select_action(self, state: tuple[int, int], epsilon: float) -> int:
        """Epsilon-greedy: random with probability epsilon, greedy otherwise."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self._n_actions))
        return self._argmax_tiebreak(self.q[state])

    def greedy_action(self, state: tuple[int, int]) -> int:
        """Pure greedy action (epsilon = 0) with random tie-breaking."""
        return self._argmax_tiebreak(self.q[state])

    def update(
        self,
        state: tuple[int, int],
        action: int,
        reward: float,
        next_state: tuple[int, int],
        terminated: bool,
        alpha: float,
        gamma: float,
    ) -> None:
        """Bellman update. Only `terminated` stops bootstrapping; `truncated` does not."""
        target = reward if terminated else reward + gamma * float(np.max(self.q[next_state]))
        self.q[state][action] += alpha * (target - self.q[state][action])

    def _argmax_tiebreak(self, values: np.ndarray) -> int:
        """Argmax with uniform random tie-breaking among all maximum-valued actions."""
        candidates = np.flatnonzero(values == np.max(values))
        return int(self.rng.choice(candidates))
