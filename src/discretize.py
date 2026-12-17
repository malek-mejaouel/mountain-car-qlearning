"""Phase 2: map continuous (position, velocity) observations to discrete bin indices."""
from __future__ import annotations

import numpy as np


class Discretizer:
    """Equal-width bin discretizer for a 2-D continuous observation space.

    Parameters
    ----------
    low, high : ndarray of shape (2,) — read from env.observation_space.low/high
    n_bins    : int — number of bins per dimension (same for both)
    """

    def __init__(self, low: np.ndarray, high: np.ndarray, n_bins: int) -> None:
        self._low = np.asarray(low, dtype=float)
        self._high = np.asarray(high, dtype=float)
        self._n_bins = n_bins
        # 1 / bin_width for each dimension — precomputed to avoid repeated division
        self._scale = n_bins / (self._high - self._low)

    def __call__(self, obs: np.ndarray) -> tuple[int, int]:
        """Return (pos_bin, vel_bin) clipped to [0, n_bins-1].

        The upper-bound observation maps to n_bins-1, not n_bins, because
        floor((high - low) / bin_width) == n_bins and we clip it down by one.
        """
        raw = np.floor((np.asarray(obs, dtype=float) - self._low) * self._scale).astype(int)
        clipped = np.clip(raw, 0, self._n_bins - 1)
        return (int(clipped[0]), int(clipped[1]))

    @property
    def n_states(self) -> int:
        """Total number of discrete states: n_bins ** 2."""
        return self._n_bins * self._n_bins

    def bin_centers(self) -> np.ndarray:
        """Center value of every bin for each dimension.

        Returns shape (2, n_bins): row 0 = position centers, row 1 = velocity centers.
        Used later to label axes on the policy heatmap.
        """
        result = np.empty((2, self._n_bins))
        for dim in range(2):
            lo, hi = self._low[dim], self._high[dim]
            width = (hi - lo) / self._n_bins
            result[dim] = lo + width * (np.arange(self._n_bins) + 0.5)
        return result
