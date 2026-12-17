"""Phase 2 tests: Discretizer correctness and range safety."""
import numpy as np
import pytest
import gymnasium as gym

from src.discretize import Discretizer


@pytest.fixture(scope="module")
def bounds():
    """Real env bounds — never hardcoded."""
    env = gym.make("MountainCar-v0")
    low = env.observation_space.low.copy()
    high = env.observation_space.high.copy()
    env.close()
    return low, high


def disc(n_bins: int, bounds) -> Discretizer:
    return Discretizer(bounds[0], bounds[1], n_bins)


# ── boundary correctness ────────────────────────────────────────────────────

def test_lower_bound_maps_to_zero(bounds):
    assert disc(20, bounds)(bounds[0]) == (0, 0)


def test_upper_bound_maps_to_n_bins_minus_1(bounds):
    assert disc(20, bounds)(bounds[1]) == (19, 19)


# ── clipping: out-of-range obs must not raise ───────────────────────────────

def test_clip_below_lower_bound(bounds):
    obs = bounds[0] - np.array([1.0, 0.05])
    assert disc(20, bounds)(obs) == (0, 0)


def test_clip_above_upper_bound(bounds):
    obs = bounds[1] + np.array([1.0, 0.05])
    assert disc(20, bounds)(obs) == (19, 19)


# ── hand-computed mid-range value ───────────────────────────────────────────

def test_mid_range_hand_computed(bounds):
    # n_bins=20, obs=(0.0, 0.0)
    # position:  floor((0.0 − (−1.2)) / 1.8 × 20) = floor(13.333) = 13
    # velocity:  floor((0.0 − (−0.07)) / 0.14 × 20) = floor(10.0) = 10
    assert disc(20, bounds)(np.array([0.0, 0.0])) == (13, 10)


# ── 1 000 random obs stay in range for three bin counts ─────────────────────

@pytest.mark.parametrize("n_bins", [10, 20, 40])
def test_random_obs_indices_in_range(n_bins, bounds):
    low, high = bounds
    d = disc(n_bins, bounds)
    rng = np.random.default_rng(42)
    for _ in range(1000):
        obs = rng.uniform(low, high)
        i, j = d(obs)
        assert 0 <= i < n_bins
        assert 0 <= j < n_bins


# ── return type is always a tuple of plain Python ints ──────────────────────

def test_output_is_tuple_of_python_ints(bounds):
    low, high = bounds
    result = disc(20, bounds)((low + high) / 2)
    assert isinstance(result, tuple)
    assert type(result[0]) is int
    assert type(result[1]) is int
