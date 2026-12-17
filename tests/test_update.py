"""Phase 4 tests: Bellman update and decay schedules."""
import pytest
import gymnasium as gym

from src.discretize import Discretizer
from src.agent import QAgent
from src.schedules import epsilon_schedule, alpha_schedule


@pytest.fixture(scope="module")
def disc():
    env = gym.make("MountainCar-v0")
    d = Discretizer(env.observation_space.low, env.observation_space.high, n_bins=20)
    env.close()
    return d


# ── Bellman update ──────────────────────────────────────────────────────────

def test_manual_bellman_update(disc):
    # state=(0,0), action=0, reward=-1, next_state=(1,1), terminated=False
    # max(Q[next_state]) = 0  →  target = -1 + 0.99*0 = -1.0
    # new Q = 0 + 0.5*(-1.0 - 0) = -0.5
    agent = QAgent(disc, seed=0)
    agent.update((0, 0), 0, -1.0, (1, 1), False, 0.5, 0.99)
    assert agent.q[0, 0, 0] == pytest.approx(-0.5)


def test_terminated_no_bootstrapping(disc):
    # terminated=True → target = reward exactly (gamma*max Q ignored)
    agent = QAgent(disc, seed=0)
    alpha = 0.5
    agent.update((0, 0), 2, -1.0, (5, 5), True, alpha, 0.99)
    assert agent.q[0, 0, 2] == pytest.approx(-alpha)


# ── Schedules ───────────────────────────────────────────────────────────────

def test_schedule_starts_at_one():
    # episode=0, decay=100: 1.0 - log10(1/100) = 3.0 → clipped to 1.0
    assert epsilon_schedule(0, eps_min=0.01, decay=100) == pytest.approx(1.0)
    assert alpha_schedule(0, alpha_min=0.1, decay=100) == pytest.approx(1.0)


def test_schedule_at_decay_point():
    # episode=999, decay=100: 1.0 - log10(1000/100) = 0.0 → floor = eps_min
    assert epsilon_schedule(999, eps_min=0.01, decay=100) == pytest.approx(0.01)


def test_schedule_holds_floor():
    assert epsilon_schedule(50_000, eps_min=0.01, decay=100) == pytest.approx(0.01)
    assert alpha_schedule(50_000, alpha_min=0.05, decay=100) == pytest.approx(0.05)
