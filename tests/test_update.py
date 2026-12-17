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


# ── convergence measures (Phase 9/11) ───────────────────────────────────────

def test_reliable_success_episode():
    from src.study_bins import reliable_success_episode
    # 150 failures, then all successes: window of 100 reaches 90% successes
    # once 90 of the last 100 are successes -> episode 150 + 90 - 1 = 239
    rewards = [-200.0] * 150 + [-150.0] * 200
    assert reliable_success_episode(rewards) == 239
    assert reliable_success_episode([-200.0] * 500) is None
    assert reliable_success_episode([-150.0] * 50) is None   # shorter than window


def test_convergence_episode_threshold():
    from src.study_bins import convergence_episode
    rewards = [-200.0] * 100 + [-100.0] * 200
    # MA reaches -110 once (100 - k)*(-200) + k*(-100) >= -110*100 -> k >= 90
    assert convergence_episode(rewards) == 100 + 90 - 1
