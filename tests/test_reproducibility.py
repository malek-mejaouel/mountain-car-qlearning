"""Phase 6 tests: same seed → identical results."""
from src.config import Config
from src.pipeline import run


def test_same_seed_same_train_rewards():
    cfg = Config(episodes=300, seed=42)
    assert run(cfg)["train_rewards"] == run(cfg)["train_rewards"]


def test_same_seed_same_eval_rewards():
    cfg = Config(episodes=300, seed=42)
    assert run(cfg)["eval"]["rewards"] == run(cfg)["eval"]["rewards"]


def test_different_seeds_different_q_tables():
    # 300 episodes is too short to reach the flag, so reward lists are identical.
    # Different env seeds (seed + episode) produce different trajectories and
    # therefore different Q-value updates — verified via q_checksum.
    r0 = run(Config(episodes=300, seed=0))
    r1 = run(Config(episodes=300, seed=1))
    assert r0["q_checksum"] != r1["q_checksum"]
