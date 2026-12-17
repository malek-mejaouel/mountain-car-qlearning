"""Phase 6: frozen configuration dataclass."""
from __future__ import annotations
import dataclasses


@dataclasses.dataclass(frozen=True)
class Config:
    alpha_min: float = 0.1
    gamma: float = 0.99
    eps_min: float = 0.01
    decay: float = 100.0
    n_bins: int = 20
    episodes: int = 5000
    seed: int = 0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def replace(self, **changes) -> "Config":
        return dataclasses.replace(self, **changes)
