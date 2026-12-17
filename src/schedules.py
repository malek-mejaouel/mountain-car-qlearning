"""Phase 4: logarithmic decay schedules for epsilon and alpha.

Both functions implement:
    max(floor_val, min(1.0, 1.0 - log10((episode + 1) / decay)))

ASSUMPTION: The paper mentions a "decay rate" but does not give the formula.
This logarithmic schedule is my interpretation and must be labelled as an
assumption in the report (Methodology section).

Behaviour with decay=100:
  episodes   0 –  99 → 1.0  (before log10 turns positive)
  episodes 100 – 999 → decays from ≈1.0 down to floor_val
  episodes  ≥  999   → floor_val
"""
from __future__ import annotations
import math


def epsilon_schedule(episode: int, eps_min: float, decay: float) -> float:
    """Exploration rate at a given training episode."""
    return max(eps_min, min(1.0, 1.0 - math.log10((episode + 1) / decay)))


def alpha_schedule(episode: int, alpha_min: float, decay: float) -> float:
    """Learning rate at a given training episode (same formula as epsilon)."""
    return max(alpha_min, min(1.0, 1.0 - math.log10((episode + 1) / decay)))
