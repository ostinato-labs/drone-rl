"""Explicit resource limits and decomposed rewards for the single-UAV mission."""

from dataclasses import asdict, dataclass
from math import isfinite

HORIZON = 300.0
BATTERY = 100.0


@dataclass(frozen=True)
class Budget:
    seconds: float = HORIZON
    energy: float = BATTERY

    def __post_init__(self):
        for key, maximum in (("seconds", HORIZON), ("energy", BATTERY)):
            value = getattr(self, key)
            if not isfinite(value) or not 0 < value <= maximum:
                raise ValueError(f"{key} must be in (0, {maximum}]")


# A joint limit, a time sweep at maximum charge, and a charge sweep at maximum time.
PRIMARY = Budget(120, 40)
SCENARIOS = (PRIMARY, *(Budget(t, 100) for t in (60, 120, 180, 300)), *(Budget(300, b) for b in (20, 40, 60)))


@dataclass(frozen=True)
class RewardWeights:
    delivery: float = 10.0
    energy: float = 0.08
    time: float = 0.01
    tangle: float = 4.0
    collision: float = 15.0
    blocked: float = 5.0

    def __post_init__(self):
        if any(not isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Use finite nonnegative reward weights")

    def terms(self, event, seconds, energy):
        return dict(
            delivery=self.delivery * (event == "drop"),
            energy=-self.energy * energy,
            time=-self.time * seconds,
            tangle=-self.tangle * (event == "tangled"),
            collision=-self.collision * (event == "collision"),
            blocked=-self.blocked * (event == "blocked"),
            invalid=-float(event == "invalid"),
        )


def metrics(delivered, energy, tangles, attempts, arrivals, legs, episodes=1):
    """Ratios of sums. An unobserved rate is undefined, never a perfect score."""
    return dict(
        per_100=100 * delivered / energy if energy else None,
        delivered_per_mission=delivered / episodes,
        tangle_pct=100 * tangles / attempts if attempts else None,
        arrival_pct=100 * arrivals / legs if legs else None,
    )
