"""Connect the trained urban waypoint actor to continuous active-mission legs."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..urban import BOUNDS, OBSTACLES
from ..waypoints import Waypoints, RoutePolicy
from ..navigation import MARGIN
from . import physics as ph

CHECKPOINT = Path("runs/urban/route-ppo/best.pt")
NODES = np.asarray(ph.FREE)


@lru_cache(maxsize=1)
def links():
    """Line-of-sight adjacency on the public map. No edge costs or baseline routes."""
    return np.array([[ph.visible(a, b) for b in ph.FREE] for a in ph.FREE])


def viable(mask, finish):
    # Mask out dead ends. Reachability in n links is monotone, so every
    # accepted waypoint reduces the number of remaining links by one.
    reachable = finish.copy()
    while not np.any(mask & reachable):
        expanded = reachable | links()[reachable].any(axis=0)
        if np.array_equal(expanded, reachable):
            raise ValueError("No connected safe corridor")
        reachable = expanded
    return mask & reachable


class Corridor:
    def __init__(self, checkpoint=CHECKPOINT):
        policy = RoutePolicy.load(checkpoint)
        if policy.budgeted or not policy.semantics:
            raise ValueError("Use the urban semantic waypoint model")
        self.actor = policy.actor
        self.decisions = 0

    @torch.inference_mode()
    def __call__(self, a, b, *, observed=None):
        if ph.visible(a, b):
            return [a, b]
        leg = Waypoints(a, b, OBSTACLES, [], [], bounds=BOUNDS, observed=observed, nodes=NODES)
        # Row zero is the final destination. The actor chooses among safe
        # intermediate waypoints. Straight connections need no waypoint.
        finish = leg.ahead[1:] >= MARGIN
        while not leg.mask[0]:
            obs = leg.obs.copy()
            allowed = viable(leg.mask[1:], finish)
            obs["mask"] = np.r_[False, allowed]
            action = int(self.actor(obs)[0].argmax())
            self.decisions += 1
            _, done, timeout = leg.advance(action)
            if done or timeout:
                raise ValueError("Waypoint limit reached")
        return [*leg.path, b]
