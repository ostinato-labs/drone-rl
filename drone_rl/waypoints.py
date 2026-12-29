"""Direct waypoint decisions in metres, independent of grid search and target selection."""

from dataclasses import dataclass
from math import dist

import gymnasium as gym
import numpy as np
from gymnasium import spaces
import torch
from torch import nn

from .urban import OBSTACLES
from .env import DOWN, DROP, DURATIONS, EMPTY_POWER, GRAB, LOADED_POWER, UP, DroneCleanupEnv, N
from .navigation import DT, MARGIN, RADIUS, SPEED, metres
from .objectives import BATTERY, HORIZON
from .planning import CELL, HOME, SIZE
from .semantics import SEMANTIC_DIM, VOCAB, encode

ZONE = 4.0
RISK_COST = 2.0
LIMIT = 8
ANGLES = np.arange(12) * np.pi / 6
RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
# Goal, a ring around each of the three piers, and lateral offsets in the flight corridor.
OFFSETS = np.array([(u, v) for u in (0.25, 0.5, 0.75) for v in (-5.0, -2.5, 2.5, 5.0)])
ACTIONS = 1 + 3 * len(RING) + len(OFFSETS)
GEOMETRY = 8
FEATURES = GEOMETRY + 2 * SEMANTIC_DIM
# Explicit mock costs, never a lookup of simulator pickup probabilities or random outcomes.
FLAGS = {
    "category": ("polythene", "wrapper"),
    "visibility": ("poor",),
    "vegetation": ("touching", "overlap"),
    "wrap_sign": ("visible",),
    "exposed_edge": ("no",),
    "near_structure": ("yes",),
}
WEIGHTS = np.array([v in FLAGS[k] for k, values in VOCAB.items() for v in values], float) / len(FLAGS)


def segment_geometry(a, b, centers):
    """Signed projection, line distance squared and segment length for each segment/centre pair."""
    vec = b - a
    lengths = np.linalg.norm(vec, axis=1, keepdims=True)
    delta = centers - a[:, None, :]
    projected = np.einsum("ijk,ik->ij", delta, vec) / np.maximum(lengths, 1e-12)
    perp2 = np.maximum(0.0, np.einsum("ijk,ijk->ij", delta, delta) - projected**2)
    return projected, perp2, lengths


def clearance(a, b, discs):
    p, d2, lengths = segment_geometry(a, b, discs[:, :2])
    ends = p - np.clip(p, 0, lengths)
    return (np.sqrt(d2 + ends**2) - discs[:, 2] - RADIUS).min(axis=1)


def zone_lengths(a, b, centers):
    """Exact chord length inside each disk, clipped to this segment's endpoints."""
    p, d2, lengths = segment_geometry(a, b, centers)
    half = np.sqrt(np.maximum(0.0, ZONE**2 - d2))
    return np.maximum(0.0, np.minimum(lengths, p + half) - np.maximum(0.0, p - half))


def context(points, profiles, start, goal):
    # Only other objects contribute. Flying to or from the task item is intentional.
    ids = [i for i, p in enumerate(points) if dist(p, start) > 1e-6 and dist(p, goal) > 1e-6]
    fields = np.asarray([encode(profiles[i].fields) for i in ids], float).reshape(-1, SEMANTIC_DIM)
    return np.asarray(points, float).reshape(-1, 2)[ids], fields


def exposure(path, points, profiles, start, goal):
    centers, fields = context(points, profiles, start, goal)
    xy = np.asarray(path)
    return float(zone_lengths(xy[:-1], xy[1:], centers).sum(axis=0) @ (fields @ WEIGHTS))


# Preserve the original 52 columns for warm-starting the route network.
BUDGET_FEATURES = FEATURES + SEMANTIC_DIM + 14


def flight_seconds(distance):
    """Lower bound at cruise speed, rounded up to a tracker tick."""
    return np.ceil(distance / (SPEED * DT) - 1e-10) * DT


@dataclass(frozen=True)
class LegResources:
    seconds: float
    energy: float
    loaded: bool
    reserve_s: float
    reserve_e: float
    item: np.ndarray

    @property
    def power(self):
        return LOADED_POWER if self.loaded else EMPTY_POWER

    @classmethod
    def from_world(cls, env, start, goal, semantics):
        # Reserve the necessary operations after arrival, including a direct
        # loaded return. Actual ORCA time is settled by DroneCleanupEnv.step.
        empty = loaded = 0.0
        target = None
        if goal != HOME:
            target = goal
            empty = DURATIONS[DOWN] + DURATIONS[GRAB]
            loaded = DURATIONS[UP] + flight_seconds(dist(metres(goal), metres(HOME))) + DURATIONS[DROP]
        elif env.carrying:
            target = start
            loaded = DURATIONS[DROP]
        fields = np.zeros(SEMANTIC_DIM, np.float32)
        if semantics and target in env.points:
            fields = encode(env.profiles[env.points.index(target)].fields)
        return cls(
            env.budget.seconds - env.elapsed,
            env.battery,
            env.carrying,
            empty + loaded,
            EMPTY_POWER * empty + LOADED_POWER * loaded,
            fields,
        )


class Waypoints:
    """One planning episode. The mask rules out unsafe edges, never chooses a route."""

    def __init__(
        self,
        start,
        goal,
        discs,
        points,
        profiles,
        semantics=True,
        bounds=None,
        resources=None,
        *,
        observed=None,
        nodes=None,
    ):
        self.resources = resources
        self.planned_s = 0.0
        self.goal = np.asarray(goal, float)
        self.pos = np.asarray(start, float)
        self.discs = np.asarray(discs, float)
        if observed is None:
            self.centers, self.fields = context(points, profiles, start, goal)
        else:
            self.centers, self.fields = observed
        self.semantics = semantics
        self.path = [tuple(start)]
        if nodes is not None:
            self.nodes = np.vstack((self.goal, nodes))
        else:
            delta = self.goal - self.pos
            normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
            offsets = self.pos + OFFSETS[:, :1] * delta + OFFSETS[:, 1:] * normal
            rings = self.discs[:, None, :2] + (self.discs[:, 2, None, None] + RADIUS + MARGIN + 1.0) * RING
            self.nodes = np.vstack([self.goal, rings.reshape(-1, 2), offsets])
        self.visited = np.zeros(len(self.nodes), bool)
        low, high = bounds if bounds is not None else (CELL / 2, CELL * (SIZE - 0.5))
        self.inside = ((self.nodes >= np.asarray(low) - 1e-8) & (self.nodes <= np.asarray(high) + 1e-8)).all(
            axis=1
        )
        goals = np.broadcast_to(self.goal, self.nodes.shape)
        self.left = np.linalg.norm(self.nodes - goals, axis=1)
        self.ahead = clearance(self.nodes, goals, self.discs)
        self.remaining_zones = zone_lengths(self.nodes, goals, self.centers)
        self.next_fields = self.remaining_zones @ self.fields
        self.reached = False
        self.risk = 0.0
        self.length = 0.0
        self.obs = self.observe()

    def observe(self):
        starts = np.broadcast_to(self.pos, self.nodes.shape)
        self.travel = np.linalg.norm(self.nodes - starts, axis=1)
        self.direct = np.linalg.norm(self.goal - self.pos)
        gap = clearance(starts, self.nodes, self.discs)
        self.mask = self.inside & ~self.visited & (self.travel > 1e-6) & (gap >= MARGIN)
        edge_zones = zone_lengths(starts, self.nodes, self.centers)
        self.edge_fields = edge_zones @ self.fields
        obs = np.zeros((len(self.nodes), FEATURES), np.float32)
        obs[:, :GEOMETRY] = np.column_stack(
            (
                self.travel / 50,
                self.left / 50,
                (self.travel + self.left - self.direct) / 8,
                self.left < 1e-6,
                self.ahead >= MARGIN,
                np.clip(self.ahead / 4, -2, 1),
                np.minimum(gap / 4, 1),
                np.full(len(self.nodes), self.direct / 50),
            )
        )
        if self.semantics:
            # Exposure-weighted *raw one-hot fields*, not the reward weights.
            obs[:, GEOMETRY:] = np.hstack((self.edge_fields, self.next_fields)) / 6
        elif self.resources is None:
            # Keep the same zone locations and total intersections; remove all field identities.
            obs[:, GEOMETRY] = edge_zones.sum(axis=1) / 6
            obs[:, GEOMETRY + SEMANTIC_DIM] = self.remaining_zones.sum(axis=1) / 6
        if self.resources is not None:
            obs = self.budget_observation(obs, edge_zones)
        return {"edges": obs, "mask": self.mask.astype(np.int8)}

    def budget_observation(self, obs, edge_zones):
        r = self.resources
        seconds = max(0.0, r.seconds - self.planned_s)
        energy = max(0.0, r.energy - self.planned_s * r.power)
        self.edge_seconds = flight_seconds(self.travel)
        eta = self.edge_seconds + flight_seconds(self.left)
        slack_s = seconds - eta - r.reserve_s
        slack_e = energy - r.power * eta - r.reserve_e
        feasible = (slack_s >= -1e-9) & (slack_e >= -1e-9)
        # Preserve a return option when the conservative reserve is no longer
        # attainable. The tracker always enforces the actual hard limits.
        if (self.mask & feasible).any():
            self.mask &= feasible
        else:
            reachable = (eta <= seconds + 1e-9) & (eta * r.power <= energy + 1e-9)
            if (self.mask & reachable).any():
                self.mask &= reachable
        n = len(self.nodes)
        result = np.empty((n, BUDGET_FEATURES), dtype=np.float32)
        result[:, :FEATURES] = obs
        result[:, FEATURES : FEATURES + SEMANTIC_DIM] = r.item
        result[:, FEATURES + SEMANTIC_DIM :] = np.column_stack(
            (
                np.full(n, seconds / HORIZON),
                np.full(n, energy / BATTERY),
                np.full(n, r.loaded),
                np.full(n, (LIMIT + 1 - len(self.path)) / LIMIT),
                self.edge_seconds / 10,
                self.edge_seconds * r.power / 4,
                np.clip(slack_s / 10, -2, 2),
                np.clip(slack_e / 4, -2, 2),
                feasible,
                eta / 10,
                np.full(n, r.reserve_s / 25),
                np.full(n, r.reserve_e / 10),
                edge_zones.sum(axis=1) / 6,
                self.remaining_zones.sum(axis=1) / 6,
            )
        )
        return result

    def advance(self, action):
        if not 0 <= action < len(self.nodes) or not self.mask[action]:
            return -8.0, True, False
        step_risk = float(self.edge_fields[action] @ WEIGHTS)
        if self.resources is not None:
            self.planned_s += float(self.edge_seconds[action])
        self.risk += step_risk
        self.length += self.travel[action]
        self.visited[action] = True
        self.pos = self.nodes[action]
        self.path.append(tuple(self.pos))
        self.reached = bool(self.left[action] < 1e-6)
        # Potential shaping: progress minus length and simulated exposure, in metres.
        reward = (self.direct - self.left[action] - self.travel[action] - RISK_COST * step_risk) / 5 - 0.05
        if self.reached:
            return float(reward + 4), True, False
        self.obs = self.observe()
        dead = not self.mask.any()
        timeout = len(self.path) - 1 >= LIMIT and not dead
        return float(reward - 6 * (dead or timeout)), dead, timeout


def problem(env, start, goal, semantics, *, budgeted=False):
    return Waypoints(
        metres(start),
        metres(goal),
        env.nav.discs,
        list(map(metres, env.points)),
        env.profiles,
        semantics,
        env.nav.bounds,
        LegResources.from_world(env, start, goal, semantics) if budgeted else None,
    )


class WaypointEnv(gym.Env):
    def __init__(self, semantics=True, *, urban=False):
        self.world = DroneCleanupEnv(urban=urban)
        count = 1 + len(OBSTACLES) * len(RING) + len(OFFSETS) if urban else ACTIONS
        self.semantics = semantics
        self.action_space = spaces.Discrete(count)
        self.observation_space = spaces.Dict(
            {
                "edges": spaces.Box(-50.0, 50.0, (count, FEATURES), np.float32),
                "mask": spaces.MultiBinary(count),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.world.reset(seed=int(self.np_random.integers(1_000_000, 2**31)))
        target = int(self.np_random.integers(N))
        # Include return and inter-object legs for use in complete missions.
        start = HOME
        goal = self.world.points[target]
        mode = self.np_random.random()
        if mode < 0.2:
            start, goal = goal, start
        elif mode < 0.4:
            start = self.world.points[(target + int(self.np_random.integers(1, N))) % N]
        self.route = problem(self.world, start, goal, self.semantics)
        return self.route.obs, {}

    def step(self, action):
        r, done, timeout = self.route.advance(int(action))
        obs = self.route.observe() if done else self.route.obs
        return obs, r, done, timeout, {"arrived": bool(self.route.reached)}


class RouteActor(nn.Module):
    def __init__(self, features=FEATURES):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(features, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1)
        )

    def forward(self, obs, state=None, info=None):
        x = torch.as_tensor(obs["edges"], dtype=torch.float32)
        mask = torch.as_tensor(obs["mask"], dtype=torch.bool)
        logits = self.score(x).squeeze(-1)
        return logits.masked_fill(~mask, -1e9).softmax(-1), state


class RoutePolicy:
    def __init__(self, actor, semantics, *, budgeted=False):
        self.budgeted = budgeted
        self.actor = actor
        self.semantics = semantics

    @classmethod
    def load(cls, checkpoint):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data.get("model") not in ("waypoints-v1", "waypoints-budget-v2"):
            raise ValueError("Expected a waypoint PPO checkpoint from train_route")
        budgeted = data["model"] == "waypoints-budget-v2"
        actor = RouteActor(BUDGET_FEATURES if budgeted else FEATURES)
        actor.load_state_dict(data["actor"])
        return cls(actor.eval(), data["semantics"], budgeted=budgeted)

    @torch.inference_mode()
    def plan(self, env, start, goal):
        route = problem(env, start, goal, self.semantics, budgeted=self.budgeted)
        while route.mask.any():
            probs, _ = self.actor(route.obs)
            _, done, timeout = route.advance(int(probs.argmax()))
            if done or timeout:
                break
        return route
