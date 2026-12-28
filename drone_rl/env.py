"""Single-drone collection, with discrete mission decisions and selectable grid planners."""

from functools import partial
from math import dist

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .navigation import Navigation, SPEED, metres
from .objectives import BATTERY, HORIZON, Budget, metrics
from .urban import can_descend
from .planning import HOME, SIZE
from .semantics import MOCKS, SEMANTIC_DIM, encode

N = 10
DOWN, UP, GRAB, RETURN, DROP, SKIP = range(N, N + 6)
ACTIONS = [f"fly to {i}" for i in range(N)] + ["descend", "ascend", "grab", "return", "drop", "skip"]
DRONE_DIM, TARGET_DIM = 8, 4 + SEMANTIC_DIM
CRUISE, LOW = 8.0, 0.5
EMPTY_POWER, LOADED_POWER = 0.33, 0.40
DURATIONS = {UP: 3.75, DOWN: 3.75, GRAB: 3.0, DROP: 2.0}
LEGACY_REWARDS = {
    "invalid": -1.0,
    "picked up": 1.0,
    "tangled": -3.0,
    "missed": -1.0,
    "skip": -0.1,
    "drop": 10.0,
}


class DroneCleanupEnv(gym.Env):
    """One item per flight. Each target can be attempted or skipped once."""

    def __init__(
        self,
        *,
        semantics=True,
        planner="shortcut",
        route_policy=None,
        urban=False,
        budget=Budget(),
        reward_weights=None,
        budget_pool=(),
    ):
        self.default_budget = self.budget = budget
        self.budget_pool = tuple(budget_pool)
        self.reward_weights = reward_weights
        self.urban = urban
        self.route_policy = route_policy
        self.planner = planner
        self.semantics = semantics
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Dict(
            {
                "drone": spaces.Box(0, 1, (DRONE_DIM,), np.float32),
                "targets": spaces.Box(-1, 1, (N, TARGET_DIM), np.float32),
                "mask": spaces.MultiBinary(len(ACTIONS)),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.budget = self.default_budget
        if self.budget_pool:
            # Separate budget sampling from the environment RNG so the layout and
            # outcome draws are identical for a given scene seed across all limits.
            if seed is not None or not hasattr(self, "_budget_rng"):
                self._budget_rng = np.random.default_rng(seed)
            self.budget = self.budget_pool[self._budget_rng.integers(len(self.budget_pool))]
        plan = None
        if self.planner == "ppo":
            if self.route_policy is None:
                raise ValueError("Pass route_policy=RoutePolicy.load(...) for planner='ppo'")
            plan = partial(self.route_policy.plan, self)
        self.nav = Navigation(rng, self.budget.seconds, self.planner, plan, urban=self.urban)
        self.blocked = self.nav.blocked
        cells = [
            (x, y)
            for x in range(SIZE)
            for y in range(SIZE)
            if (x, y) not in self.blocked
            and (x, y) != HOME
            and (not self.urban or can_descend(*metres((x, y))))
        ]
        self.points = []
        for index in rng.permutation(len(cells)):
            x, y = cells[index]
            if all((x - i) ** 2 + (y - j) ** 2 >= 5 for i, j in [HOME, *self.points]):
                self.points.append((x, y))
                if len(self.points) == N:
                    break
        self.profiles = [MOCKS[i] for i in rng.choice(len(MOCKS), N, replace=False)]
        # Paired evaluations see the same outcome for each target regardless of visit order.
        self.draws = rng.random(N)
        self.targets = np.zeros((N, TARGET_DIM), np.float32)
        if self.semantics:
            self.targets[:, 4:] = np.stack([encode(p.fields) for p in self.profiles])
        self.available = np.ones(N, dtype=bool)
        self.pos, self.z = HOME, CRUISE
        self.selected = None
        self.carrying = False
        self.elapsed, self.battery = 0.0, self.budget.energy
        self.legs = self.arrivals = 0
        self.delivered = self.attempts = self.tangles = self.collisions = 0
        self.path = [HOME]
        self.done = False
        return self._obs(), self._info("ready")

    def can_deliver(self, source, target):
        """Necessary lower bound only. Obstacles and ORCA can increase actual time."""
        empty = dist(metres(source), metres(target)) / SPEED + DURATIONS[DOWN] + DURATIONS[GRAB]
        loaded = DURATIONS[UP] + dist(metres(target), metres(HOME)) / SPEED + DURATIONS[DROP]
        return (
            self.elapsed + empty + loaded <= self.budget.seconds + 1e-9
            and EMPTY_POWER * empty + LOADED_POWER * loaded <= self.battery + 1e-9
        )

    def action_mask(self):
        mask = np.zeros(len(ACTIONS), dtype=np.int8)
        if self.z == LOW:
            mask[GRAB if self.selected is not None else UP] = 1
        elif self.carrying:
            mask[DROP if self.pos == HOME else RETURN] = 1
        elif self.selected is not None:
            mask[SKIP] = 1
            mask[DOWN] = self.reward_weights is None or self.can_deliver(self.pos, self.pos)
        else:
            mask[:N] = self.available
            if self.reward_weights is not None:
                for i in np.flatnonzero(self.available):
                    mask[i] = self.can_deliver(self.pos, self.points[i])
            if self.pos != HOME or not mask[:N].any():
                mask[RETURN] = 1
        return mask

    def _obs(self):
        drone = np.array(
            [
                self.pos[0] / SIZE,
                self.pos[1] / SIZE,
                self.z / CRUISE,
                self.battery / BATTERY,
                (self.budget.seconds - self.elapsed) / HORIZON,
                self.carrying,
                self.pos == HOME,
                self.available.mean(),
            ],
            np.float32,
        )
        targets = self.targets.copy()
        delta = (np.asarray(self.points) - self.pos) / SIZE
        targets[:, :2] = delta
        targets[:, 2] = np.linalg.norm(delta, axis=1) / np.sqrt(2)
        targets[:, 3] = self.available
        return {"drone": drone, "targets": targets, "mask": self.action_mask()}

    def metrics(self):
        return metrics(
            self.delivered,
            self.budget.energy - self.battery,
            self.tangles,
            self.attempts,
            self.arrivals,
            self.legs,
        )

    def _info(self, event):
        return dict(
            event=event,
            delivered=self.delivered,
            attempts=self.attempts,
            collisions=self.collisions,
            tangles=self.tangles,
            seconds=self.elapsed,
            energy=self.budget.energy - self.battery,
            arrivals=self.arrivals,
            legs=self.legs,
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset() before starting another mission")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action index {action}")
        action = int(action)
        valid = bool(self.action_mask()[action])
        self.path = [self.pos]
        power = LOADED_POWER if self.carrying else EMPTY_POWER
        budget = min(self.budget.seconds - self.elapsed, self.battery / power)
        nav_event, nav_reward = None, 0.0
        if valid and (action < N or action == RETURN):
            goal = self.points[action] if action < N else HOME
            self.path, seconds, nav_reward, nav_event = self.nav.fly(self.pos, goal, budget, self.elapsed)
            if self.pos != goal:
                self.legs += 1
                self.arrivals += int(nav_event == "arrived")
        else:
            seconds = DURATIONS.get(action, 1.0)

        used = min(seconds, budget)
        self.battery = max(0.0, self.battery - power * used)
        self.elapsed = min(self.budget.seconds, self.elapsed + used)
        terminated = truncated = False
        event = ACTIONS[action]
        if nav_event in ("collision", "blocked"):
            self.pos, event, terminated = self.path[-1], nav_event, True
            self.collisions += int(event == "collision")
        elif used + 1e-9 < seconds or nav_event == "budget":
            event = "interrupted"
            self.pos = self.path[-1]
        elif not valid:
            event = "invalid"
        elif action < N:
            self.selected = action
            self.pos = self.points[action]
        elif action == DOWN:
            self.z = LOW
        elif action == UP:
            self.z = CRUISE
        elif action == GRAB:
            i = self.selected
            self.attempts += 1
            profile = self.profiles[i]
            if self.draws[i] < profile.success:
                self.carrying = True
                event = "picked up"
            elif self.draws[i] < profile.success + profile.tangle:
                self.tangles += 1
                event = "tangled"
            else:
                event = "missed"
            self.available[i] = False
            self.selected = None
        elif action == SKIP:
            self.available[self.selected] = False
            self.selected = None
        elif action == RETURN:
            self.pos = HOME
            terminated = not self.carrying
        elif action == DROP:
            self.delivered += 1
            self.carrying = False
            terminated = not self.available.any()

        # Keep the action result even when it coincides with the exact deadline.
        outcome = event
        if not terminated and self.battery < 1e-8:
            terminated, event = True, "battery empty"
        elif not terminated and self.elapsed >= self.budget.seconds - 1e-8:
            # In the finite-horizon MDP the clock is observed and running out
            # ends the task. Keep the legacy time-limit wrapper semantics.
            terminated = self.reward_weights is not None
            truncated, event = not terminated, "timeout"
        self.done = terminated or truncated
        info = self._info(event)
        info["outcome"] = outcome
        if self.reward_weights is not None:
            terms = self.reward_weights.terms(outcome, used, used * power)
            reward = sum(terms.values())
            info["reward_terms"] = terms
        else:
            reward = nav_reward - 0.04 * used * power + LEGACY_REWARDS.get(outcome, 0.0)
            if event in ("battery empty", "timeout"):
                reward -= 4
        return self._obs(), reward, terminated, truncated, info
