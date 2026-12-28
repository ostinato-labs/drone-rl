"""Full-episode waypoint training with the same frozen task policy and tracker as inference."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .env import N, RETURN, DroneCleanupEnv
from .evaluate import act
from .objectives import RewardWeights, SCENARIOS
from .planning import HOME
from .urban import OBSTACLES
from .waypoints import BUDGET_FEATURES, OFFSETS, RING, problem

# Route shaping is additional to the unmodified task return. It is never used
# to change pickup outcomes, the reported KPIs or the selection of test layouts.
SHAPING = {"excess_m": 0.14, "exposure_m": 0.12, "waypoint": 0.05, "interrupted": 3.0}


class MissionWaypoints(gym.Env):
    """One action chooses one edge. One episode spans all sorties of the drone."""

    def __init__(self, task, semantics=True, *, budgets=SCENARIOS, weights=RewardWeights()):
        self.task = task
        self.semantics = semantics
        self.world = DroneCleanupEnv(
            urban=True,
            planner="ppo",
            route_policy=self,
            semantics=True,
            budget_pool=budgets,
            reward_weights=weights,
        )
        count = 1 + len(OBSTACLES) * len(RING) + len(OFFSETS)
        self.action_space = spaces.Discrete(count)
        self.observation_space = spaces.Dict(
            {
                "edges": spaces.Box(-50, 50, (count, BUDGET_FEATURES), np.float32),
                "mask": spaces.MultiBinary(count),
            }
        )

    def plan(self, env, start, goal):
        # Navigation.fly calls this exactly once per non-empty committed leg.
        # Return the actor's actual edges, with no second plan or grid fallback.
        return self.route

    def _next_leg(self, obs):
        """Roll through pickup, drop and other non-flight actions between waypoint decisions."""
        total = 0.0
        while not self.world.done:
            self.action = act(self.task, obs)
            if self.action < N or (self.action == RETURN and self.world.pos != HOME):
                goal = self.world.points[self.action] if self.action < N else HOME
                self.route = problem(self.world, self.world.pos, goal, self.semantics, budgeted=True)
                if self.route.mask.any():
                    break
                # A start with no legal edge is settled as blocked by the tracker.
            obs, reward, _, _, _ = self.world.step(self.action)
            total += reward
        return total

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Draw only training layouts. The task controller can legally finish
        # without flying, in which case there is no waypoint sample to collect.
        for _ in range(64):
            obs, _ = self.world.reset(seed=int(self.np_random.integers(1_000_000, 2**31)))
            self._next_leg(obs)
            if not self.world.done:
                return self.route.obs, {}
        raise ValueError("No waypoint decisions under the given budgets and task policy")

    def step(self, action):
        route = self.route
        i = int(action)
        if not self.action_space.contains(i):
            raise ValueError("Invalid waypoint index")
        if not route.mask[i]:
            return route.observe(), -8.0, True, False, dict(task_reward=0.0, shaping=-8.0)
        excess = max(0.0, route.travel[i] + route.left[i] - route.direct)
        before = route.risk
        _, stop, limit = route.advance(i)
        shaping = -(
            SHAPING["excess_m"] * excess + SHAPING["exposure_m"] * (route.risk - before) + SHAPING["waypoint"]
        )
        task_reward = 0.0
        if stop or limit:
            obs, task_reward, _, _, info = self.world.step(self.action)
            if info["outcome"] == "interrupted":
                shaping -= SHAPING["interrupted"]
            task_reward += self._next_leg(obs)
        # The waypoint limit ends a failed leg. The observed resource limits
        # end the finite-horizon task, so neither is a time-limit truncation.
        done = self.world.done
        info = dict(task_reward=task_reward, shaping=float(shaping))
        if done:
            info.update(self.world.metrics())
        return (
            self.route.observe() if done else self.route.obs,
            float(task_reward + shaping),
            done,
            False,
            info,
        )
