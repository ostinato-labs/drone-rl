"""Navigation policy, paired evaluation, and six-field isolation checks."""

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import torch

from drone_rl.env import DroneCleanupEnv
from drone_rl.navigation import MARGIN, metres
from drone_rl.planning import HOME, grid_path
from drone_rl.route_compare import aggregate, measure, swap_test
from drone_rl.semantics import MOCKS, VOCAB
from drone_rl.train_route import train
from drone_rl.waypoints import (
    FLAGS,
    GEOMETRY,
    LIMIT,
    RouteActor,
    RoutePolicy,
    clearance,
    exposure,
    problem,
    zone_lengths,
)


class WaypointTests(unittest.TestCase):
    def test_gym_and_legal_mask(self):
        env = gym.make("DroneWaypoints-v0")
        check_env(env.unwrapped)
        obs, _ = env.reset(seed=21)
        route = env.unwrapped.route
        self.assertEqual(obs["edges"].shape, (49, 52))
        legal = obs["mask"].astype(bool)
        x = route.nodes[legal]
        self.assertTrue((clearance(np.broadcast_to(route.pos, x.shape), x, route.discs) >= MARGIN).all())
        probs, _ = RouteActor()(obs)
        self.assertEqual(float(probs.detach().numpy()[~legal].sum()), 0.0)
        env.close()

    def test_zone_integral_and_endpoint_exemptions(self):
        centers = np.array([[0.0, 0.0]])
        a = np.array([[-5.0, 0.0], [-4.0, 4.0], [0.0, 0.0], [1.0, 1.0]])
        b = np.array([[5.0, 0.0], [4.0, 4.0], [0.0, 2.0], [1.0, 1.0]])
        np.testing.assert_allclose(zone_lengths(a, b, centers)[:, 0], [8.0, 0.0, 2.0, 0.0])
        # Highest-risk mock contributes an exact eight-metre chord.
        self.assertEqual(set(FLAGS), set(VOCAB))
        start, goal = (-6.0, 0.0), (6.0, 0.0)
        for path in [[start, goal], [start, (-0.5, 0.0), (1.0, 0.0), goal]]:
            self.assertAlmostEqual(
                exposure(path, [start, (0.0, 0.0), goal], [MOCKS[6]] * 3, start, goal), 8.0
            )

    def test_field_swap_leaves_geometry_and_masks_unchanged(self):
        env = DroneCleanupEnv()
        env.reset(seed=20002)
        goal = env.points[6]
        before = [problem(env, HOME, goal, flag) for flag in [True, False]]
        env.profiles[2], env.profiles[3] = env.profiles[3], env.profiles[2]
        semantic, geometry = [problem(env, HOME, goal, flag) for flag in [True, False]]
        np.testing.assert_array_equal(before[1].obs["edges"], geometry.obs["edges"])
        np.testing.assert_array_equal(before[0].mask, semantic.mask)
        np.testing.assert_array_equal(
            before[0].obs["edges"][:, :GEOMETRY], semantic.obs["edges"][:, :GEOMETRY]
        )
        self.assertFalse(np.array_equal(before[0].obs["edges"], semantic.obs["edges"]))
        env.draws[:] = 1.0
        np.testing.assert_array_equal(problem(env, HOME, goal, True).obs["edges"], semantic.obs["edges"])

    def test_theta_star_reparents_during_search(self):
        start, goal = (0, 0), (5, 2)
        self.assertEqual(grid_path(start, goal, set(), "theta", visible=lambda a, b: True), [start, goal])
        env = DroneCleanupEnv(planner="theta")
        env.reset(seed=20002)
        self.assertFalse(env.nav.visible(HOME, env.points[6]))
        row = measure(env, 20002, 6)
        self.assertEqual(row["event"], "arrived")
        self.assertGreater(len(env.nav.raw_path), 2)
        xy = np.asarray(env.nav.raw_path)
        self.assertTrue((clearance(xy[:-1], xy[1:], np.asarray(env.nav.discs)) >= MARGIN).all())

    def test_no_grid_fallback_on_limit(self):
        class AvoidGoal:
            def __call__(self, obs):
                probs = torch.tensor(obs["mask"], dtype=torch.float)
                probs[0] = 0.0
                return probs, None

        env = DroneCleanupEnv(planner="ppo", route_policy=RoutePolicy(AvoidGoal(), True))
        env.reset(seed=20002)
        with patch("drone_rl.navigation.grid_path", side_effect=AssertionError("PPO invoked search")):
            row = measure(env, 20002, 6)
        self.assertEqual(row["event"], "blocked")
        self.assertEqual(len(env.nav.raw_path) - 1, LIMIT)
        self.assertNotEqual(env.nav.raw_path[-1], metres(env.points[6]))

    def test_means_only_use_common_success(self):
        rows = []
        for key in ("theta", "ppo"):
            for t in (0, 1):
                rows.append(
                    dict(
                        seed=1,
                        target=t,
                        planner=key,
                        event="blocked" if t and key == "ppo" else "arrived",
                        guide_m=10.0,
                        flown_m=10.0 + t,
                        seconds=3.0,
                        exposure_m=2.0,
                        cost_m=14.0,
                        clearance_m=0.5,
                    )
                )
        a, b = aggregate(rows)
        self.assertEqual((a["arrivals"], b["arrivals"]), (2, 1))
        self.assertEqual((a["paired"], b["paired"]), (1, 1))
        self.assertEqual(a["flown_m"], b["flown_m"])
        self.assertIsNone(aggregate([rows[-1]])[0]["seconds"])

    def test_ppo_weight_update_and_rollout(self):
        with TemporaryDirectory() as temp:
            args = Namespace(
                out=Path(temp), seed=42, semantics=True, steps=128, envs=4, batch=32, updates=1, lr=0.0015
            )
            torch.manual_seed(args.seed)
            before = RouteActor().score[0].weight.detach().clone()
            train(args)
            policy = RoutePolicy.load(args.out / "best.pt")
            self.assertTrue(policy.semantics)
            self.assertFalse(torch.equal(before, policy.actor.score[0].weight))
            env = DroneCleanupEnv(planner="ppo", route_policy=policy)
            env.reset(seed=20002)
            with patch("drone_rl.navigation.grid_path", side_effect=AssertionError("PPO invoked search")):
                row = measure(env, 20002, 6)
                swap_test(env, 20002, 6)
            self.assertGreater(row["flown_m"], 0)
            self.assertEqual(env.nav.raw_path[0], metres(HOME))


if __name__ == "__main__":
    unittest.main()
