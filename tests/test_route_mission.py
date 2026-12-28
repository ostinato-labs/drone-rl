"""Check the full-mission training interface and planner-only controls."""

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gymnasium.utils.env_checker import check_env
import numpy as np
import torch

from drone_rl.env import DROP, DURATIONS, EMPTY_POWER, LOADED_POWER, DroneCleanupEnv
from drone_rl.evaluate import episode
from drone_rl.objectives import BATTERY, HORIZON, PRIMARY, RewardWeights
from drone_rl.planning import HOME
from drone_rl.policy import Actor
from drone_rl.route_benchmark import evaluate_group
from drone_rl.route_mission import MissionWaypoints
from drone_rl.semantics import SEMANTIC_DIM, VOCAB, encode
from drone_rl.train_route import budget_actor, train
from drone_rl.waypoints import BUDGET_FEATURES, FEATURES, GEOMETRY, RouteActor, RoutePolicy, problem


class ShortEdges:
    def __call__(self, obs):
        x = torch.tensor(obs["edges"])
        cost = x[:, 2] + x[:, 1] - 2 * x[:, 4] - 10 * x[:, 3]
        return (-cost).masked_fill(~torch.tensor(obs["mask"], dtype=torch.bool), -1e9).softmax(-1), None


class RouteBudgetTests(unittest.TestCase):
    def setUp(self):
        self.env = DroneCleanupEnv(urban=True, budget=PRIMARY, reward_weights=RewardWeights())
        self.env.reset(seed=20012)
        self.goal = self.env.points[0]

    def route(self, enabled=True):
        return problem(self.env, HOME, self.goal, enabled, budgeted=True)

    def test_goal_fields_and_blind_control(self):
        route, blind = self.route(), self.route(False)
        fields = route.obs["edges"][0, FEATURES : FEATURES + SEMANTIC_DIM]
        np.testing.assert_array_equal(fields, encode(self.env.profiles[0].fields))
        self.assertEqual(fields.sum(), len(VOCAB))
        self.assertEqual(route.obs["edges"].shape, (193, BUDGET_FEATURES))
        self.assertFalse(blind.obs["edges"][:, GEOMETRY : FEATURES + SEMANTIC_DIM].any())
        self.env.draws[:] = 0
        np.testing.assert_array_equal(self.route().obs["edges"], route.obs["edges"])
        self.env.profiles = self.env.profiles[::-1]
        self.assertFalse(np.array_equal(self.route().obs["edges"], route.obs["edges"]))
        np.testing.assert_array_equal(self.route(False).obs["edges"], blind.obs["edges"])
        np.testing.assert_array_equal(self.route().mask, route.mask)

    def test_remaining_resources_and_loaded_drop(self):
        route = self.route()
        j = FEATURES + SEMANTIC_DIM
        index = int(np.flatnonzero(route.mask & (route.left > 1e-6))[0])
        edge = route.edge_seconds[index]
        route.advance(index)
        np.testing.assert_allclose(
            route.obs["edges"][0, j : j + 3],
            [(PRIMARY.seconds - edge) / HORIZON, (PRIMARY.energy - edge * EMPTY_POWER) / BATTERY, 0],
        )
        self.env.carrying = True
        self.env.elapsed = 18.5
        self.env.battery = 23
        loaded = problem(self.env, self.goal, HOME, True, budgeted=True)
        self.assertEqual(loaded.resources.reserve_s, DURATIONS[DROP])
        self.assertAlmostEqual(loaded.resources.reserve_e, DURATIONS[DROP] * LOADED_POWER)
        self.assertEqual(loaded.resources.power, LOADED_POWER)
        np.testing.assert_allclose(loaded.obs["edges"][0, j : j + 3], [101.5 / HORIZON, 0.23, 1])
        np.testing.assert_array_equal(loaded.resources.item, route.resources.item)

    def test_deadline_and_charge_masks(self):
        for charge in [False, True]:
            self.env.reset(seed=20012)
            r = self.route()
            durations = r.edge_seconds + np.ceil(r.left / 1.25 - 1e-10) * 0.25
            shortest = min(durations[r.mask])
            if charge:
                self.env.battery = shortest * EMPTY_POWER + r.resources.reserve_e
            else:
                self.env.elapsed = PRIMARY.seconds - shortest - r.resources.reserve_s
            tight = self.route()
            self.assertGreater(r.mask.sum(), tight.mask.sum())
            np.testing.assert_array_equal(tight.mask, r.mask & (durations == shortest))

    def test_frozen_task_and_inference_match(self):
        # Both execution paths must pay for exactly the same tracked legs and
        # non-flight actions. A single extra plan or double charge breaks this.
        policy = ShortEdges()
        training = MissionWaypoints(None, budgets=(PRIMARY,))
        check_env(training, skip_render_check=True)
        deploy = DroneCleanupEnv(
            urban=True,
            planner="ppo",
            budget=PRIMARY,
            reward_weights=RewardWeights(),
            route_policy=RoutePolicy(policy, True, budgeted=True),
        )
        with patch("drone_rl.navigation.grid_path", side_effect=AssertionError("unexpected grid search")):
            for seed in [2, 5, 16]:
                obs, _ = training.reset(seed=seed)
                expected_seed = int(np.random.default_rng(seed).integers(1_000_000, 2**31))
                total = 0.0
                for _ in range(200):
                    self.assertTrue(training.observation_space.contains(obs))
                    obs, reward, done, trunc, info = training.step(int(policy(obs)[0].argmax()))
                    total += info["task_reward"]
                    self.assertAlmostEqual(reward, info["task_reward"] + info["shaping"])
                    self.assertFalse(trunc)
                    if done:
                        break
                self.assertTrue(done)
                result = episode(deploy, None, expected_seed)
                self.assertAlmostEqual(total, result["reward"])
                self.assertEqual(training.world.metrics(), deploy.metrics())
                self.assertEqual(training.world.elapsed, deploy.elapsed)
                self.assertLessEqual(deploy.elapsed, PRIMARY.seconds)
                self.assertLessEqual(PRIMARY.energy - deploy.battery, PRIMARY.energy)

    def test_tianshou_finetuning_and_group(self):
        torch.manual_seed(13)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(
                out=root,
                warm_start=root / "old.pt",
                task_checkpoint=root / "task.pt",
                steps=32,
                envs=2,
                updates=1,
                seed=7,
                scene="urban",
                budgeted=True,
                semantics=True,
                batch=16,
                lr=0.0007,
                episodes=2,
            )
            torch.save(
                dict(model="waypoints-v1", actor=RouteActor().state_dict(), semantics=True), args.warm_start
            )
            torch.save(dict(actor=Actor().state_dict(), semantics=True), args.task_checkpoint)
            original = budget_actor(args.warm_start).score[0].weight.detach()
            self.assertFalse(original[:, FEATURES:].any())
            with patch("drone_rl.train_route.validate_mission", return_value=dict(reward=1.0)):
                train(args)
            args.ppo = root / "best.pt"
            planner = RoutePolicy.load(args.ppo)
            self.assertTrue(planner.budgeted and planner.semantics)
            self.assertTrue(planner.actor.score[0].weight[:, FEATURES:].detach().any())
            rows, grouped, failures = evaluate_group((PRIMARY, "ppo", args))
            self.assertEqual(len(failures), grouped["legs"] - grouped["arrivals"])
            self.assertEqual(grouped["episodes"], 2)
            self.assertEqual(grouped["delivered"], sum(r["delivered"] for r in rows))
            self.assertEqual(grouped["task"], "semantic")
            self.assertEqual(grouped["planner"], "ppo")
            args.ppo = args.warm_start
            with self.assertRaises(ValueError):
                evaluate_group((PRIMARY, "ppo", args))
