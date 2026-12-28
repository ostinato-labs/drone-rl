import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import torch

from drone_rl.env import DOWN, DROP, GRAB, HORIZON, RETURN, SKIP, UP, DroneCleanupEnv
from drone_rl.evaluate import act, episode
from drone_rl.planning import HOME, astar
from drone_rl.policy import Actor
from drone_rl.semantics import MOCKS, VOCAB, encode


class MissionTests(unittest.TestCase):
    def setUp(self):
        self.env = DroneCleanupEnv()
        self.obs, _ = self.env.reset(seed=9)

    def test_gym_and_mock_schema(self):
        check_env(gym.make("DroneCleanup-v0").unwrapped)
        for item in MOCKS:
            self.assertEqual(tuple(item.fields), tuple(VOCAB))
            self.assertEqual(encode(item.fields).shape, (22,))
            self.assertEqual(encode(item.fields).sum(), 6)
            self.assertLessEqual(item.success + item.tangle, 1)

    def test_geometry_mode_same_world(self):
        other = DroneCleanupEnv(semantics=False)
        obs, _ = other.reset(seed=9)
        np.testing.assert_array_equal(obs["targets"][:, :4], self.obs["targets"][:, :4])
        self.assertFalse(obs["targets"][:, 4:].any())
        self.assertEqual(other.profiles, self.env.profiles)
        np.testing.assert_array_equal(other.draws, self.env.draws)

    def test_planner_detours(self):
        path = astar((0, 0), (2, 0), {(1, 0)})
        self.assertEqual(len(path), 5)
        self.assertNotIn((1, 0), path)

    def test_delivery_requires_drop_at_home(self):
        env = self.env
        env.draws[0] = 0
        for a in (0, DOWN, GRAB, UP, RETURN):
            self.assertTrue(env.action_mask()[a])
            env.step(a)
            self.assertEqual(env.delivered, 0)
            self.assertFalse(set(env.path) & env.blocked)
        self.assertTrue(env.carrying)
        self.assertEqual(env.pos, HOME)
        obs, reward, _, _, _ = env.step(DROP)
        self.assertGreater(reward, 9)
        self.assertEqual(env.delivered, 1)
        self.assertFalse(env.carrying)
        self.assertFalse(obs["mask"][0])

    def test_mask_and_failure(self):
        env = self.env
        _, reward, _, _, info = env.step(DROP)
        self.assertEqual(info["event"], "invalid")
        self.assertLess(reward, 0)
        env.step(0)
        env.step(SKIP)
        self.assertFalse(env.action_mask()[0])
        env.step(1)
        env.step(DOWN)
        item = env.profiles[1]
        env.draws[1] = item.success + item.tangle / 2
        obs, reward, _, _, _ = env.step(GRAB)
        self.assertTrue(obs["mask"][UP])
        self.assertEqual(env.tangles, 1)
        self.assertLess(reward, -3)
        self.assertFalse(env.carrying)

    def test_incomplete_operations(self):
        env = self.env
        env.battery = .0001
        _, _, terminated, truncated, _ = env.step(0)
        self.assertTrue(terminated and not truncated)
        self.assertEqual(env.pos, HOME)
        env.reset(seed=9)
        env.elapsed = HORIZON - 1
        env.carrying = True
        _, _, terminated, truncated, _ = env.step(DROP)
        self.assertTrue(truncated and not terminated)
        self.assertEqual(env.delivered, 0)

    def test_policy_actions_and_seeded_baseline(self):
        actor = Actor()
        obs = self.obs
        for _ in range(80):
            a = act(actor, obs)
            self.assertTrue(obs["mask"][a])
            obs, _, term, trunc, _ = self.env.step(a)
            self.assertTrue(self.env.observation_space.contains(obs))
            if term or trunc:
                break
        self.assertTrue(self.env.done)
        self.assertEqual(episode(self.env, None, 17), episode(self.env, None, 17))
