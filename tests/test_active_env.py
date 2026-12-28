"""Behavioral checks for the active single-UAV experiment, independent of checkpoint data."""

import unittest
import numpy as np
from gymnasium.utils.env_checker import check_env

from drone_rl.active import controls, schema as s
from drone_rl.active.benchmark import mission, summarize, paired
from drone_rl.active.env import ActiveEnv, pickup_probabilities, view_fields, EDGE, EDGE_WIDTH
from drone_rl.objectives import Budget
from drone_rl.semantics import MOCKS, encode


class ActiveMissionTests(unittest.TestCase):
    def test_gym_and_budget(self):
        check_env(ActiveEnv(), skip_render_check=True)
        for b in [Budget(0.01, 40), Budget(40, 0.01)]:
            env = ActiveEnv(budget=b)
            obs, _ = env.reset(seed=18)
            self.assertEqual(list(np.flatnonzero(obs["mask"])), [s.END])
            _, _, terminated, truncated, info = env.step(0)
            self.assertTrue(terminated and not truncated)
            self.assertEqual(info["delivered"], 0)
            self.assertAlmostEqual(info["seconds"], min(b.seconds, b.energy / 0.33))
            self.assertLessEqual(info["energy"], b.energy)

    def test_hidden_world_not_leaked(self):
        env = ActiveEnv()
        obs, _ = env.reset(seed=40000)
        self.assertGreater(env.seen.sum(), 0)
        self.assertLess(env.seen.sum(), s.N)
        # Change all simulator-only information including the unobserved
        # trajectory and side labels. Neither mask nor policy input can change.
        env.tracks[:, ~env.seen, :] = 25.0
        env.draws[:] = 0.999
        env.open_sides[:] = (env.open_sides + 1) % 4
        for i in np.flatnonzero(~env.seen):
            env.profiles[i] = MOCKS[0]
            self.assertFalse(obs["mask"][s.LOOK + i])
            self.assertFalse(obs["mask"][s.PICK + 4 * i : s.PICK + 4 * i + 4].any())
        for key, value in env._observe().items():
            np.testing.assert_array_equal(obs[key], value)

    def test_active_inspection_exposes_orientation_once(self):
        env = ActiveEnv()
        obs, _ = env.reset(seed=40007)
        i = int(np.flatnonzero(obs["mask"][s.LOOK : s.PICK])[0])
        j = s.PICK + 4 * i
        self.assertFalse(obs["options"][j : j + 4, s.OPEN].any())
        obs, reward, _, _, info = env.step(s.LOOK + i)
        self.assertFalse(obs["mask"][s.LOOK + i])
        self.assertEqual(info["inspected"], 1)
        self.assertLess(reward, 0)
        self.assertGreater(info["energy"], 0)
        self.assertGreater(info["seconds"], 0)
        self.assertEqual(obs["options"][j + env.open_sides[i], s.OPEN], 1.0)
        self.assertEqual(obs["options"][j : j + 4, s.OPEN].sum(), 1.0)

    def test_directional_information_and_risk(self):
        target = MOCKS[0]
        yes = view_fields(target, True, 3, 3)
        unknown = view_fields(target, True, 0, 3)
        np.testing.assert_array_equal(yes, encode(target.fields))
        np.testing.assert_array_equal(unknown[EDGE : EDGE + EDGE_WIDTH], [0.0, 0.0, 1.0])
        aligned = pickup_probabilities(target, 3, 3)
        reverse = pickup_probabilities(target, 3, 1)
        self.assertGreater(aligned[0], reverse[0])
        self.assertLess(aligned[1], reverse[1])
        for profile in MOCKS:
            for side in range(4):
                p, q = pickup_probabilities(profile, 0, side)
                self.assertTrue(min(p, q) >= 0 and p + q <= 1)

    def test_grab_without_complete_drop_never_counts(self):
        env = ActiveEnv()
        obs, _ = env.reset(seed=40007)
        i = int(np.flatnonzero(obs["mask"][s.LOOK : s.PICK])[0])
        env.step(s.LOOK + i)
        env.draws[i] = 0.0
        # Change the available deadline after planning, so the test can
        # exercise interruption during return without bypassing the controller.
        env.budget = Budget(env.elapsed + 13.5, 40)
        _, _, term, _, info = env.step(s.PICK + 4 * i + int(env.open_sides[i]))
        self.assertTrue(term)
        self.assertEqual(info["attempts"], 1)
        self.assertEqual(info["delivered"], 0)
        self.assertEqual(info["reward_terms"]["delivery"], 0.0)

    def test_memory_and_matched_drift(self):
        a, b = ActiveEnv(), ActiveEnv(semantics=False, active=False, planner="astar8")
        a.reset(seed=40000)
        b.reset(seed=40000)
        for attr in ["initial_points", "tracks", "draws", "open_sides"]:
            np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
        self.assertEqual(a.profiles, b.profiles)
        first = a.seen.copy()
        a.step(7)
        self.assertTrue(a.seen[first].all())
        self.assertGreater(a.seen.sum(), first.sum())
        np.testing.assert_array_equal(a.points_at(50.15), b.points_at(50.15))
        self.assertFalse(np.array_equal(a.points_at(0.0), a.points_at(50.15)))

    def test_rollout_totals_and_trace_invariance(self):
        for planner in (controls.nearest, controls.greedy, controls.mpc):
            env = ActiveEnv(record=True)
            a = mission(env, planner, 40201)
            b = mission(ActiveEnv(), planner, 40201)
            self.assertEqual(a, b)
            self.assertTrue(np.all(np.diff([r["t"] for r in env.trace]) > 0))
            self.assertAlmostEqual(a["reward"], sum(v for k, v in a.items() if k.startswith("reward_")))
            self.assertEqual(a["delivered"], env.trace[-1]["delivered"])
            self.assertLessEqual(a["seconds"], env.budget.seconds)
            self.assertLessEqual(a["energy"], env.budget.energy)
            self.assertLessEqual(a["tangles"] + a["delivered"], a["attempts"])
            self.assertLessEqual(a["arrivals"], a["legs"])
            self.assertLessEqual(a["inspected"], a["scans"])

    def test_pooled_rates_and_differences(self):
        a = mission(ActiveEnv(), controls.nearest, 40000)
        b = mission(ActiveEnv(), controls.nearest, 40001)
        summary = summarize([a, b])
        self.assertAlmostEqual(
            summary["per_100"], 100 * (a["delivered"] + b["delivered"]) / (a["energy"] + b["energy"])
        )
        rows = [dict(method=m, **r) for m in ("active", "passive") for r in (a, b)]
        for metric in paired(rows, samples=16):
            self.assertEqual(metric["delta"], 0.0)
            self.assertEqual(metric["lower"], 0.0)
            self.assertEqual(metric["upper"], 0.0)
