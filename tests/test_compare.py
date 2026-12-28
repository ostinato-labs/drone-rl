"""Paired mock missions, grid shortest paths and X2 tracking regressions."""

import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from drone_rl.compare import clearance, compare, distance, leg_result
from drone_rl.env import DroneCleanupEnv, N, SKIP
from drone_rl.evaluate import POLICIES, WRAP, act, load_policy
from drone_rl.navigation import DT, RADIUS, SPEED, metres
from drone_rl.planning import HOME, PLANNERS, grid_path, turns
from drone_rl.policy import Actor


class PlannerTests(unittest.TestCase):
    def test_grid_costs_and_no_corner_cutting(self):
        for name in PLANNERS:
            with self.subTest(planner=name):
                path = grid_path((0, 0), (3, 2), set(), name)
                cost = 1 + 2 * np.sqrt(2) if name in ("astar8", "dijkstra8") else 5
                self.assertAlmostEqual(distance(path), cost)
                self.assertAlmostEqual(distance([path[0], *turns(path)]), cost)
                self.assertEqual(grid_path((0, 0), (0, 0), set(), name), [(0, 0)])
                self.assertEqual(grid_path((0, 0), (1, 1), {(1, 0)}, name), [(0, 0), (0, 1), (1, 1)])
                with self.assertRaisesRegex(ValueError, "Unreachable"):
                    grid_path((0, 0), (1, 1), {(1, 0), (0, 1)}, name)
                with self.assertRaisesRegex(ValueError, "Blocked"):
                    grid_path((0, 0), (1, 1), {(1, 1)}, name)

    def test_swept_clearance(self):
        # Nearest point lies inside the segment, neither endpoint.
        self.assertAlmostEqual(clearance(np.array([[0, 0], [4, 0]]), [(2, 3, 1)]), 2 - RADIUS)

    def test_paired_world_and_tracking(self):
        ref = DroneCleanupEnv()
        ref.reset(seed=20002)
        results = {}
        for planner in PLANNERS:
            env = DroneCleanupEnv(planner=planner)
            env.reset(seed=20002)
            self.assertEqual(env.nav.discs, ref.nav.discs)
            self.assertEqual(env.points, ref.points)
            self.assertEqual(env.profiles, ref.profiles)
            np.testing.assert_array_equal(env.draws, ref.draws)
            row, path = leg_result(env, HOME, 6)
            self.assertEqual(row["arrived"], 1)
            self.assertGreater(row["clearance_m"], 0)
            np.testing.assert_allclose(path[[0, -1]], [metres(HOME), metres(ref.points[6])])
            self.assertLessEqual(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), SPEED * DT + 1e-6)
            results[planner] = row
        self.assertAlmostEqual(results["astar8"]["guide_m"], results["dijkstra8"]["guide_m"])
        self.assertLess(results["dijkstra8"]["flown_m"], results["shortcut"]["flown_m"])
        self.assertLess(results["shortcut"]["flown_m"], results["astar4"]["flown_m"])

    def test_rule_only_needs_visible_fields(self):
        env = DroneCleanupEnv()
        obs, _ = env.reset(seed=20002)
        nearest, _ = load_policy("nearest", None)
        rule, _ = load_policy("rule", None)
        for i, profile in enumerate(env.profiles):
            self.assertEqual(bool(obs["targets"][i, WRAP]), profile.fields["wrap_sign"] == "visible")
        # If only the closest target is risky, choose another. Skip when forced to visit.
        closest = act(nearest, obs)
        obs["targets"][:, WRAP] = 0
        obs["targets"][closest, WRAP] = 1
        self.assertNotEqual(act(rule, obs), closest)
        obs["targets"][:, WRAP] = 1
        self.assertEqual(act(rule, obs), closest)
        obs, *_ = env.step(closest)
        obs["targets"][closest, WRAP] = 1
        self.assertEqual(act(rule, obs), SKIP)

    def test_all_combinations_and_report(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            weights = out / "test.pt"
            torch.save({"actor": Actor().state_dict(), "semantics": True}, weights)
            summary = compare(weights, [20002], out)
            self.assertEqual(len(summary["missions"]), len(POLICIES) * len(PLANNERS))
            self.assertEqual(len(summary["legs"]), len(PLANNERS))
            for name, n in [("legs", N), ("missions", len(POLICIES))]:
                with (out / f"{name}.csv").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), n * len(PLANNERS))
                self.assertEqual({r["seed"] for r in rows}, {"20002"})
            self.assertIn("Dijkstra", (out / "report.md").read_text(encoding="utf-8"))

    @unittest.skipUnless(find_spec("mujoco"), "Install MuJoCo for X2 tracking")
    def test_fixed_target_and_sharp_turns(self):
        from drone_rl.mj_flight import Flight

        env = DroneCleanupEnv(planner="dijkstra8")
        flight = Flight(env, None, 20002, target=6)
        self.assertEqual(len(flight.legs), 1)
        self.assertEqual(env.pos, env.points[6])
        self.assertEqual(env.attempts, 0)
        np.testing.assert_allclose(flight.legs[0].path[-1], metres(env.points[6]))
        # This mission used to saturate yaw on consecutive 90-degree turns.
        replay = Flight(DroneCleanupEnv(planner="astar4"), None, 20002)
        for f in (flight, replay):
            self.assertEqual(f.contacts, 0)
            self.assertLess(f.peak, 0.1)


if __name__ == "__main__":
    unittest.main()
