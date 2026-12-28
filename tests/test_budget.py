"""Hard budget limits, exact boundary accounting, and pooled KPI definitions."""

import unittest
from unittest.mock import patch

import numpy as np
from gymnasium.utils.env_checker import check_env

from drone_rl.budget_compare import summarize
from drone_rl.env import DOWN, DROP, GRAB, N, RETURN, UP, DroneCleanupEnv
from drone_rl.objectives import Budget, RewardWeights, SCENARIOS, metrics
from drone_rl.planning import HOME


class BudgetTests(unittest.TestCase):
    def env(self, seconds=120, energy=40):
        env = DroneCleanupEnv(
            urban=True, planner="theta", budget=Budget(seconds, energy), reward_weights=RewardWeights()
        )
        env.reset(seed=20012)
        return env

    def test_limits_and_validation(self):
        for values in [(0, 1), (300, 0), (1, -1), (301, 50), (60, np.inf), (np.nan, 10)]:
            with self.assertRaises(ValueError):
                Budget(*values)
        with self.assertRaises(ValueError):
            RewardWeights(collision=-1)
        check_env(self.env(), skip_render_check=True)

    def test_pairing_and_state(self):
        a, b = self.env(), self.env(300, 100)
        self.assertEqual(a.points, b.points)
        self.assertEqual(a.profiles, b.profiles)
        np.testing.assert_array_equal(a.draws, b.draws)
        np.testing.assert_allclose(a._obs()["drone"][3:5], [0.4, 0.4])
        np.testing.assert_allclose(b._obs()["drone"][3:5], [1.0, 1.0])
        pool = DroneCleanupEnv(urban=True, budget_pool=SCENARIOS)
        pool.reset(seed=20012)
        self.assertEqual(a.points, pool.points)
        np.testing.assert_array_equal(a.draws, pool.draws)
        self.assertEqual(pool.nav.sim.time_limit, pool.budget.seconds)
        budget = pool.budget
        pool.reset(seed=20012)
        self.assertEqual(budget, pool.budget)

    def test_no_unaffordable_trip_or_fake_arrival(self):
        env = self.env(10, 100)
        self.assertFalse(env.action_mask()[:N].any())
        _, _, term, _, info = env.step(RETURN)
        self.assertTrue(term)
        self.assertEqual((info["arrivals"], info["legs"], info["energy"]), (0, 0, 0))
        self.assertIsNone(env.metrics()["arrival_pct"])

    def test_incomplete_drop_and_exact_boundary(self):
        for seconds, charge, count in [(1.9, 10, 0), (20, 0.79, 0), (2, 0.8, 1), (2, 5, 1), (3, 0.8, 1)]:
            env = self.env(seconds, charge)
            env.carrying = True
            _, reward, term, trunc, info = env.step(DROP)
            self.assertTrue(term and not trunc)
            self.assertEqual(info["delivered"], count)
            self.assertLessEqual(info["seconds"], seconds)
            self.assertLessEqual(info["energy"], charge)
            self.assertAlmostEqual(reward, 10 * count - 0.08 * info["energy"] - 0.01 * info["seconds"])
            self.assertEqual(info["outcome"], "drop" if count else "interrupted")

    def test_incomplete_flight_in_denominator(self):
        for seconds, energy, reason in [(1, 10, "timeout"), (80, 0.25, "battery empty")]:
            env = self.env(seconds, energy)
            env.pos = env.points[8]
            env.carrying = True
            _, _, _, _, info = env.step(RETURN)
            self.assertEqual(info["event"], reason)
            self.assertEqual((info["arrivals"], info["legs"]), (0, 1))
            self.assertEqual(env.metrics()["arrival_pct"], 0.0)
            self.assertNotEqual(env.pos, HOME)
            self.assertAlmostEqual(info["seconds"], min(seconds, energy / 0.4))

    def test_success_reward_and_energy_accounting(self):
        env = self.env()
        env.draws[8] = 0
        total = 0
        for action in (8, DOWN, GRAB, UP, RETURN, DROP):
            _, reward, _, _, info = env.step(action)
            self.assertAlmostEqual(sum(info["reward_terms"].values()), reward)
            total += reward
            self.assertEqual(info["delivered"], int(action == DROP))
        self.assertAlmostEqual(total, 10 - 0.08 * info["energy"] - 0.01 * info["seconds"])
        self.assertEqual((info["arrivals"], info["legs"], info["attempts"]), (2, 2, 1))

    def test_tangle_collision_and_blocked(self):
        env = self.env()
        env.step(8)
        env.step(DOWN)
        profile = env.profiles[8]
        env.draws[8] = profile.success + 0.5 * profile.tangle
        _, _, _, _, info = env.step(GRAB)
        self.assertEqual(info["reward_terms"]["tangle"], -4)
        self.assertEqual(env.metrics()["tangle_pct"], 100)
        for event, cost in [("collision", 15), ("blocked", 5)]:
            env = self.env()
            with patch.object(env.nav, "fly", return_value=([HOME], 1.0, -999.0, event)):
                _, reward, _, _, info = env.step(8)
            self.assertAlmostEqual(reward, -cost - 0.33 * 0.08 - 0.01)
            self.assertEqual(info["legs"], 1)
            self.assertEqual(info["arrivals"], 0)

    def test_pooled_rates_and_missing_denominators(self):
        row = dict(
            energy=10,
            seconds=28,
            tangles=1,
            attempts=1,
            delivered=0,
            arrivals=0,
            legs=1,
            event="blocked",
            collisions=0,
            reward=-5,
        )
        other = dict(row, energy=30, delivered=3, tangles=0, attempts=3, arrivals=9, legs=9, event="drop")
        actual = summarize([row, other])
        self.assertEqual(
            [actual[k] for k in ("per_100", "delivered_per_mission", "tangle_pct", "arrival_pct")],
            [7.5, 1.5, 25.0, 90.0],
        )
        missing = metrics(0, 0, 0, 0, 0, 0)
        self.assertEqual(sum(v is None for v in missing.values()), 3)

    def test_configured_training_and_checkpoint(self):
        from argparse import Namespace
        import tempfile
        from pathlib import Path
        import torch
        from drone_rl.train import train

        with tempfile.TemporaryDirectory() as temp:
            args = Namespace(
                out=Path(temp),
                seed=42,
                semantics=True,
                envs=2,
                steps=64,
                batch=16,
                budgeted=True,
                updates=1,
                weights=RewardWeights(tangle=7),
                pool=(Budget(60, 24),),
            )
            train(args)
            data = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(data["budgeted"]["pool"], [dict(seconds=60, energy=24)])
            self.assertEqual(data["budgeted"]["weights"]["tangle"], 7)
            self.assertIn("arrival_pct", data["budgeted"]["validation"])

    def test_progress_tracks_events_without_previewing_future_rewards(self):
        from importlib.util import find_spec

        if not find_spec("mujoco"):
            self.skipTest("MuJoCo is optional")
        from drone_rl.mj_flight import Flight

        env = self.env()
        flight = Flight(env, None, 20012, "urban")
        self.assertEqual(flight.progress(0)[0]["energy"], 0)
        self.assertIsNone(flight.progress(0)[1]["arrival_pct"])
        self.assertTrue(flight.pickups)
        when = flight.pickups[0].drop
        self.assertEqual(flight.progress(when - 0.01)[0]["delivered"], 0)
        self.assertEqual(flight.progress(when)[0]["delivered"], 1)
        self.assertEqual(flight.progress(flight.duration)[1], env.metrics())
