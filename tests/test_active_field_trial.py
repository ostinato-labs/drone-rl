"""The mission and corridor controllers use only information available at decision time."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from drone_rl.active import physics as ph, schema as s
from drone_rl.active.corridor import Corridor
from drone_rl.active.env import ActiveEnv
from drone_rl.active.policy import Actor, act
from drone_rl.waypoints import RouteActor


class FieldTrialTests(unittest.TestCase):
    def test_zero_scores_do_not_favour_targets_with_more_approach_options(self):
        actor = Actor(grouped=True)
        actor.uniform_start(42)
        obs, _ = ActiveEnv().reset(seed=40016)
        obs["mask"][:] = 0
        obs["mask"][[s.LOOK, s.PICK + 4, s.END]] = 1
        obs["mask"][s.PICK : s.PICK + 4] = 1
        p = actor(obs)[0].detach()
        self.assertAlmostEqual(float(p[s.PICK : s.PICK + 4].sum()), 0.25)
        for row in (s.LOOK, s.PICK + 4, s.END):
            self.assertAlmostEqual(float(p[row]), 0.25)
        chosen = [act(actor, obs) for _ in range(150)]
        self.assertTrue(any(s.PICK <= k < s.PICK + 4 for k in chosen))
        self.assertTrue(all(obs["mask"][k] for k in chosen))

    def test_group_decision_uses_total_mass_then_best_side(self):
        probs = torch.zeros(s.COUNT)
        probs[s.PICK + 4 : s.PICK + 8] = torch.tensor([0.1, 0.16, 0.24, 0.10])
        probs[s.END] = 0.4

        class Fixed:
            grouped = True

            def __call__(self, obs):
                return probs, None

        self.assertEqual(act(Fixed(), {}), s.PICK + 6)

    def test_verification_and_public_context(self):
        for sem in (True, False):
            env = ActiveEnv(semantics=sem, verify=True)
            obs, _ = env.reset(seed=40016)
            options = np.flatnonzero(obs["mask"][s.LOOK : s.PICK])
            self.assertTrue(len(options))
            self.assertFalse(obs["mask"][s.PICK : s.END].any())
            ctx = env._route_observations()
            if sem:
                self.assertEqual(len(ctx[0]), len(options))
                env.profiles = [profile if env.seen[i] else None for i, profile in enumerate(env.profiles)]
                np.testing.assert_array_equal(env._route_observations()[1], ctx[1])
                # Restore simulator-only truth before stepping the environment.
                env.reset(seed=40016)
            else:
                self.assertIsNone(ctx)
            i = int(options[0])
            obs, *_ = env.step(s.LOOK + i)
            self.assertFalse(obs["mask"][s.LOOK + i])
            self.assertTrue(obs["mask"][s.PICK + 4 * i : s.PICK + 4 * i + 4].any())

    def test_blocked_line_requires_real_actor_and_all_segments_are_safe(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.pt"
            torch.save(dict(model="waypoints-v1", actor=RouteActor().state_dict(), semantics=True), path)
            network = Corridor(path)
        start, goal = (5.22, 44.71), (25.63, 2.92)
        for method in (network, "dijkstra8", "astar8", "theta"):
            route = ph.route(start, goal, method)
            self.assertEqual((route[0], route[-1]), (start, goal))
            self.assertTrue(all(ph.visible(a, b) for a, b in zip(route, route[1:])))
        self.assertGreater(network.decisions, 0)
        with self.assertRaises(ValueError):
            ph.route(start, goal, lambda a, b, observed: [a, b])
