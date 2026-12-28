"""Causal controls for neutral initialization and repeated-layout evaluation."""

import unittest

import numpy as np
import torch

from drone_rl.active import schema as s
from drone_rl.active.benchmark import paired
from drone_rl.active.env import ActiveEnv, EDGE, EDGE_WIDTH
from drone_rl.active.learning import collect, probes, rotate_edge, same_category, sensitivity
from drone_rl.active.policy import Actor, act, make_policy


class LearningTests(unittest.TestCase):
    def test_only_prior_is_changed_and_residual_remains_trainable(self):
        with ActiveEnv() as env:
            torch.manual_seed(43)
            neutral = make_policy(env.action_space)
            torch.manual_seed(43)
            old = make_policy(env.action_space, action_prior=True)
        for name, value in neutral.state_dict().items():
            if name.endswith("actor.skip.weight"):
                self.assertFalse(value.any())
                self.assertEqual(float(old.state_dict()[name][0, s.OPEN]), 2)
            else:
                self.assertTrue(torch.equal(value, old.state_dict()[name]), name)
        self.assertTrue(neutral.actor.skip.weight.requires_grad)
        self.assertFalse(Actor().skip.weight.any())

    def test_semantics_off_retains_identical_active_mask(self):
        with ActiveEnv() as full, ActiveEnv(semantics=False, active=True) as blind:
            obs = full.reset(seed=40000)[0]
            masked = blind.reset(seed=40000)[0]
            for _ in range(4):
                np.testing.assert_array_equal(obs["mask"], masked["mask"])
                np.testing.assert_array_equal(obs["state"], masked["state"])
                np.testing.assert_array_equal(obs["options"][:, : s.OPEN], masked["options"][:, : s.OPEN])
                self.assertFalse(masked["options"][:, s.OPEN :].any())
                action = int(np.flatnonzero(obs["mask"])[-2])
                obs, _, done, _, info = full.step(action)
                masked, _, _, _, other = blind.step(action)
                self.assertEqual(info, other)
                if done or masked["mask"].sum() == 1:
                    break

    def test_rotation_moves_only_edge_and_derived_feature(self):
        start, obs = next(probes(range(40000, 40010)))
        original = obs["options"].copy()
        shifted = rotate_edge(obs, start, 1)
        np.testing.assert_array_equal(obs["options"], original)
        mask = np.ones(s.FEATURES, dtype=bool)
        mask[s.OPEN] = False
        mask[s.SEM + EDGE : s.SEM + EDGE + EDGE_WIDTH] = False
        np.testing.assert_array_equal(shifted["options"][:, mask], original[:, mask])
        rows = shifted["options"][start : start + 4]
        np.testing.assert_array_equal(rows[:, s.OPEN], np.roll(original[start : start + 4, s.OPEN], 1))
        np.testing.assert_array_equal(rows[:, s.OPEN], rows[:, s.SEM + EDGE] - rows[:, s.SEM + EDGE + 1])
        actor = Actor(action_prior=True)
        selected = act(actor, obs)
        fields = list(sensitivity(actor, [obs]))
        self.assertEqual(len(fields), 6)
        self.assertEqual(act(actor, obs), selected)
        np.testing.assert_array_equal(obs["options"], original)

    def test_same_category_probe_keeps_geometry_and_actions(self):
        start, obs = next(probes(range(40000, 40010)))
        a, b = [same_category(obs, start, clear) for clear in (True, False)]
        for row in (a, b):
            np.testing.assert_array_equal(row["mask"], obs["mask"])
            np.testing.assert_array_equal(row["options"][:, : s.OPEN], obs["options"][:, : s.OPEN])
            np.testing.assert_array_equal(
                row["options"][:, s.SEM : s.SEM + 6], obs["options"][:, s.SEM : s.SEM + 6]
            )
        self.assertFalse(np.array_equal(a["options"], b["options"]))

    def test_uniform_is_reproducible(self):
        actor = Actor()
        actor.uniform_start(44)
        with ActiveEnv() as env:
            obs = env.reset(seed=40000)[0]
            p = actor(obs)[0].detach().numpy()
            np.testing.assert_allclose(p, obs["mask"] / obs["mask"].sum())
        args = ("uniform", actor, 44, range(40000, 40010))
        a, _ = collect(*args)
        b, _ = collect(*args)
        self.assertEqual(a, b)
        self.assertGreater(sum(r["recoveries"] for r in a), 0)

    def test_layout_resampling_keeps_training_seeds_together(self):
        rows = []
        for seed in [7, 8]:
            for rep in [42, 43]:
                for method in ("active", "initial"):
                    rows.append(
                        dict(
                            seed=seed,
                            train_seed=rep,
                            method=method,
                            delivered=2 * int(rep == 42 and method == "active"),
                            energy=5,
                            attempts=0,
                            tangles=0,
                            arrivals=0,
                            legs=0,
                        )
                    )
        deltas = {r["metric"]: r for r in paired(rows[::-1], samples=100)}
        for key in ("delta", "lower", "upper"):
            self.assertEqual(deltas["delivered_per_mission"][key], 1)
            self.assertEqual(deltas["per_100"][key], 20)
            self.assertIsNone(deltas["tangle_pct"][key])
        with self.assertRaises(ValueError):
            paired(rows[1:])
        with self.assertRaises(ValueError):
            paired(rows + rows[:1])
