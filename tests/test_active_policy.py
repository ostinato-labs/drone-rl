"""Permutation, information-boundary and Tianshou round-trip checks."""

from argparse import Namespace
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from drone_rl.active import schema as s
from drone_rl.active.policy import Actor, Critic, VARIANTS, act, load
from drone_rl.active.env import ActiveEnv
from drone_rl.active.train import train, validate


class ActivePolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        rng = np.random.default_rng(13)
        self.obs = dict(
            options=rng.random((s.COUNT, s.FEATURES), dtype=np.float32),
            state=rng.random(s.STATE, dtype=np.float32),
            mask=rng.integers(2, size=s.COUNT, dtype=np.int8),
        )

    def test_mask_and_permutation(self):
        actor, critic = Actor(), Critic()
        p, _ = actor(self.obs)
        self.assertAlmostEqual(float(p.detach().sum()), 1.0, places=6)
        self.assertEqual(float(p.detach()[self.obs["mask"] == 0].sum()), 0.0)
        self.assertTrue(self.obs["mask"][act(actor, self.obs)])
        perm = np.random.default_rng(1).permutation(s.COUNT)
        shuffled = dict(self.obs, options=self.obs["options"][perm], mask=self.obs["mask"][perm])
        torch.testing.assert_close(actor(shuffled)[0], p[perm])
        torch.testing.assert_close(critic(shuffled), critic(self.obs))
        batch = {k: np.stack([self.obs[k], shuffled[k]]) for k in shuffled}
        torch.testing.assert_close(actor(batch)[0], torch.stack([p, p[perm]]))
        self.assertEqual(critic(batch).shape, (2, 1))

    def test_hidden_rows_do_not_change_policy_or_value(self):
        actor, critic = Actor(), Critic()
        hidden = self.obs["options"].copy()
        hidden[self.obs["mask"] == 0] = 500
        alt = dict(self.obs, options=hidden)
        torch.testing.assert_close(actor(self.obs)[0], actor(alt)[0])
        torch.testing.assert_close(critic(self.obs), critic(alt))
        only_return = np.zeros(s.COUNT, dtype=np.int8)
        only_return[s.END] = 1
        self.assertEqual(act(actor, dict(self.obs, mask=only_return)), s.END)

    def test_control_variants_on_one_layout(self):
        rows = {}
        for key, (semantic, active) in VARIANTS.items():
            env = ActiveEnv(semantics=semantic, active=active)
            rows[key] = env.reset(seed=31000)[0]
            env.close()
        for key in ["blind", "passive"]:
            self.assertFalse(rows[key]["mask"][s.LOOK : s.PICK].any())
        self.assertFalse(rows["blind"]["options"][:, s.SEM :].any())
        np.testing.assert_array_equal(rows["passive"]["state"], rows["active"]["state"])
        np.testing.assert_array_equal(rows["blind"]["mask"], rows["passive"]["mask"])
        np.testing.assert_array_equal(
            rows["passive"]["options"][s.PICK :], rows["active"]["options"][s.PICK :]
        )

    def test_tianshou_update_and_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            initial = Actor().skip.weight.detach().clone()
            args = Namespace(
                variant="active", out=root, envs=2, steps=32, batch=16, updates=1, seed=42, lr=0.001
            )
            train(args)
            saved = torch.load(root / "initial.pt", weights_only=True, map_location="cpu")
            self.assertEqual((saved["steps"], saved["update"], saved["action_prior"]), (0, 0, False))
            torch.testing.assert_close(load(root / "initial.pt").skip.weight, initial)
            actor = load(root / "best.pt")
            self.assertFalse(actor.training)
            self.assertEqual(actor.variant, "active")
            self.assertFalse(torch.equal(actor.skip.weight, initial))
            self.assertTrue((root / "last.pt").is_file())
            with (root / "metrics.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([int(r["steps"]) for r in rows], [0, 32])
            env = ActiveEnv()
            repeated = validate(actor, env)
            env.close()
            for key, value in repeated.items():
                self.assertAlmostEqual(float(rows[-1][key]), value)


if __name__ == "__main__":
    unittest.main()
