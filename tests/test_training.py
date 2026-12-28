import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from drone_rl.env import DroneCleanupEnv
from drone_rl.evaluate import episode
from drone_rl.policy import Actor
from drone_rl.train import train


class TrainingTest(unittest.TestCase):
    def test_one_update_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            args = Namespace(out=out, seed=42, semantics=True, updates=1,
                             steps=128, envs=2, batch=32)
            torch.manual_seed(args.seed)
            actor = Actor()
            before = actor.score[0].weight.detach().clone()
            train(args)
            state = torch.load(out / "best.pt", weights_only=True)
            self.assertEqual(state["steps"], 128)
            actor.load_state_dict(state["actor"])
            self.assertFalse(torch.equal(before, actor.score[0].weight))
            info = episode(DroneCleanupEnv(), actor, 20000)
            self.assertGreaterEqual(info["attempts"], info["delivered"])
