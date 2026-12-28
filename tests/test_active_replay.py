"""Headless native X2 checks on actual active-environment actions, without model weights."""

from importlib.util import find_spec
import unittest

import numpy as np

from drone_rl.active import schema as s
from drone_rl.active.env import ActiveEnv


@unittest.skipUnless(find_spec("mujoco"), "Install requirements-mujoco.txt for replay checks")
class ActiveReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drone_rl.active.replay import Replay

        # Inspect a detected item, then approach from the observed exposed side.
        env = cls.env = ActiveEnv(record=True)
        obs, _ = env.reset(seed=40007)
        idx = cls.target = int(np.flatnonzero(obs["mask"][s.LOOK : s.PICK])[0])
        obs, *_ = env.step(s.LOOK + idx)
        a = s.PICK + 4 * idx
        env.step(a + int(obs["options"][a : a + 4, s.OPEN].argmax()))
        cls.flight = Replay(env)

    def test_tracking_and_time_alignment(self):
        from drone_rl.active.replay import indicators

        f = self.flight
        self.assertEqual(f.duration, self.env.elapsed)
        self.assertEqual(indicators(f.sample(f.duration)), self.env.metrics())
        self.assertEqual(f.contacts, 0)
        self.assertLess(f.peak, 0.20)
        self.assertTrue(np.isfinite(f.states).all())
        low, high = f.model.actuator_ctrlrange.T
        self.assertTrue(((low <= f.states[:, -4:]) & (f.states[:, -4:] <= high)).all())
        # Continuous resources interpolate, while counts wait for the event.
        self.assertEqual(self.env.delivered, 1)
        row = f.sample((f.times[-2] + f.times[-1]) / 2)
        self.assertAlmostEqual(row["energy"], 0.5 * (f.trace[-2]["energy"] + f.trace[-1]["energy"]))
        self.assertEqual(row["delivered"], 0)

    def test_pickup_drop_and_rewind(self):
        import mujoco as mj
        from drone_rl.mj_flight import SLING

        f = self.flight
        data = mj.MjData(f.model)
        f.seek(data, f.picked[self.target] + 0.5)
        np.testing.assert_allclose(data.mocap_pos[self.target], data.qpos[:3] - [0.0, 0.0, SLING])
        f.seek(data, f.duration)
        self.assertAlmostEqual(data.mocap_pos[self.target, 2], 0.70)
        start = f.seek(data, 0.0)
        np.testing.assert_allclose(data.mocap_pos[:-1, :2], self.env.initial_points)
        self.assertTrue(np.all(data.mocap_pos[:-1, 2][~start["seen"]] < 0))
        self.assertLess(data.mocap_pos[-1, 2], 0)
        self.assertGreater(np.linalg.norm(f.points[-1] - f.points[0]), 0.0)

    def test_no_future_direction_and_no_hidden_fields(self):
        from drone_rl.active.replay import observations

        f, idx = self.flight, self.target
        row = f.sample(0)
        self.assertTrue(row["seen"][idx])
        self.assertFalse(row["inspected"][idx])
        self.assertNotIn("侧", observations(f, row)[4])
        self.assertIsNone(observations(f, dict(row, target=int(np.flatnonzero(~row["seen"])[0]))))
        near = next(r for r in self.env.trace if r["inspected"][idx])
        self.assertIn("侧", observations(f, near)[4])
        self.assertEqual(len(observations(f, near)), 6)

    def test_only_native_decorations(self):
        import mujoco as mj

        f = self.flight
        data = mj.MjData(f.model)
        scene = mj.MjvScene(f.model, maxgeom=3000)
        t = next(row["t"] for row in f.trace if row["phase"] == "scan")
        row = f.seek(data, t)
        state = f.states.copy()
        f.layers(scene, row, data)
        self.assertGreater(scene.ngeom, 0)
        self.assertTrue(all(g.category == mj.mjtCatBit.mjCAT_DECOR for g in scene.geoms[: scene.ngeom]))
        np.testing.assert_array_equal(state, f.states)
