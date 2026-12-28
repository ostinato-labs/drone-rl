"""Headless physics checks. No checkpoint, viewer or graphics context needed."""

from importlib.util import find_spec
import unittest

import numpy as np

from drone_rl.env import DroneCleanupEnv
from drone_rl.evaluate import episode
from drone_rl.navigation import metres
from drone_rl.planning import HOME


@unittest.skipUnless(find_spec("mujoco"), "Install requirements-mujoco.txt for X2 tests")
class FlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drone_rl.mj_flight import Flight

        # The nearest-target policy gives repeatable actions without a trained checkpoint.
        cls.seed = 20000
        cls.flight = Flight(DroneCleanupEnv(), None, cls.seed)

    def test_reuses_mission_outcomes(self):
        result = episode(DroneCleanupEnv(), None, self.seed)
        self.assertAlmostEqual(self.flight.duration, result["seconds"])
        self.assertEqual(self.flight.delivered, result["delivered"])
        self.assertEqual(sum(p.drop is not None for p in self.flight.pickups), result["delivered"])

    def test_physics_and_control_limits(self):
        f = self.flight
        self.assertEqual((f.model.nq, f.model.nv, f.model.nu), (7, 6, 4))
        self.assertTrue(np.isfinite(f.states).all())
        np.testing.assert_allclose(np.linalg.norm(f.states[:, 3:7], axis=1), 1.0, atol=1e-6)
        lo, hi = f.model.actuator_ctrlrange.T
        self.assertTrue(np.all((lo <= f.states[:, -4:]) & (f.states[:, -4:] <= hi)))
        self.assertEqual(f.contacts, 0)
        self.assertLess(f.peak, 0.10)

    def test_seek_forward_and_back_across_delivery(self):
        import mujoco as mj
        from drone_rl.mj_flight import SLING

        f = self.flight
        data = mj.MjData(f.model)
        first = f.pickups[0]
        f.seek(data, first.start + 2)
        np.testing.assert_allclose(data.mocap_pos[first.index], data.qpos[:3] - [0, 0, SLING])
        f.seek(data, first.drop)
        self.assertLess(np.linalg.norm(data.mocap_pos[first.index, :2] - metres(HOME)), 1.0)
        self.assertLess(data.mocap_pos[first.index, 2], 1.0)
        f.seek(data, 0)
        np.testing.assert_allclose(data.mocap_pos, f.initial)

    def test_legs_are_time_aligned_and_rewindable(self):
        from drone_rl.mj_routes import length

        f = self.flight
        leg = next(leg for leg in f.legs if leg.blocked)
        self.assertTrue(np.allclose(leg.grid[[0, -1]], leg.path[[0, -1]]))
        self.assertGreater(length(leg.path), leg.direct)
        self.assertIsNot(f.leg_at(leg.start - 0.01), leg)
        self.assertIs(f.leg_at(leg.start), leg)
        self.assertIs(f.leg_at(leg.end + 0.1), leg)
        mid = (leg.start + leg.end) / 2
        actual, future = leg.sections(f, mid)
        np.testing.assert_allclose(actual[-1], f.states[round(mid / f.dt), :2])
        np.testing.assert_allclose(actual[-1], future[0])
        np.testing.assert_allclose(future[-1], leg.path[-1])
        self.assertEqual(len(leg.sections(f, leg.end)[1]), 1)
        self.assertEqual(len(leg.sections(f, leg.start)[0]), 1)

    def test_visual_layers_do_not_add_contacts_or_change_simulation(self):
        import mujoco as mj
        from drone_rl.mj_routes import decorate
        from drone_rl.mujoco_demo import camera

        f = self.flight
        leg = next(leg for leg in f.legs if leg.blocked)
        state = f.states.copy()
        count = f.model.ngeom
        scene = mj.MjvScene(f.model, maxgeom=1600)
        cam = mj.MjvCamera()
        options = mj.MjvOption()
        camera(cam, "route", f.model, leg, "river", options)
        self.assertTrue(cam.orthographic)
        sizes = {}
        for phase in ("direct", "grid", "plan", "flight"):
            scene.ngeom = 0
            decorate(scene, f, (leg.start + leg.end) / 2, phase)
            sizes[phase] = scene.ngeom
            self.assertGreater(scene.ngeom, 0)
            self.assertTrue(all(g.category == mj.mjtCatBit.mjCAT_DECOR for g in scene.geoms[: scene.ngeom]))
        self.assertLess(sizes["direct"], sizes["plan"])
        camera(cam, "follow", f.model, leg, "lab", options)
        self.assertFalse(cam.orthographic)
        self.assertEqual(f.model.ngeom, count)
        np.testing.assert_array_equal(f.states, state)

    def test_lab_marker_only_changes_the_view(self):
        import mujoco as mj
        from drone_rl.mj_flight import Flight
        from drone_rl.mj_routes import decorate
        from drone_rl.mujoco_demo import camera

        f = self.flight
        marker = f.model.geom("x2_marker")
        self.assertEqual(int(marker.contype[0]), 0)
        self.assertEqual(int(marker.conaffinity[0]), 0)
        leg = next(leg for leg in f.legs if leg.blocked)
        opt = mj.MjvOption()
        cam = mj.MjvCamera()
        camera(cam, "route", f.model, leg, "lab", opt)
        self.assertFalse(cam.orthographic)
        self.assertEqual(tuple(opt.geomgroup[[2, 4]]), (0, 1))
        wide_distance = cam.distance
        camera(cam, "route", f.model, leg, "lab", opt, aspect=1.20)
        self.assertGreater(cam.distance, wide_distance)
        scene = mj.MjvScene(f.model, maxgeom=1600)
        decorate(scene, f, leg.start + 0.50, perspective=True)
        self.assertGreater(scene.ngeom, 0)
        camera(cam, "follow", f.model, leg, "lab", opt)
        self.assertEqual(tuple(opt.geomgroup[[2, 4]]), (1, 0))
        river = Flight(DroneCleanupEnv(), None, self.seed, scene="river")
        np.testing.assert_allclose(f.states, river.states, atol=1e-8)
