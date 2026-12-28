"""Continuous clearance, conservative flight power and policy-independent currents."""

import unittest
from math import ceil, dist

import numpy as np

from drone_rl.active import physics as ph
from drone_rl.urban import OBSTACLES


class CanalPhysicsTests(unittest.TestCase):
    def test_safe_grid_and_descent(self):
        self.assertTrue(ph.safe(ph.HOME_XY))
        self.assertFalse(ph.safe(ph.HOME_XY, down=True))
        self.assertTrue(ph.safe((19.0, 25.0)))
        self.assertFalse(ph.safe((19.0, 25.0), down=True))
        self.assertFalse(ph.safe((2.9, 43)))
        self.assertFalse(ph.safe((float("nan"), 20)))
        self.assertTrue(all(ph.safe(p, down=True) for p in ph.CELLS))
        self.assertEqual(len(set(ph.CELLS)), len(ph.CELLS))
        for point in ((3.4, 20.7), (8.1, 44.8), (19, 25), (37.5, 19)):
            q = ph.snap(point, down=True)
            self.assertIn(q, ph.CELLS)
            self.assertAlmostEqual(dist(q, point), min(dist(point, p) for p in ph.CELLS))

    def test_graph_and_continuous_connectors(self):
        # Check the sweep against the closest point on each edge independently
        # of the planner's own visibility test.
        start, goal = (5.22, 44.71), (25.63, 2.92)
        self.assertFalse(ph.visible(start, goal))
        for planner in ("theta", "astar8"):
            path = ph.route(start, goal, planner)
            self.assertEqual((path[0], path[-1]), (start, goal))
            self.assertGreater(len(path), 2)
            for a, b in zip(path, path[1:]):
                self.assertTrue(ph.visible(a, b))
                d = np.subtract(b, a)
                for x, y, r in OBSTACLES:
                    p = np.array([x, y])
                    c = a + d * np.clip((p - a) @ d / (d @ d), 0, 1)
                    self.assertGreaterEqual(dist(c, p) + 1e-9, r + ph.CLEARANCE)
            short = [(10.2, 42.6), (10.2, 40.6)]
            self.assertEqual(ph.route(*short, planner), short)
            self.assertEqual(ph.route(start, start, planner), [start])
            with self.assertRaises(ValueError):
                ph.route(start, (3.0, 25.0), planner)
        with self.assertRaises(ValueError):
            ph.route(start, goal, "unknown")

    def test_speed_power_and_turns(self):
        path = [(5.0, 41.0), (25.0, 41.0)]
        flight = ph.motion(path)
        for loaded in (False, True):
            m = ph.motion(path, loaded)
            self.assertEqual((m.times[0], m.energy[0]), (0.0, 0.0))
            self.assertAlmostEqual(m.times[-1], ph.leg_seconds(20.0, loaded))
            self.assertGreater(m.energy[-1], ph.hover_power(loaded) * m.times[-1])
            self.assertTrue((np.diff(m.energy) > 0.0).all())
            self.assertTrue((np.diff(m.times) > 0.0).all())
            self.assertLessEqual(max(np.diff(m.times)), ph.DT + 1e-9)
            np.testing.assert_array_equal(m.xy[[0, -1]], path)
            speed = np.linalg.norm(np.diff(m.xy, axis=0), axis=1) / np.diff(m.times)
            self.assertLessEqual(speed.max(), ph.SPEED[loaded] + 1e-9)
            self.assertLess(speed[0], speed.max())
            self.assertLess(speed[-1], speed.max())
            if loaded:
                self.assertGreater(m.times[-1], flight.times[-1])
                self.assertGreater(m.energy[-1], flight.energy[-1])
        self.assertGreater(ph.motion(path[::-1]).energy[-1], flight.energy[-1])
        turn = ph.motion([(5.0, 41.0), (15.0, 41.0), (15.0, 31.0)])
        self.assertGreater(turn.times[-1], 2 * ph.leg_seconds(10.0))
        self.assertGreater(turn.energy[-1], flight.energy[-1])
        station = ph.motion([path[0], path[0]])
        self.assertEqual(station.xy.shape, (1, 2))
        self.assertEqual(station.energy[0], 0.0)
        with self.assertRaises(ValueError):
            flight.energy[-1] = 0.0

    def test_velocity_matches_trajectory(self):
        points = np.array([(5.0, 25.0), (20.0, 25.0), (20.0, 39.0), (36.0, 9.0)])
        t = 15.4
        # Integral and differential current models must agree for tracking.
        dt = 0.0001
        difference = (ph.drift(points, t, dt) - points) / dt
        np.testing.assert_allclose(ph.flow(points, t), difference, atol=1e-6)
        self.assertGreater(-ph.flow(points[1], t)[1], -ph.flow(points[0], t)[1])
        self.assertGreater(-ph.flow(points[1], t)[1], -ph.flow(points[2], t)[1])
        self.assertFalse(np.allclose(ph.flow(points, 0), ph.flow(points, t)))
        through = ph.drift(ph.drift(points, 0.0, 4.0), 4.0, 8.0)
        np.testing.assert_allclose(through, ph.drift(points, 0.0, 12.0), atol=1e-9)
        np.testing.assert_allclose(ph.drift(points[0], 0.0, 4.0), ph.drift(points, 0.0, 4.0)[0])

    def test_drift_timeline_is_paired_and_bounded(self):
        points = np.asarray(ph.CELLS[::8], float)
        tmax = 300.5
        tracks = ph.tracks(points, tmax)
        self.assertEqual(tracks.shape, (ceil(tmax) + 1, len(points), 2))
        np.testing.assert_array_equal(tracks[0], points)
        np.testing.assert_array_equal(tracks[:31], ph.tracks(points, 30))
        np.testing.assert_allclose(tracks[37], ph.drift(points, 0.0, 37.0))
        self.assertTrue((tracks >= (3.0, 1.0)).all() and (tracks <= (37.0, 49.0)).all())
        self.assertTrue((np.diff(tracks[:, :, 1], axis=0) <= 1e-8).all())
        self.assertLess(np.linalg.norm(np.diff(tracks, axis=0), axis=2).max(), 0.32)
