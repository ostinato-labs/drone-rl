"""Urban fixture, common planning geometry and native X2 collision checks."""

from importlib.util import find_spec
import unittest

import numpy as np

from drone_rl.env import CRUISE, DroneCleanupEnv, N
from drone_rl.navigation import metres
from drone_rl.planning import HOME, grid_path
from drone_rl.semantics import MOCKS
from drone_rl.urban import ARCHES, BRIDGE, BRIDGE_Y, LINES, OBSTACLES, WIRES, arch_z, wire_z
from drone_rl.waypoints import ACTIONS, WaypointEnv, problem


class CanalRoutes(unittest.TestCase):
    def test_matched_targets_and_descent(self):
        a = DroneCleanupEnv(urban=True, planner="theta")
        b = DroneCleanupEnv(urban=True, planner="astar8")
        for seed in range(20000, 20010):
            a.reset(seed=seed)
            b.reset(seed=seed)
            self.assertEqual(a.points, b.points)
            self.assertEqual(a.profiles, b.profiles)
            self.assertEqual(len(set(a.points)), N)
            self.assertTrue(all(p in MOCKS for p in a.profiles))
            for point in a.points:
                x, y = metres(point)
                self.assertTrue(3 <= x <= 37)
                self.assertGreater(abs(y - BRIDGE_Y), 3.5)
                self.assertGreater(min(abs(y - line) for line in LINES), 1.0)
                self.assertFalse(x < 8 and abs(y - 45) < 3.5)
                self.assertNotIn(point, a.blocked)

    def test_all_free_cells_connected(self):
        env = DroneCleanupEnv(urban=True)
        env.reset(seed=42)
        for x in range(25):
            for y in range(25):
                if (x, y) not in env.blocked:
                    grid_path(HOME, (x, y), env.blocked, "astar4")
        # The bridge and cable require different corridors at cruise altitude.
        self.assertTrue(env.nav.visible((9, 15), (9, 9)))
        self.assertFalse(env.nav.visible((5, 15), (5, 9)))
        self.assertFalse(env.nav.visible((9, 8), (9, 3)))
        self.assertTrue(env.nav.visible((2, 8), (2, 3)))

    def test_structure_coverage(self):
        for curve, span, ys, cover in [(wire_z, (-2, 42), LINES, WIRES), (arch_z, (4, 36), ARCHES, BRIDGE)]:
            for x in np.linspace(*span, 250):
                if abs(curve(x) - CRUISE) < 0.8:
                    for y in ys:
                        self.assertTrue(any(np.hypot(x - cx, y - cy) < r for cx, cy, r in cover))

    def test_ppo_space_and_bounds(self):
        e = WaypointEnv(urban=True)
        obs, _ = e.reset(seed=11)
        self.assertTrue(e.observation_space.contains(obs))
        self.assertEqual(e.action_space.n, len(e.route.nodes))
        self.assertGreater(e.action_space.n, ACTIONS)
        self.assertEqual(len(e.world.nav.discs), len(OBSTACLES))
        for target in e.world.points:
            route = problem(e.world, HOME, target, True)
            self.assertTrue(all(e.world.nav.inside(xy) for xy in route.nodes[route.mask]))
        self.assertEqual(WaypointEnv().action_space.n, ACTIONS)


@unittest.skipUnless(find_spec("mujoco"), "Install requirements-mujoco.txt for physics checks")
class CanalPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drone_rl.mj_flight import Flight

        cls.env = DroneCleanupEnv(planner="theta")
        cls.flight = Flight(cls.env, None, 20005, "urban", target=4)

    def test_cross_bridge_and_power_lines(self):
        f = self.flight
        self.assertEqual(self.env.pos, self.env.points[4])
        self.assertEqual(f.contacts, 0)
        self.assertLess(f.peak, 0.15)
        xy = f.states[:, :2]
        self.assertLess(xy[-1, 1], min(LINES))
        for y in ARCHES:
            x = xy[np.argmin(abs(xy[:, 1] - y)), 0]
            self.assertTrue(12 < x < 28)
        for y in LINES:
            x = xy[np.argmin(abs(xy[:, 1] - y)), 0]
            self.assertGreater(wire_z(x), CRUISE + 0.65)

    def test_x2_actually_contacts_obstacles(self):
        import mujoco as mj

        model = self.flight.model
        d = mj.MjData(model)
        for prefix, pos in [
            ("bridge_deck", (20, 25, 3.4)),
            ("arch_", (8, ARCHES[1], arch_z(8))),
            ("hanger_", (10, ARCHES[0], 8)),
            ("wire_", (14, 12, wire_z(14))),
            ("crown_", (1.8, 34, 8)),
        ]:
            d.qpos[:3] = pos
            mj.mj_forward(model, d)
            self.assertTrue(
                any(model.geom(int(i)).name.startswith(prefix) for c in d.contact for i in c.geom), prefix
            )
        for p in [(20, 25, 8), (33, 12, 8), (5, 45, 8)]:
            d.qpos[:3] = p
            mj.mj_forward(model, d)
            self.assertEqual(d.ncon, 0)
