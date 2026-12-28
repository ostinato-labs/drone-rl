import os
import unittest
from math import dist
from unittest.mock import patch

from crowd_sim.envs import CrowdSim
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.info import Collision
from drone_rl.env import DroneCleanupEnv
from drone_rl.navigation import DT, RADIUS, SPEED, metres
from drone_rl.planning import HOME


class NavigationTests(unittest.TestCase):
    def test_only_drone_moves(self):
        env = DroneCleanupEnv()
        env.reset(seed=20000)
        sim = env.nav.sim
        self.assertIsInstance(sim, CrowdSim)
        self.assertEqual(env.nav.solver.getNumAgents(), 1)
        obstacles = [o.get_position() for o in sim.humans]
        env.step(0)
        self.assertEqual(obstacles, [o.get_position() for o in sim.humans])
        self.assertEqual(env.path[0], HOME)
        self.assertEqual(env.path[-1], env.points[0])
        self.assertAlmostEqual(env.elapsed, (len(env.path)-1)*DT)
        for first, last in zip(env.path, env.path[1:]):
            self.assertLessEqual(dist(metres(first), metres(last)), SPEED*DT + 1e-4)
            for x, y, r in env.nav.discs:
                self.assertGreaterEqual(dist(metres(last), (x, y)), r + RADIUS)

    def test_swept_collision_detected_even_when_endpoints_clear(self):
        env = DroneCleanupEnv()
        env.reset(seed=42)
        sim = env.nav.sim
        x, y, r = env.nav.discs[0]
        sim.robot.set(x-r-1, y, x+r+1, y, 0., 0., 0.)
        _, reward, done, event = sim.step(ActionXY(2*(r+1)/DT, 0.))
        self.assertTrue(done)
        self.assertIsInstance(event, Collision)
        self.assertLess(reward, 0)

    def test_playback_controls(self):
        import pygame as pg
        from drone_rl.replay import replay
        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy"):
            key = lambda k: pg.event.Event(pg.KEYDOWN, key=k)
            click = lambda x: pg.event.Event(pg.MOUSEBUTTONDOWN, pos=(x, 783), button=1)
            events = [[key(pg.K_SPACE)], [click(420)], [pg.event.Event(pg.MOUSEBUTTONUP)],
                      [click(1055), key(pg.K_RIGHT)], [key(pg.K_LEFT)], [key(pg.K_ESCAPE)]]
            with patch.object(pg.event, "get", side_effect=events):
                replay(DroneCleanupEnv(), None, 42)
