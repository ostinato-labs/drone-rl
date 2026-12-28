"""One CrowdNav robot in a static scene. Internal coordinates are metres."""
from configparser import ConfigParser
from math import cos, dist, pi, sin

import rvo2

from crowd_sim.envs import CrowdSim
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.human import Human
from crowd_sim.envs.utils.info import Collision, ReachGoal
from crowd_sim.envs.utils.robot import Robot

from . import urban as canal
from .planning import ALL_PLANNERS, CELL, HOME, SIZE, grid_path, turns

DT = .25
SPEED = 5.
RADIUS = .48
MARGIN = .35
CONFIG = ConfigParser()
CONFIG.read_dict({
    "robot": dict(visible=False, v_pref=SPEED, radius=RADIUS, policy="orca", sensor="coordinates"),
    "fixed": dict(visible=True, v_pref=0, radius=1, policy="linear", sensor="coordinates"),
})


def metres(point):
    return tuple((i + .5) * CELL for i in point)


def grid(point):
    return tuple(i / CELL - .5 for i in point)


class Navigation:
    def __init__(self, rng, horizon, planner="shortcut", waypoint_plan=None, *, urban=False):
        if planner not in ALL_PLANNERS:
            raise ValueError(f"Unknown planner {planner}")
        self.planner = planner
        self.waypoint_plan = waypoint_plan
        self.raw_path = []
        self.bounds = canal.BOUNDS if urban else ((CELL / 2,) * 2, (CELL * (SIZE - .5),) * 2)
        if urban:
            self.discs = list(canal.OBSTACLES)
        else:
            self.discs = []
            for x, y, radius in [(6, 6, 3.5), (17, 9, 4.2), (10, 16, 3.8)]:
                center = metres((x + int(rng.integers(-1, 2)), y + int(rng.integers(-1, 2))))
                self.discs.append((*center, radius))
        fixed = []
        # CrowdSim uses a zero-speed agent for each immovable circular obstacle.
        for x, y, radius in self.discs:
            center = (x, y)
            obstacle = Human(CONFIG, "fixed")
            obstacle.set(*center, *center, 0., 0., 0., radius=radius)
            fixed.append(obstacle)
        self.blocked = {
            (x, y) for x in range(SIZE) for y in range(SIZE)
            if not self.inside(metres((x, y))) or any(
                dist(metres((x, y)), (cx, cy)) < r + RADIUS + .6 for cx, cy, r in self.discs
            )
        }
        robot = Robot(CONFIG, "robot")
        robot.set(*metres(HOME), *metres(HOME), 0., 0., 0.)
        self.sim = CrowdSim(robot, fixed, DT, horizon)
        # RVO2 obstacle polygons never yield to the drone. Only one moving agent.
        self.solver = rvo2.PyRVOSimulator(DT, 10., 0, 2., 1., RADIUS + .10, SPEED)
        self.solver.addAgent(metres(HOME))
        for cx, cy, r in self.discs:
            radius = r / cos(pi/32)
            self.solver.addObstacle([(cx + radius*cos(i*pi/16), cy + radius*sin(i*pi/16))
                                     for i in range(32)])
        self.solver.processObstacles()

    def inside(self, xy):
        low, high = self.bounds
        return all(lo <= v <= hi for lo, v, hi in zip(low, xy, high))

    def visible(self, start, goal):
        """Exact swept-disc clearance against the same obstacle envelopes as the learned planner."""
        x,y = metres(start)
        dx,dy = CELL*(goal[0]-start[0]), CELL*(goal[1]-start[1])
        denom = max(1e-12,dx*dx+dy*dy)
        for cx,cy,r in self.discs:
            t = min(1.,max(0.,((cx-x)*dx+(cy-y)*dy)/denom))
            if (x+t*dx-cx)**2+(y+t*dy-cy)**2 < (r+RADIUS+MARGIN)**2:
                return False
        return True

    def route(self, start, goal):
        """Use a common ORCA tracker. Only the original method takes visibility shortcuts."""
        if start == goal:
            self.raw_path = [metres(start)]
            return
        if self.planner == "ppo":
            if self.waypoint_plan is None:
                raise ValueError("PPO routing requires a trained waypoint policy")
            decision = self.waypoint_plan(start, goal)
            self.raw_path = decision.path
            yield from self.raw_path[1:]
            return
        path = grid_path(start, goal, self.blocked, self.planner, visible=self.visible)
        self.raw_path = list(map(metres,path))
        if self.planner == "theta":
            yield from self.raw_path[1:]
            return
        if self.planner != "shortcut":
            yield from map(metres, turns(path))
            return
        nodes = self.raw_path
        i = 0
        while i < len(nodes)-1:
            for j in range(len(nodes)-1, i, -1):
                if self.solver.queryVisibility(nodes[i], nodes[j], RADIUS + .35):
                    break
            yield nodes[j]
            i = j

    def fly(self, start, goal, budget, elapsed):
        robot = self.sim.robot
        robot.set(*metres(start), *metres(goal), 0., 0., 0.)
        self.sim.global_time = elapsed
        self.solver.setAgentPosition(0, robot.get_position())
        self.solver.setAgentVelocity(0, (0., 0.))
        path = [start]
        reward = 0.
        for waypoint in self.route(start, goal):
            robot.gx, robot.gy = waypoint
            for _ in range(100):
                duration = (len(path)-1)*DT
                if duration + DT > budget:
                    return path, budget, reward, "budget"
                dx, dy = waypoint[0] - robot.px, waypoint[1] - robot.py
                scale = SPEED / max(SPEED*DT, dist(robot.get_position(), waypoint))
                self.solver.setAgentPrefVelocity(0, (dx*scale, dy*scale))
                self.solver.doStep()
                velocity = ActionXY(*self.solver.getAgentVelocity(0))
                _, penalty, _, event = self.sim.step(velocity)
                reward += penalty
                path.append(grid(robot.get_position()))
                if isinstance(event, Collision):
                    return path, duration+DT, reward, "collision"
                if isinstance(event, ReachGoal) and dist(robot.get_position(), waypoint) < 1e-4:
                    robot.set_position(waypoint)
                    self.solver.setAgentPosition(0, waypoint)
                    path[-1] = grid(waypoint)
                    break
            else:
                return path, (len(path)-1)*DT, reward-4, "blocked"
        if path[-1] != goal:
            # An exhausted PPO plan remains a failed leg, with no fallback search.
            return path, (len(path)-1)*DT, reward-4, "blocked"
        return path, (len(path)-1)*DT, reward, "arrived"
