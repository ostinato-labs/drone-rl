"""Time-aligned, horizontal route projections in MuJoCo's visualization layer."""

from dataclasses import dataclass
from math import atan2, degrees

import mujoco as mj
import numpy as np

from .env import CRUISE, RETURN
from .navigation import DT, RADIUS, metres
from .planning import HOME

# Colors are shared with the export legend. Geometry lives only in MjvScene.
INK = "#062431"
FLOWN = "#ffbb32"
PLANNED = "#33ebff"
DIRECT = "#ff5657"
GRID = "#fafbff"
WHITE = "#ffffff"


def length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


@dataclass(eq=False)
class Leg:
    start: float
    end: float
    path: np.ndarray
    grid: np.ndarray
    category: str
    crossing: np.ndarray | None

    @property
    def blocked(self):
        return self.crossing is not None

    @classmethod
    def record(cls, env, action, start):
        # env.path contains the *executed planner samples*, before flight smoothing.
        path = np.array([metres(p) for p in env.path])
        goal = HOME if action == RETURN else env.points[action]
        # Use the exact waypoints produced on this step, before ORCA tracking.
        # A truncated flight must not show a goal beyond its recorded endpoint.
        complete = env.path[-1] == goal
        raw = env.nav.raw_path if complete else []
        grid = np.asarray(raw).reshape(-1, 2)
        category = "home" if action == RETURN else env.profiles[action].fields["category"]
        delta = path[-1] - path[0]
        crossing = None
        for x, y, r in env.nav.discs:
            v = np.array([x, y]) - path[0]
            fraction = np.clip((v @ delta) / max(delta @ delta, 1.0e-10), 0.0, 1.0)
            if np.linalg.norm(v - fraction * delta) < r + RADIUS:
                crossing = path[0] + fraction * delta
                break
        return cls(start, env.elapsed, path, grid, category if complete else "end", crossing)

    @property
    def direct(self):
        return float(np.linalg.norm(self.path[-1] - self.path[0]))

    def sections(self, flight, t):
        # Sample the recorded rigid-body state, not the intended trajectory.
        k = round(min(max(t, self.start), self.end) / flight.dt)
        first = round(self.start / flight.dt)
        steps = np.arange(first, k, max(1, round(0.10 / flight.dt)))
        actual = flight.states[np.append(steps, k), :2]
        i = max(0, int((t - self.start) / DT))
        future = np.vstack((actual[-1], self.path[i + 1 :]))
        return actual, future


def orient(cam, model, leg, perspective=False):
    """Frame all waypoints in the river map or the oblique lab camera."""
    delta = leg.path[-1] - leg.path[0]
    right = delta / leg.direct if leg.direct > 1.0e-8 else np.array([1.0, 0.0])
    up = np.array([-right[1], right[0]])
    points = np.vstack((leg.grid, leg.path))
    x, y = points @ right, points @ up
    height = max(26.0, np.ptp(x) * 0.74, np.ptp(y) * 1.6)
    cam.lookat[:2] = ((x.min() + x.max()) * right + (y.min() + y.max()) * up) / 2
    cam.lookat[2] = 0
    cam.azimuth = degrees(atan2(up[1], up[0]))
    cam.elevation, cam.distance, cam.orthographic = -90.0, 42.0, 1
    if perspective:
        cam.orthographic = 0
        cam.azimuth += 180.0
        cam.elevation = -41.0
        cam.lookat[2] = 5.7
        cam.distance = height * 1.32
    else:
        model.vis.global_.fovy = height


ZERO = np.zeros(3)
IDENTITY = np.eye(3).reshape(-1)
COLORS = {
    c: np.frombuffer(bytes.fromhex(c[1:] + "ff"), np.uint8).astype(np.float32) / 255
    for c in (INK, FLOWN, PLANNED, DIRECT, GRID, WHITE)
}
CAP = mj.mjtGeom.mjGEOM_CAPSULE
DISC = mj.mjtGeom.mjGEOM_CYLINDER


def _new(scene, kind, color, size=ZERO, pos=ZERO):
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("Insufficient MuJoCo visualization geometry capacity")
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(g, kind, size, pos, IDENTITY, COLORS[color])
    g.category = mj.mjtCatBit.mjCAT_DECOR
    g.castshadow = 0
    g.specular = 0.0
    g.emission = 0.17
    return g


def _stroke(scene, a, b, z, radius, color):
    if np.linalg.norm(b - a) < 1.0e-5:
        return
    g = _new(scene, CAP, color)
    mj.mjv_connector(g, CAP, radius, np.array([*a, z]), np.array([*b, z]))


def _dot(scene, pt, z, radius, color):
    _new(scene, DISC, color, np.array([radius, 0.012, 0.0]), np.array([*pt, z]))


def _line(scene, points, z, radius, color, dash=None):
    # Space dashes by arc length so the pattern stays fixed when the drone moves.
    if len(points) < 2:
        return
    if dash is None:
        segments = zip(points, points[1:])
    else:
        p = points[::-1]
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        starts = np.arange(0.0, distances[-1], dash[0] + dash[1])
        marks = np.minimum(starts[:, None] + [0.0, dash[0]], distances[-1])
        edges = np.stack([np.interp(marks, distances, axis) for axis in p.T], axis=-1)
        segments = edges
    for a, b in segments:
        if z > CRUISE:
            _stroke(scene, a, b, z, radius + 0.065, INK)
        _stroke(scene, a, b, z + 0.10, radius, color)


def _beacon(scene, xy, base, top, color):
    start, end = np.r_[xy, base], np.r_[xy, top]
    g = _new(scene, CAP, color)
    mj.mjv_connector(g, CAP, 0.055, start, end)
    _new(scene, mj.mjtGeom.mjGEOM_SPHERE, color, np.array([0.42, 0.0, 0.0]), end)
    if base < 0.6:
        _dot(scene, xy, base, 0.82, color)


def decorate(scene, flight, t, phase="flight", perspective=False, *, direct=True):
    """Append only the current leg. Rebuilding from time also handles seeking backwards."""
    leg = flight.leg_at(t)
    if leg is None:
        return
    actual, future = leg.sections(flight, t)
    start, goal = leg.path[[0, -1]]
    # The lab view places the paths at cruise altitude, the overhead map above the piers.
    base = CRUISE - 0.24 if perspective else 10.35
    if direct and leg.blocked:
        _line(scene, leg.path[[0, -1]], base - 0.55, 0.12, DIRECT, (0.36, 0.60))
        axis = (goal - start) / max(leg.direct, 1e-8)
        for sign in (-1.0, 1.0):
            arm = 0.63 * (axis + sign * np.array([-axis[1], axis[0]]))
            _stroke(scene, leg.crossing - arm, leg.crossing + arm, 10.0, 0.26, INK)
            _stroke(scene, leg.crossing - arm, leg.crossing + arm, 10.12, 0.18, DIRECT)
    if phase in ("grid", "plan"):
        _line(scene, leg.grid, base - 0.25, 0.105 if phase == "grid" else 0.06, GRID)
        if phase == "grid":
            for pt in leg.grid[1:-1]:
                _dot(scene, pt, base + 0.03, 0.20, GRID)
    if phase in ("plan", "flight"):
        _line(scene, future if phase == "flight" else leg.path, base, 0.16, PLANNED, (1.12, 0.85))
        if phase == "flight":
            _line(scene, actual, base + 0.20, 0.18, FLOWN)
    if perspective:
        _beacon(scene, start, 0.68, CRUISE, WHITE)
        _beacon(scene, goal, 0.68 if leg.category == "home" else 0.12, CRUISE, PLANNED)
        return
    for pt, radius, color in [(start, 0.54, WHITE), (goal, 0.83, PLANNED)]:
        for i, (r, c) in enumerate(
            [(radius + 0.09, INK), (radius, color), (radius * 0.71, INK), (radius * 0.35, color)]
        ):
            _dot(scene, pt, 11.0 + i * 0.03, r, c)
    if phase == "flight":
        # A map symbol at the simulated XY position keeps the X2 legible at slide scale.
        center = actual[-1]
        for i, (r, c) in enumerate([(1.24, INK), (1.15, FLOWN), (1.02, INK)]):
            _dot(scene, center, 11.2 + i * 0.03, r, c)
        for sign in (-1.0, 1.0):
            arm = np.array([0.42, 0.42 * sign])
            _stroke(scene, center - arm, center + arm, 11.36, 0.095, WHITE)
            for pt in (center - arm, center + arm):
                _dot(scene, pt, 11.48, 0.275, WHITE)
                _dot(scene, pt, 11.52, 0.14, INK)
