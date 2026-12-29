"""Analytic canal current and time-parameterized single-UAV flight in metres.

All airframe parameters and power units are illustrative simulation settings.
The cruise layer uses the same conservative obstacle envelopes as Navigation.
"""

from functools import lru_cache
from math import acos, ceil, dist, sqrt
from typing import NamedTuple

import numpy as np

from ..planning import CELL, HOME, SIZE, grid_path, turns
from ..urban import BOUNDS, BRIDGE_Y, OBSTACLES, can_descend

DT = 0.25
SPEED = (5.0, 4.4)
ACCEL = (3.5, 2.9)
HOVER = (0.33, 0.40)
WIND = (0.8, -0.5)
DRAG = 0.00025
THRUST = 0.002
TURN_RATE = 3.0
CLEARANCE = 0.48 + 0.35
DISCS = tuple((x, y, (r + CLEARANCE) ** 2) for x, y, r in OBSTACLES)


def _point(p):
    return float(p[0]), float(p[1])


def _metres(p):
    return (p[0] + 0.5) * CELL, (p[1] + 0.5) * CELL


HOME_XY = _metres(HOME)


def safe(xy, down=False):
    x, y = _point(xy)
    lo, hi = BOUNDS
    return (
        lo[0] <= x <= hi[0]
        and lo[1] <= y <= hi[1]
        and all((x - i) ** 2 + (y - j) ** 2 >= r2 for i, j, r2 in DISCS)
        and (not down or can_descend(x, y))
    )


def visible(a, b):
    """Exact straight segment vs inflated obstacle discs including endpoints."""
    x, y = _point(a)
    u, v = _point(b)
    lo, hi = BOUNDS
    if not (lo[0] <= x <= hi[0] and lo[0] <= u <= hi[0] and lo[1] <= y <= hi[1] and lo[1] <= v <= hi[1]):
        return False
    dx, dy = u - x, v - y
    scale = 1 / max(1e-20, dx * dx + dy * dy)
    for cx, cy, r2 in DISCS:
        t = min(1.0, max(0.0, ((cx - x) * dx + (cy - y) * dy) * scale))
        if (x + t * dx - cx) ** 2 + (y + t * dy - cy) ** 2 < r2 - 1e-10:
            return False
    return True


GRID = {(i, j): _metres((i, j)) for i in range(SIZE) for j in range(SIZE)}
BLOCKED = {
    p
    for p, (x, y) in GRID.items()
    if not safe((x, y)) or any((x - i) ** 2 + (y - j) ** 2 < (r + 1.08) ** 2 for i, j, r in OBSTACLES)
}
INDEX = {xy: p for p, xy in GRID.items() if p not in BLOCKED}
FREE = tuple(INDEX)
CELLS = tuple(p for p in FREE if safe(p, True))
_XY = (np.asarray(FREE), np.asarray(CELLS))


def _distances(xy, down):
    d = _XY[bool(down)] - xy
    return np.einsum("ij,ij->i", d, d)


def snap(xy, down=False):
    return (CELLS if down else FREE)[int(_distances(xy, down).argmin())]


def _connector(xy):
    if xy in INDEX:
        return INDEX[xy]
    distances = _distances(xy, False)
    nearest = FREE[int(distances.argmin())]
    if visible(xy, nearest):
        return INDEX[nearest]
    for i in np.argsort(distances):
        if visible(xy, FREE[i]):
            return INDEX[FREE[i]]
    raise ValueError("No safe connection to grid")


@lru_cache(maxsize=65536)
def _seen(a, b):
    return visible(GRID[a], GRID[b])


@lru_cache(maxsize=8192)
def _path(a, b, planner):
    cells = grid_path(a, b, BLOCKED, planner, visible=_seen)
    return tuple(GRID[p] for p in (cells if planner == "theta" else [a, *turns(cells)]))


def route(start, goal, planner="theta", *, observed=None):
    """Grid route with checked continuous endpoint connections and short final approaches."""
    a, b = _point(start), _point(goal)
    if not callable(planner) and planner not in ("theta", "astar8", "dijkstra8"):
        raise ValueError("Unknown planner")
    if not safe(a) or not safe(b):
        raise ValueError("Unsafe endpoint")
    if a == b:
        return [a]
    if callable(planner):
        path = planner(a, b, observed=observed)
        if (
            not path
            or path[0] != a
            or path[-1] != b
            or not all(visible(x, y) for x, y in zip(path, path[1:]))
        ):
            raise ValueError("Invalid waypoint route")
        return path
    if (planner == "theta" or dist(a, b) <= 3.0) and visible(a, b):
        return [a, b]
    path = list(_path(_connector(a), _connector(b), planner))
    if path[0] != a:
        if len(path) > 1 and visible(a, path[1]):
            path[0] = a
        else:
            path.insert(0, a)
    if path[-1] != b:
        if len(path) > 1 and visible(path[-2], b):
            path[-1] = b
        else:
            path.append(b)
    if not all(visible(x, y) for x, y in zip(path, path[1:])):
        raise ValueError("Unsafe flight segment")
    return path


class Motion(NamedTuple):
    times: np.ndarray
    xy: np.ndarray
    energy: np.ndarray


def hover_power(loaded=False):
    return HOVER[bool(loaded)]


def leg_seconds(distance, loaded=False):
    a, v = ACCEL[bool(loaded)], SPEED[bool(loaded)]
    return 2 * sqrt(distance / a) if distance <= v * v / a else distance / v + v / a


def motion(path, loaded=False):
    return _motion(tuple(map(_point, path)), bool(loaded))


@lru_cache(maxsize=4096)
def _motion(path, loaded):
    """Rest-to-rest trapezoidal speed, yaw dwell, air-relative drag and thrust costs."""
    accel = ACCEL[loaded]
    hover = hover_power(loaded)
    times = [0.0]
    xy = [path[0]]
    energy = [0.0]
    previous = None
    for start, end in zip(path, path[1:]):
        length = dist(start, end)
        if length == 0:
            continue
        dx, dy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
        if previous is not None:
            angle = acos(min(1.0, max(-1.0, dx * previous[0] + dy * previous[1])))
            if angle > 1e-6:
                turn = angle / TURN_RATE
                n = ceil(turn / DT)
                for _ in range(n):
                    times.append(times[-1] + turn / n)
                    energy.append(energy[-1] + hover * 1.1 * turn / n)
                    xy.append(start)
        previous = dx, dy
        duration = leg_seconds(length, loaded)
        n = ceil(duration / DT)
        h = duration / n
        peak = min(SPEED[loaded], sqrt(accel * length))
        ramp = peak / accel
        departure = times[-1]
        for i in range(1, n + 1):
            t = h * i
            if t <= ramp:
                distance = 0.5 * accel * t * t
            elif duration - t <= ramp:
                distance = length - 0.5 * accel * (duration - t) ** 2
            else:
                distance = peak * (t - 0.5 * ramp)
            mid = t - 0.5 * h
            v = min(peak, mid * accel, (duration - mid) * accel)
            relative = (dx * v - WIND[0]) ** 2 + (dy * v - WIND[1]) ** 2
            power = hover + DRAG * relative**1.5 + THRUST * (accel**2 if v < peak else 0.0)
            times.append(departure + t)
            energy.append(energy[-1] + power * h)
            xy.append(end if i == n else (start[0] + dx * distance, start[1] + dy * distance))
    result = Motion(np.array(times), np.array(xy), np.array(energy))
    for array in result:
        array.setflags(write=False)
    return result


# Lateral streamlines oscillate in the local cross-section, slowing near banks.
# A compressed coordinate through the bridge span accelerates downstream flow.
PERIOD_SCALE = 20.0
SWAY = 0.12
BRIDGE_WIDTH = 3.0
CONTRACTION = 0.4


def _warp(u, shift):
    f = np.exp(shift)
    return u * f / (1.0 + u * (f - 1.0))


def _stream(x, y, t):
    fraction = _warp((x - 3.0) / 34.0, -SWAY * np.sin(t / PERIOD_SCALE + y / 8.0))
    return fraction, 0.11 + 0.115 * 4 * fraction * (1.0 - fraction)


def flow(xy, t):
    """Local water velocity, in metres per second."""
    xy = np.asarray(xy, float)
    x, y = xy[..., 0], xy[..., 1]
    _, speed = _stream(x, y, t)
    bridge = np.tanh((y - BRIDGE_Y) / BRIDGE_WIDTH)
    vy = (
        -speed
        * (1.0 + 0.15 * np.sin(t / PERIOD_SCALE))
        / (1.0 - CONTRACTION / BRIDGE_WIDTH * (1.0 - bridge**2))
    )
    vy = np.where(y <= 1.0, 0.0, vy)
    vx = (
        (x - 3.0)
        * (37.0 - x)
        / 34.0
        * SWAY
        * np.cos(t / PERIOD_SCALE + y / 8.0)
        * (1.0 / PERIOD_SCALE + vy / 8.0)
    )
    return np.stack((vx, vy), axis=-1)


def drift(xy, t, dt):
    """Move floating objects along streamlines. Retain them at the downstream boundary."""
    xy = np.asarray(xy, float)
    x, y = xy[..., 0], xy[..., 1]
    u, speed = _stream(x, y, t)
    dt = np.asarray(dt, float)
    integral = dt + 0.15 * PERIOD_SCALE * (np.cos(t / PERIOD_SCALE) - np.cos((t + dt) / PERIOD_SCALE))
    dest = y - CONTRACTION * np.tanh((y - BRIDGE_Y) / BRIDGE_WIDTH) - speed * integral
    yy = dest
    for _ in range(3):
        b = np.tanh((yy - BRIDGE_Y) / BRIDGE_WIDTH)
        yy = yy - (yy - CONTRACTION * b - dest) / (1.0 - CONTRACTION / BRIDGE_WIDTH * (1.0 - b * b))
    yy = np.maximum(1.0, yy)
    xx = 3.0 + 34.0 * _warp(u, SWAY * np.sin((t + dt) / PERIOD_SCALE + yy / 8.0))
    return np.stack((np.clip(xx, 3.0, 37.0), yy), axis=-1)


def tracks(points, tmax):
    """Deterministic integer-second trajectories, independent of policy action timing."""
    points = np.asarray(points, float).reshape(-1, 2)
    result = drift(points, 0.0, np.arange(ceil(tmax) + 1)[:, None])
    result[0] = points
    return result
