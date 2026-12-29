"""Single-UAV semi-Markov cleanup with bounded perception and moving targets.

Only the observation, including its action mask, is available to controllers.
Simulator ground truth is used for sensing, dynamics and collision/outcome checks.
"""

from functools import lru_cache
from math import dist
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..objectives import PRIMARY, RewardWeights, metrics
from ..semantics import MOCKS, VOCAB, encode
from ..urban import BRIDGE_Y, HALF_DECK, TREES
from . import schema as s
from . import physics as ph

HIGH, LOW = 8.0, 0.65
FOV, DETAIL, GRIP_RADIUS = 14.0, 5.0, 1.15
DESCENT, GRIP, ASCENT, DROP, UNWRAP = 3.75, 1.5, 3.75, 2.0, 6.0
SURVEY_TIME, INSPECT_TIME, OFFSET = 1.5, 2.6, 2.0
HOME = np.asarray(ph.HOME_XY, float)
SECTORS = np.array([ph.snap((x, y)) for y in (41.0, 19.0, 5.0) for x in (9.0, 19.0, 31.0)])
CELLS = np.asarray(ph.CELLS, float)
SECTOR_FOOTPRINTS = (np.linalg.norm(SECTORS[:, None, :] - CELLS[None, :, :], axis=2) <= FOV) & (
    np.abs((SECTORS[:, None, 1] + CELLS[None, :, 1]) * 0.5 - BRIDGE_Y) > HALF_DECK
)
SECTOR_WEIGHTS = SECTOR_FOOTPRINTS / np.maximum(1, SECTOR_FOOTPRINTS.sum(axis=1, keepdims=True))
EDGE = sum(len(v) for k, v in list(VOCAB.items())[:4])
EDGE_WIDTH = len(VOCAB["exposed_edge"])
# The public map contains occluding structures. The camera cannot look through the deck.


@lru_cache(maxsize=8192)
def cost(start, goal, planner, loaded):
    m = ph.motion(ph.route(start, goal, planner), loaded)
    return float(m.times[-1]), float(m.energy[-1])


def pickup_probabilities(profile, open_side, side):
    """Illustrative conditional mock probabilities. Never an observation feature."""
    delta = abs(int(open_side) - int(side))
    delta = min(delta, 4 - delta)
    # A visible free edge can be approached head-on, crosswise, or from behind.
    # If no edge is exposed the original fixture already encodes the high risk.
    if profile.fields["exposed_edge"] == "yes":
        loss = (0.0, 0.30, 0.62)[delta]
    else:
        loss = 0.0
    success = profile.success * (1.0 - loss)
    tangle = profile.tangle + 0.26 * profile.success * loss
    return success, tangle


def view_fields(profile, close, side, open_side):
    """At a distance only the item category can be resolved. Unknown bits are zero."""
    row = encode(profile.fields)
    if not close:
        row[len(VOCAB["category"]) :] = 0
    elif profile.fields["exposed_edge"] == "yes" and side != open_side:
        # Only one of the four views shows the exposed edge. The other views
        # do not establish that no edge exists anywhere.
        row[EDGE : EDGE + EDGE_WIDTH] = (0, 0, 1)
    return row


class ActiveEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        semantics=True,
        active=True,
        planner="theta",
        budget=PRIMARY,
        record=False,
        current=True,
        lead=True,
        weights=RewardWeights(),
        verify=False,
    ):
        if not callable(planner) and planner not in ("theta", "astar8", "dijkstra8"):
            raise ValueError("Choose theta, astar8, dijkstra8 or a waypoint planner")
        self.semantics, self.active, self.budget = semantics, active, budget
        self.lead = lead
        self.verify = verify
        self.planner, self.record, self.current, self.weights = planner, record, current, weights
        self.action_space = spaces.Discrete(s.COUNT)
        self.observation_space = spaces.Dict(
            {
                "options": spaces.Box(-5.0, 5.0, (s.COUNT, s.FEATURES), np.float32),
                "state": spaces.Box(0.0, 1.0, (s.STATE,), np.float32),
                "mask": spaces.MultiBinary(s.COUNT),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        points = []
        for j in rng.permutation(len(CELLS)):
            p = CELLS[j]
            if all(dist(p, q) >= 4.0 for q in [HOME, *points]):
                points.append(p)
                if len(points) == s.N:
                    break
        self.initial_points = np.array(points, float)
        self.profiles = [MOCKS[i] for i in rng.choice(len(MOCKS), s.N, replace=False)]
        self.draws = rng.random(s.N)
        self.open_sides = rng.integers(0, 4, size=s.N)
        self.tracks = ph.tracks(self.initial_points, self.budget.seconds) if self.current else None
        self.elapsed = self.energy = 0.0
        self.pos = HOME.copy()
        self.z = HIGH
        self.carrying = self.target = self.side = -1
        self.tangles = self.collisions = self.attempts = self.delivered = 0
        self.legs = self.arrivals = self.scans = self.surveys = self.lost = 0
        self.seen = np.zeros(s.N, bool)
        self.inspected = np.zeros(s.N, bool)
        self.near = np.zeros(s.N, bool)
        self.covered = np.zeros(len(CELLS), bool)
        self.tried = np.zeros(s.N, bool)
        self.closed = np.zeros(s.N, bool)
        self.removed = np.zeros(s.N, bool)
        self.explored = np.zeros(s.LOOK, bool)
        self.last_xy = np.zeros((s.N, 2))
        self.last_t = np.zeros(s.N)
        self.trace = []
        self.done = False
        self.event = "ready"
        self._detect(self.pos, 0.0)
        self._frame(0.0, self.pos, HIGH, 0.0, "start", [])
        return self._observe(), self._info()

    def points_at(self, t):
        if self.tracks is None:
            return self.initial_points.copy()
        i = min(int(t), len(self.tracks) - 2)
        return self.tracks[i] + (t - i) * (self.tracks[i + 1] - self.tracks[i])

    def _detect(self, xy, t):
        pts = self.points_at(t)
        delta = pts - xy
        visible = (np.einsum("ij,ij->i", delta, delta) <= FOV**2) & ~self.removed
        # The deck occludes objects beneath it. An oblique ray also hits the
        # deck when it passes through the bridge footprint at deck elevation.
        visible &= np.abs(pts[:, 1] - BRIDGE_Y) > HALF_DECK
        visible &= np.abs((pts[:, 1] + xy[1]) * 0.5 - BRIDGE_Y) > HALF_DECK
        # Tree canopies screen the water immediately beneath them.
        for x, y, r in TREES:
            if abs(x - xy[0]) < FOV + r:
                visible &= (pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2 > r * r
        self.seen |= visible
        self.near |= visible & (np.einsum("ij,ij->i", delta, delta) <= DETAIL**2)
        self.covered |= ((CELLS[:, 0] - xy[0]) ** 2 + (CELLS[:, 1] - xy[1]) ** 2 <= FOV**2) & (
            np.abs((CELLS[:, 1] + xy[1]) * 0.5 - BRIDGE_Y) > HALF_DECK
        )
        self.last_xy[visible] = pts[visible]
        self.last_t[visible] = t
        return visible

    def _frame(self, t, xy, z, e, phase, path):
        if not self.record:
            return
        frame = dict(
            t=float(t),
            xyz=(*xy, float(z)),
            points=self.points_at(t),
            seen=self.seen.copy(),
            near=self.near.copy(),
            inspected=self.inspected.copy(),
            last_xy=self.last_xy.copy(),
            last_t=self.last_t.copy(),
            removed=self.removed.copy(),
            carrying=self.carrying,
            phase=phase,
            target=self.target,
            side=self.side,
            path=path,
            energy=float(e),
            delivered=self.delivered,
            attempts=self.attempts,
            tangles=self.tangles,
            legs=self.legs,
            arrivals=self.arrivals,
        )
        if self.trace and self.trace[-1]["t"] >= t - 1e-9:
            self.trace[-1] = frame
        else:
            self.trace.append(frame)

    def _estimate(self):
        # Dead reckon from stored observations. Never query hidden tracks here.
        age = np.maximum(0.0, self.elapsed - self.last_t)
        vel = np.zeros((s.N, 2))
        if self.current:
            for i in np.flatnonzero(self.seen & ~self.closed):
                vel[i] = ph.flow(self.last_xy[i], self.last_t[i])
        pos = self.last_xy + vel * age[:, None]
        pos = np.clip(pos, (3.0, 1.0), (37.0, 49.0))
        return age, vel, pos

    def _observe(self):
        left_s = self.budget.seconds - self.elapsed
        left_e = self.budget.energy - self.energy
        age, vel, est = self._estimate()
        available = self.seen & ~self.closed
        n = s.COUNT
        rows = np.zeros((n, s.FEATURES), np.float32)
        mask = np.zeros(n, np.int8)
        rows[: s.LOOK, s.SCOUT] = 1.0
        rows[s.LOOK : s.PICK, s.INSPECT] = 1.0
        rows[s.PICK : s.END, s.RECOVER] = 1.0
        rows[s.END, s.RETURN] = 1.0
        goals = np.empty((n, 2))
        goals[: s.LOOK] = SECTORS
        goals[-1] = HOME
        # Cruise time estimates include acceleration and deceleration.
        d = np.linalg.norm(est - self.pos, axis=1)
        look_eta = d / 4.5 + 1.8
        intercept = est + vel * (look_eta + DESCENT + GRIP + 1.5)[:, None]
        self.forecast = np.clip(intercept, (3.0, 1.0), (37.0, 49.0))
        self.look_at = np.clip(est + vel * look_eta[:, None], (3.0, 1.0), (37.0, 49.0))
        goals[s.LOOK : s.PICK] = self.look_at
        goals[s.PICK : s.END] = np.repeat(self.forecast, 4, axis=0) + np.tile(s.SIDES, (s.N, 1)) * OFFSET
        delta = goals - self.pos
        length = np.linalg.norm(delta, axis=1)
        rows[:, s.DX : s.DY + 1] = delta / 50
        rows[:, s.DIST] = length / 50
        seconds = np.where(length > 1e-6, length / 4.5 + 1.8, 0.0)
        seconds[: s.LOOK] += SURVEY_TIME
        seconds[s.LOOK : s.PICK] += INSPECT_TIME
        seconds[s.PICK : s.END] += 1.5 + DESCENT + GRIP + ASCENT
        energy = seconds * ph.hover_power(False)
        home_dist = np.linalg.norm(goals - HOME, axis=1)
        back = np.where(home_dist > 1e-6, home_dist / 4.5 + 1.8, 0.0)
        back[s.PICK : s.END] += DROP
        back_e = back * ph.hover_power(False)
        back_e[s.PICK : s.END] = back[s.PICK : s.END] * ph.hover_power(True)
        # Refine the public lower-bound estimate through the actual bridge and
        # wire corridors. Use one grid anchor per sensed location, independently
        # of the unknown future drift, pickup result and true edge orientation.
        here = ph.snap(tuple(self.pos))
        start = ph.HOME_XY
        for j in range(s.PICK):
            if j < s.LOOK:
                if self.explored[j]:
                    continue
                anchor = tuple(SECTORS[j])
                dwell = SURVEY_TIME
            else:
                i = j - s.LOOK
                if not available[i]:
                    continue
                anchor = ph.snap(tuple(self.look_at[i]))
                dwell = INSPECT_TIME
            outward = cost(here, anchor, self.planner, False)
            seconds[j] = outward[0] + dwell
            energy[j] = outward[1] + dwell * ph.hover_power()
            back[j], back_e[j] = cost(anchor, start, self.planner, False)
            if j >= s.LOOK:
                ii = slice(s.PICK + 4 * i, s.PICK + 4 * i + 4)
                landing = ph.snap(tuple(self.forecast[i]), down=True)
                home_t, home_e = cost(landing, start, self.planner, True)
                back[ii] = home_t + DROP
                back_e[ii] = home_e + DROP * ph.hover_power(True)
                out_t, out_e = cost(here, landing, self.planner, False)
                seconds[ii] = np.maximum(seconds[ii], out_t + DESCENT + GRIP + ASCENT + 1.5)
                energy[ii] = np.maximum(
                    energy[ii],
                    out_e + (DESCENT + GRIP + 1.5) * ph.hover_power() + ASCENT * 1.18 * ph.hover_power(True),
                )
        seconds[-1], energy[-1] = cost(here, start, self.planner, False)
        rows[:, s.TRIP_S] = seconds / 40
        rows[:, s.TRIP_E] = energy / 16
        rows[:, s.BACK_S] = back / 40
        rows[:, s.BACK_E] = back_e / 16
        rows[:, s.SLACK_S] = np.clip((left_s - seconds - back) / 30, -2, 2)
        rows[:, s.SLACK_E] = np.clip((left_e - energy - back_e) / 12, -2, 2)
        rows[: s.LOOK, s.FRESH] = SECTOR_WEIGHTS @ (~self.covered)
        mask[: s.LOOK] = ~self.explored
        mask[s.LOOK : s.PICK] = available & ~self.tried & self.active
        mask[s.PICK : s.END] = np.repeat(available, 4)
        for i in np.flatnonzero(available):
            # If no safe vertical column is predicted, survey or inspect to let
            # the target drift clear. Never consult the true trajectory here.
            dest = self.forecast[i]
            if not ph.safe(dest, down=True) and dist(dest, ph.snap(tuple(dest), down=True)) > GRIP_RADIUS:
                mask[s.PICK + 4 * i : s.PICK + 4 * i + 4] = 0
        for i in np.flatnonzero(available):
            j = s.PICK + 4 * i
            opts = rows[j : j + 4]
            opts[:, s.SIDE_X : s.SIDE_Y + 1] = s.SIDES
            opts[:, s.VX : s.VY + 1] = vel[i]
            opts[:, s.AGE] = age[i] / 300.0
            opts[:, s.CLOSE] = self.inspected[i]
            rows[s.LOOK + i, s.VX : s.CLOSE + 1] = opts[0, s.VX : s.CLOSE + 1]
            if self.semantics:
                profile = self.profiles[i]
                if self.inspected[i]:
                    for side in range(4):
                        opts[side, s.SEM :] = view_fields(profile, True, side, self.open_sides[i])
                    opts[:, s.OPEN] = opts[:, s.SEM + EDGE] - opts[:, s.SEM + EDGE + 1]
                else:
                    coarse = (
                        encode(profile.fields) if self.near[i] else view_fields(profile, False, None, None)
                    )
                    opts[:, s.SEM :] = coarse
                    rows[s.LOOK + i, s.SEM :] = coarse
        # Public feasibility estimates. Hard limits are applied in _spend and _fly.
        mask &= ((seconds + back <= left_s + 1e-8) & (energy + back_e <= left_e + 1e-8)).astype(np.int8)
        # Non-productive observation trips cannot earn a delivery in the final seconds.
        minimal = DESCENT + GRIP + ASCENT + DROP
        mask[: s.PICK] &= (
            (seconds[: s.PICK] + minimal <= left_s)
            & (energy[: s.PICK] + minimal * ph.hover_power(False) <= left_e)
        ).astype(np.int8)
        if self.verify:
            # Require an inspection attempt while one is still feasible.
            # This is a mission constraint, identical with or without semantics.
            mask[s.PICK : s.END] &= np.repeat(1 - mask[s.LOOK : s.PICK], 4)
        mask[s.END] = 1
        if self.done:
            mask[:-1] = 0
        # Preserve no target geometry or slot-specific state outside the sensor history.
        rows[~mask.astype(bool)] = 0.0
        self.mask = mask
        state = np.array(
            [
                *self.pos / 50,
                max(0.0, left_s) / 300,
                max(0.0, left_e) / 100,
                available.mean(),
                self.explored.mean(),
                self.delivered / s.N,
                self.attempts / s.N,
                self.tangles / s.N,
                self.scans / s.N,
                self.seen.mean(),
                self.elapsed / self.budget.seconds,
            ],
            np.float32,
        )
        return dict(options=rows, state=state, mask=mask.copy())

    def _cut(self):
        self.event = "battery empty" if self.energy >= self.budget.energy - 1e-7 else "timeout"
        self.done = True
        return False

    def _spend(self, seconds, phase, z=None):
        """Power and time accrue even when an operation is interrupted."""
        power = ph.hover_power(self.carrying >= 0)
        if z is not None:
            power *= 1.18 if z > self.z else 0.92
        duration = max(
            0.0, min(seconds, self.budget.seconds - self.elapsed, (self.budget.energy - self.energy) / power)
        )
        t, e, h0 = self.elapsed, self.energy, self.z
        if z is not None:
            self.z += (z - self.z) * (duration / seconds)
        self.elapsed = min(t + duration, self.budget.seconds)
        self.energy = min(e + power * duration, self.budget.energy)
        if self.record and duration > 0:
            for dt in np.arange(0.25, duration, 0.25):
                self._frame(t + dt, self.pos, h0 + (self.z - h0) * dt / duration, e + power * dt, phase, [])
        self._frame(self.elapsed, self.pos, self.z, self.energy, phase, [])
        if duration + 1e-8 < seconds:
            return self._cut()
        return True

    def _route_observations(self):
        """Only visible field values and dead-reckoned positions, excluding the task item."""
        if not self.semantics:
            return None
        ids = np.flatnonzero(self.seen & ~self.closed & (np.arange(s.N) != self.target))
        if not len(ids):
            return None
        fields = np.stack(
            [
                encode(self.profiles[i].fields)
                if self.near[i] or self.inspected[i]
                else view_fields(self.profiles[i], False, None, None)
                for i in ids
            ]
        )
        return self._estimate()[2][ids], fields

    def _fly(self, goal, phase):
        goal = np.asarray(goal, float)
        if dist(self.pos, goal) < 1e-7:
            return True
        self.legs += 1
        try:
            observed = self._route_observations() if callable(self.planner) else None
            path = ph.route(tuple(self.pos), tuple(goal), self.planner, observed=observed)
        except ValueError:
            self.event = "blocked"
            self.done = True
            return False
        self._last_path = path
        m = ph.motion(path, self.carrying >= 0)
        t, e = self.elapsed, self.energy
        cap = max(
            0.0, min(self.budget.seconds - t, np.interp(max(0.0, self.budget.energy - e), m.energy, m.times))
        )
        dt = min(cap, float(m.times[-1]))
        full = dt + 1e-8 >= m.times[-1]
        last = -1.0
        for k, tt in enumerate(m.times):
            if tt >= dt - 1e-8:
                break
            if tt - last >= 0.85:
                self._detect(m.xy[k], t + tt)
                last = tt
            if self.record:
                self._frame(t + tt, m.xy[k], HIGH, e + m.energy[k], phase, path)
        self.pos = goal.copy() if full else np.array([np.interp(dt, m.times, axis) for axis in m.xy.T])
        self.elapsed = min(t + dt, self.budget.seconds)
        self.energy = min(e + float(np.interp(dt, m.times, m.energy)), self.budget.energy)
        self._detect(self.pos, self.elapsed)
        self.arrivals += int(full)
        self._frame(self.elapsed, self.pos, self.z, self.energy, phase, path)
        return full or self._cut()

    def _survey(self, j):
        self.explored[j] = True
        if self._fly(SECTORS[j], "scout") and self._spend(SURVEY_TIME, "scan"):
            self._detect(self.pos, self.elapsed)
            self.surveys += 1
            self.event = "surveyed"

    def _inspect(self, i):
        self.tried[i] = True
        if not self._fly(ph.snap(tuple(self.look_at[i])), "inspect") or not self._spend(INSPECT_TIME, "scan"):
            return
        visible = self._detect(self.pos, self.elapsed)
        self.scans += 1
        self.inspected[i] = visible[i] and dist(self.pos, self.last_xy[i]) <= DETAIL
        self.event = "inspected" if self.inspected[i] else "occluded"

    def _miss(self):
        self.lost += 1
        self.event = "lost"

    def _recover(self, i, side):
        # One interception attempt per object; a missed interception is not a grab.
        self.closed[i] = True
        stage = self.forecast[i] + s.SIDES[side] * OFFSET
        if not ph.safe(stage):
            stage = np.asarray(ph.snap(tuple(stage)))
        if not self._fly(stage, "approach"):
            return
        visible = self._detect(self.pos, self.elapsed)
        if not visible[i]:
            self._miss()
            return
        seen = self.last_xy[i]
        v = np.asarray(ph.flow(seen, self.elapsed)) if self.current else np.zeros(2)
        # Track the moving object through the final approach and descent.
        goal = seen + v * (DESCENT + GRIP + 1.6) if self.lead else seen.copy()
        if not ph.safe(goal, down=True):
            anchor = ph.snap(tuple(goal), down=True)
            if dist(goal, anchor) > GRIP_RADIUS:
                self._miss()
                return
            goal = np.asarray(anchor)
        start = self.pos.copy()
        if not self._fly(goal, "intercept"):
            return
        if dist(start, goal) > 1e-6:
            # Use the executed final segment, not a direction that obstacles
            # might have prevented the drone from taking.
            prev = np.asarray(self._last_path[-2])
            self.side = int(np.argmax(s.SIDES @ (prev - self.pos)))
        if not self._spend(DESCENT, "descend", LOW) or not self._spend(GRIP, "grab"):
            return
        hit = dist(self.pos, self.points_at(self.elapsed)[i]) <= GRIP_RADIUS
        if hit:
            self.attempts += 1
            p, q = pickup_probabilities(self.profiles[i], self.open_sides[i], self.side)
            if self.draws[i] < p:
                self.carrying = i
                self.removed[i] = True
                self.event = "picked"
            elif self.draws[i] < p + q:
                self.tangles += 1
                self.event = "tangled"
                if not self._spend(UNWRAP, "disentangle"):
                    return
            else:
                self.event = "missed"
        else:
            self._miss()
        if not self._spend(ASCENT, "ascend", HIGH):
            return
        if self.carrying >= 0:
            if self._fly(HOME, "return") and self._spend(DROP, "drop"):
                self.delivered += 1
                self.carrying = -1
                self.event = "drop"

    def _info(self):
        return dict(
            event=self.event,
            delivered=self.delivered,
            attempts=self.attempts,
            tangles=self.tangles,
            collisions=self.collisions,
            seconds=float(self.elapsed),
            energy=float(self.energy),
            legs=self.legs,
            arrivals=self.arrivals,
            discovered=int(self.seen.sum()),
            scans=self.scans,
            inspected=int(self.inspected.sum()),
            surveys=self.surveys,
            lost=self.lost,
            home=bool(dist(self.pos, HOME) < 1e-6 and self.z == HIGH),
            carrying=int(self.carrying),
        )

    def metrics(self):
        return metrics(self.delivered, self.energy, self.tangles, self.attempts, self.arrivals, self.legs)

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset after a terminal transition")
        if not self.action_space.contains(action):
            raise ValueError("Invalid action index")
        a = int(action)
        self.event = "ready"
        t, e, w, d = self.elapsed, self.energy, self.tangles, self.delivered
        kind, self.target, self.side = s.decode(a)
        if not self.mask[a]:
            self.event = "invalid"
            self._spend(1.0, "scan")
        elif kind == "scout":
            self._survey(a)
        elif kind == "inspect":
            self._inspect(self.target)
        elif kind == "recover":
            self._recover(self.target, self.side)
        else:
            if self._fly(HOME, "return"):
                self.event = "return"
                self.done = True
        if self.z == HIGH:
            self._detect(self.pos, self.elapsed)
        outcome = self.event
        if not self.done and (
            self.elapsed >= self.budget.seconds - 1e-8 or self.energy >= self.budget.energy - 1e-8
        ):
            self._cut()
        if not self.done and self.closed.all() and dist(self.pos, HOME) < 1e-6:
            self.done = True
        if self.record:
            self._frame(
                self.elapsed, self.pos, self.z, self.energy, self.trace[-1]["phase"], self.trace[-1]["path"]
            )
        terms = self.weights.terms(outcome, self.elapsed - t, self.energy - e)
        # A tangle or completed drop is settled even if the next operation times out.
        terms["tangle"] = -self.weights.tangle * (self.tangles - w)
        terms["delivery"] = self.weights.delivery * (self.delivered - d)
        terms["stranded"] = -self.weights.blocked * int(
            self.done
            and (dist(self.pos, HOME) > 1e-6 or self.carrying >= 0)
            and self.event in ("battery empty", "timeout")
        )
        info = self._info()
        info.update(
            outcome=outcome,
            reward_terms=terms,
            action_type=kind,
            target=int(self.target),
            side=int(self.side),
        )
        return self._observe(), float(sum(terms.values())), bool(self.done), False, info
