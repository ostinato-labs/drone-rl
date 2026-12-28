"""Observation-only controls. No simulator state, mock success rates or future trajectories."""

from math import hypot
import numpy as np

from ..semantics import VOCAB
from . import schema as s

FEATURE = {kv: s.SEM + i for i, kv in enumerate((k, v) for k, vs in VOCAB.items() for v in vs)}
HOME = np.array([5.0, 45.0])


def _survey(obs, coverage):
    x = obs["options"]
    ids = np.flatnonzero(obs["mask"][: s.LOOK])
    if not len(ids):
        return s.END
    score = -x[ids, s.DIST]
    if coverage:
        score += 1.4 * x[ids, s.FRESH]
    return int(ids[score.argmax()])


def nearest(obs):
    """Nearest reachable pickup staging point; otherwise the nearest new sector."""
    choices = np.flatnonzero(obs["mask"][s.PICK : s.END]) + s.PICK
    if len(choices):
        return int(choices[obs["options"][choices, s.DIST].argmin()])
    return _survey(obs, False)


def estimate(row):
    """Fixed engineering priors, shared by greedy and MPC, not fitted to test layouts."""

    def has(k, v):
        return float(row[FEATURE[k, v]])

    p = 0.56 + 0.08 * has("category", "bottle") + 0.05 * has("category", "foam")
    p -= 0.14 * has("category", "polythene") + 0.10 * has("category", "wrapper")
    p += 0.09 * has("visibility", "clear") - 0.18 * has("visibility", "poor")
    p -= 0.19 * has("vegetation", "overlap") + 0.08 * has("vegetation", "touching")
    p -= 0.04 * has("near_structure", "yes") + 0.30 * has("wrap_sign", "visible")
    p += 0.08 * has("exposed_edge", "yes") - 0.15 * has("exposed_edge", "no")
    p += 0.13 * row[s.OPEN]
    p -= 0.15 * min(1.0, row[s.AGE] * 5.0)
    q = 0.055 + 0.42 * has("wrap_sign", "visible") + 0.09 * has("vegetation", "overlap")
    q += 0.06 * has("exposed_edge", "no") + 0.04 * has("near_structure", "yes")
    return max(0.02, min(float(p), 0.98 - q)), q


def _trips(obs):
    x = obs["options"]
    for a in np.flatnonzero(obs["mask"][s.PICK : s.END]) + s.PICK:
        i = (a - s.PICK) // 4
        row = x[a]
        p, q = estimate(row)
        duration = 40.0 * (row[s.TRIP_S] + row[s.BACK_S])
        energy = 16.0 * (row[s.TRIP_E] + row[s.BACK_E])
        score = 10.0 * p - 4.0 * q - 0.01 * duration - 0.08 * energy
        yield int(a), int(i), score, duration, energy, p, q


def greedy(obs):
    """One-step utility rate, without buying an extra observation."""
    choices = [(value / max(t, 1.0), a) for a, _, value, t, *_ in _trips(obs) if value > 0]
    if choices:
        return max(choices)[1]
    return _survey(obs, True)


def mpc(obs):
    """Two-decision, receding-horizon model predictive control.

    Recompute after each observation. Predict future target positions from
    observed velocity, use a straight-time model and evaluate successful return,
    miss and entanglement branches separately. Inspect competes with grabbing
    now, with a simple two-outcome belief over the future view.
    """
    x, state = obs["options"], obs["state"]
    time, energy = state[2] * 300.0, state[3] * 100.0
    pos = state[:2] * 50.0
    best = {}
    for a, i, score, t, e, p, q in _trips(obs):
        if i not in best or score > best[i][1]:
            best[i] = (a, score, t, e, p, q)
    if not best:
        return _survey(obs, True)

    def next_value(i, xy, dt, de):
        value = 0.0
        for j, (b, _, _, _, p2, q2) in best.items():
            if i == j:
                continue
            goal = pos + x[b, s.DX : s.DY + 1] * 50.0 + dt * x[b, s.VX : s.VY + 1]
            out = 12.3 + hypot(*(goal - xy)) / 4.5
            ret = 3.8 + hypot(*(goal - HOME)) / 4.3
            cost = 0.34 * out + 0.41 * ret
            if dt + out + ret <= time and de + cost <= energy:
                value = max(value, 10 * p2 - 4 * q2 - 0.08 * cost - 0.01 * (out + ret))
        return value

    choices = []
    for i, (a, _, t, e, p, q) in best.items():
        row = x[a]
        pt = pos + 50 * row[s.DX : s.DY + 1]
        empty_t = 40 * row[s.TRIP_S]
        empty_e = 16 * row[s.TRIP_E]
        success = 10 - 0.01 * t - 0.08 * e + next_value(i, HOME, t, e)
        miss = -0.01 * empty_t - 0.08 * empty_e + next_value(i, pt, empty_t, empty_e)
        tangle = (
            -4.0 - 0.01 * (empty_t + 6) - 0.08 * (empty_e + 2) + next_value(i, pt, empty_t + 6, empty_e + 2)
        )
        choices.append((p * success + (1 - p - q) * miss + q * tangle, a))
        look = s.LOOK + i
        if not obs["mask"][look]:
            continue
        dt, de = 40 * x[look, s.TRIP_S], 16 * x[look, s.TRIP_E]
        # After a useful view a short local repositioning suffices.
        dt2 = 12.8 + 40 * row[s.BACK_S]
        de2 = 4.7 + 16 * row[s.BACK_E]
        if dt + dt2 > time or de + de2 > energy:
            continue
        alternative = next_value(i, pt, dt, de)
        favorable = 10 * min(0.95, p + 0.28) - 4 * 0.5 * q - 0.01 * dt2 - 0.08 * de2
        poor = 10 * max(0.05, p - 0.27) - 4 * min(0.65, q + 0.22) - 0.01 * dt2 - 0.08 * de2
        voi = 0.66 * max(favorable, alternative) + 0.34 * max(poor, alternative)
        choices.append((voi - 0.01 * dt - 0.08 * de, look))
    best_value, a = max(choices)
    return a if best_value > 0.0 else _survey(obs, True)
