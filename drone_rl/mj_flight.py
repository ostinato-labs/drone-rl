"""Convert mission decisions to setpoints, then fly the X2 with four thrust commands."""

from dataclasses import dataclass
from math import atan2

import mujoco as mj
import numpy as np

from .env import CRUISE, N, RETURN
from .evaluate import act
from .mj_scene import build
from .navigation import DT, metres
from .mj_routes import Leg
from .planning import HOME
from .objectives import metrics

LEAD_IN = 1.25
SLING = 0.36
FALL_TIME = 1.2


@dataclass
class Pickup:
    index: int
    start: float
    drop: float | None = None


def plan(env, obs, actor, target=None, history=None):
    """Keep the existing policy clock, including the hover time of each task action."""
    xyz = [(*metres(env.pos), env.z)]
    times, pickups, legs = [0.0], [], []
    while not env.done:
        action = act(actor, obs) if target is None else target
        start, selected = env.elapsed, env.selected
        obs, _, _, _, info = env.step(action)
        if history is not None:
            history.append(info)
        if len(env.path) > 1 and (action < N or action == RETURN):
            legs.append(Leg.record(env, action, start))
        if info["outcome"] == "picked up":
            pickups.append(Pickup(selected, env.elapsed))
        elif info["outcome"] == "drop":
            pickups[-1].drop = env.elapsed
        for point in env.path[1:]:
            times.append(times[-1] + DT)
            xyz.append((*metres(point), env.z))
        if env.elapsed > times[-1]:
            times.append(env.elapsed)
            xyz.append((*metres(env.pos), env.z))
        if target is not None:
            break
    return times, np.asarray(xyz), pickups, legs, info["event"]


def reference(times, xyz, dt):
    # Round the planner's abrupt turns/stops before taking velocity and acceleration.
    # A short stationary lead-in lets the vehicle accelerate from rest.
    t = np.arange(-LEAD_IN, times[-1] + dt * 0.5, dt)
    width = round(LEAD_IN / dt)
    w = np.exp(-0.5 * (np.arange(-width, width + 1) * dt / 0.36) ** 2)

    def smooth(x):
        return np.convolve(np.pad(x, width, mode="edge"), w / w.sum(), mode="valid")

    position = np.column_stack([smooth(np.interp(t, times, axis)) for axis in xyz.T])
    velocity = np.gradient(position, dt, axis=0)
    accel = np.gradient(velocity, dt, axis=0)
    # Keep heading during a hover, then turn at a bounded rate.
    yaw = np.empty(len(t))
    moving = np.argmax(np.linalg.norm(velocity[:, :2], axis=1) > 0.1)
    yaw[0] = atan2(velocity[moving, 1], velocity[moving, 0])
    for k, (vx, vy, _) in enumerate(velocity[1:], 1):
        yaw[k] = yaw[k - 1]
        if vx * vx + vy * vy > 0.01:
            delta = (atan2(vy, vx) - yaw[k] + np.pi) % (2 * np.pi) - np.pi
            yaw[k] += max(-3 * dt, min(3 * dt, delta))
    return position, velocity, accel, smooth(yaw)


class Controller:
    """Position PD and body-rate feedback with X2 actuator allocation."""

    def __init__(self, model):
        self.id = model.body("x2").id
        self.mass = model.body_mass[self.id]
        # Wrench from the X2's local thrust positions and rotor yaw gear ratios.
        arms = model.site_pos[model.actuator_trnid[:, 0]] - model.body_ipos[self.id]
        self.mix = np.linalg.inv(np.vstack((np.ones(4), arms[:, 1], -arms[:, 0], model.actuator_gear[:, 5])))
        basis = np.empty(9)
        mj.mju_quat2Mat(basis, model.body_iquat[self.id])
        basis = basis.reshape(3, 3)
        self.inertia = (basis * model.body_inertia[self.id]) @ basis.T
        self.limits = model.actuator_ctrlrange.T

    def update(self, data, position, velocity, accel, yaw):
        force = accel + 25 * (position - data.qpos[:3]) + 9 * (velocity - data.qvel[:3])
        force[2] = max(4.0, force[2] + 9.81)
        rot = data.xmat[self.id].reshape(3, 3)
        body_z = rot.T @ (force / np.linalg.norm(force))
        heading = atan2(rot[1, 0], rot[0, 0])
        yaw_err = (yaw - heading + np.pi) % (2 * np.pi) - np.pi
        alpha = np.array([-460 * body_z[1], 460 * body_z[0], 65 * yaw_err])
        alpha -= [37.0, 37.0, 14.0] * data.qvel[3:6]
        thrust = self.mass * force @ rot[:, 2]
        torque = self.inertia @ alpha
        ctrl = self.mix @ (thrust, *torque)
        low, high = self.limits
        if np.any(ctrl < low) or np.any(ctrl > high):
            # Sharp grid turns can saturate yaw. Preserve lift and roll/pitch authority
            # by reducing yaw in the mixer rather than clipping individual rotors.
            no_yaw = self.mix @ (thrust, torque[0], torque[1], 0.0)
            yaw_mix = self.mix[:, 3]
            bounds = np.stack(((low - no_yaw) / yaw_mix, (high - no_yaw) / yaw_mix))
            lower, upper = bounds.min(axis=0).max(), bounds.max(axis=0).min()
            if lower <= upper:
                ctrl = no_yaw + yaw_mix * np.clip(torque[2], lower, upper)
        data.ctrl[:] = np.clip(ctrl, low, high)


class Flight:
    """Replay recorded physics states at any speed without changing the integrator."""

    def __init__(self, env, actor, seed, scene="lab", *, target=None):
        env.urban = scene == "urban"
        obs, initial_info = env.reset(seed=seed)
        self.history = [initial_info]
        self.budget = env.budget
        self.scene = scene
        self.planner = env.planner
        self.profiles = env.profiles
        model = self.model = build(env, scene)
        times, xyz, self.pickups, self.legs, self.event = plan(env, obs, actor, target, self.history)
        self.duration = times[-1]
        self.dt = model.opt.timestep
        pos, vel, acc, yaw = reference(times, xyz, self.dt)
        data = mj.MjData(model)
        data.qpos[3:] = (np.cos(yaw[0] / 2), 0, 0, np.sin(yaw[0] / 2))
        controller = Controller(model)
        self.states = np.empty((len(pos), model.nq + model.nv + model.nu))
        self.contacts = 0
        skip = round(LEAD_IN / self.dt)
        for i in range(len(pos)):
            # Compute current pose, orientation and contacts before feeding back controls.
            mj.mj_step1(model, data)
            controller.update(data, pos[i], vel[i], acc[i], yaw[i])
            self.states[i] = np.concatenate([data.qpos, data.qvel, data.ctrl])
            if i >= skip and data.ncon:
                self.contacts += 1
            mj.mj_step2(model, data)
        self.states = self.states[skip:]
        errors = np.linalg.norm(self.states[:, :3] - pos[skip:], axis=1)
        self.peak = float(errors.max())
        self.rmse = float(np.sqrt(np.mean(errors**2)))
        self.delivered = env.delivered
        self.initial = mj.MjData(model).mocap_pos.copy()

    def progress(self, t):
        """Only settled flight and pickup events count. Power is constant per action."""
        i = next((i for i, row in enumerate(self.history) if row["seconds"] > t), len(self.history))
        row = self.history[max(0, i - 1)].copy()
        if 0 < i < len(self.history):
            nxt = self.history[i]
            fraction = (t - row["seconds"]) / (nxt["seconds"] - row["seconds"])
            row["energy"] += fraction * (nxt["energy"] - row["energy"])
        scores = metrics(
            row["delivered"], row["energy"], row["tangles"], row["attempts"], row["arrivals"], row["legs"]
        )
        return row, scores

    def leg_at(self, t):
        # Keep the last approach visible through the hover, pickup or drop.
        return next((leg for leg in reversed(self.legs) if leg.start <= t), None)

    def seek(self, data, t):
        k = min(len(self.states) - 1, max(0, round(t / self.dt)))
        data.time = k * self.dt
        data.qpos[:], data.qvel[:], data.ctrl[:] = np.split(
            self.states[k], [self.model.nq, self.model.nq + self.model.nv]
        )
        data.mocap_pos[:] = self.initial
        # The mock pickup is visual only. No gripper, fluid force or additional payload mass.
        for n, item in enumerate(self.pickups):
            if t < item.start - 0.6:
                continue
            if item.drop is None or t < item.drop - FALL_TIME:
                data.mocap_pos[-1] = data.qpos[:3]
                mount = data.qpos[:3] - [0, 0, SLING]
                u = min(1.0, (t - item.start + 0.6) / 0.6)
                data.mocap_pos[item.index] += u * (mount - self.initial[item.index])
            else:
                home = metres(HOME)
                fall = max(0.0, t - (item.drop - FALL_TIME))
                # Spread the mock deliveries over the pad instead of stacking them in midair.
                u = min(1.0, fall / FALL_TIME)
                offset = (0.48 * (n % 3 - 1), 0.35 * (n // 3 - 1))
                landing = np.asarray(home) + u * np.asarray(offset)
                data.mocap_pos[item.index] = (*landing, max(0.70, CRUISE - SLING - 4.905 * fall**2))
        mj.mj_forward(self.model, data)
