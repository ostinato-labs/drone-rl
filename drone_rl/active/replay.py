"""Native X2 playback of a recorded active cleanup mission, including finite perception."""

import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from ..mj_caption import NAMES, font
from ..mj_flight import Controller, FALL_TIME, LEAD_IN, SLING, reference
from ..mj_routes import FLOWN, PLANNED, WHITE, _dot, _line
from ..mj_scene import build
from ..mujoco_demo import camera, video_encoder
from ..navigation import grid
from ..objectives import Budget, PRIMARY, metrics
from .env import ActiveEnv, DETAIL, FOV, HIGH, HOME

WIDTH, HEIGHT = 1920, 1080
PHASES = {
    "start": "初始观测",
    "scout": "巡查河道",
    "inspect": "飞往复核点",
    "approach": "选择接近航线",
    "intercept": "拦截漂移目标",
    "descend": "下降",
    "grab": "抓取",
    "disentangle": "解除缠绕",
    "ascend": "爬升",
    "return": "返航",
    "drop": "回收点投放",
    "scan": "区域扫描",
}
CIRCLE = np.column_stack((np.cos(np.linspace(0, 2 * np.pi, 33)), np.sin(np.linspace(0, 2 * np.pi, 33))))


def indicators(row):
    return metrics(*(row[k] for k in ("delivered", "energy", "tangles", "attempts", "arrivals", "legs")))


def remaining(path, xy):
    """Clip the displayed plan where the current position projects on the nearest segment."""
    if len(path) < 2:
        return np.empty((0, 2))
    points = np.asarray(path)
    vec = np.diff(points, axis=0)
    proj = ((xy - points[:-1]) * vec).sum(1) / np.maximum(1e-12, (vec * vec).sum(1))
    closest = points[:-1] + vec * proj.clip(0, 1)[:, None]
    idx = np.linalg.norm(xy - closest, axis=1).argmin()
    return np.vstack([xy, points[idx + 1 :]])


class Replay:
    """Keep the task clock intact. Motor tracking and contacts are independent diagnostics."""

    def __init__(self, env):
        if not env.trace:
            raise ValueError("Use ActiveEnv(record=True) and reset before playback")
        self.trace = env.trace
        self.budget = env.budget
        self.profiles = env.profiles
        self.semantics = env.semantics
        self.sides = env.open_sides.copy()
        self.times = np.array([row["t"] for row in self.trace])
        self.duration = float(self.times[-1])
        self.points = np.stack([row["points"] for row in self.trace])
        self.picked, self.dropped = {}, {}
        self.starts = []
        start = 0.0
        for i, row in enumerate(self.trace):
            if row["carrying"] >= 0:
                self.picked.setdefault(row["carrying"], row["t"])
            if i and row["delivered"] > self.trace[i - 1]["delivered"]:
                self.dropped[self.trace[i - 1]["carrying"]] = row["t"]
            if (
                row["path"] is not None
                and len(row["path"])
                and (not i or self.trace[i - 1]["legs"] != row["legs"])
            ):
                start = row["t"]
            self.starts.append(start)
        scene = SimpleNamespace(z=HIGH, profiles=env.profiles, points=[grid(p) for p in env.initial_points])
        self.model = build(scene, "urban")
        self._simulate(np.array([row["xyz"] for row in self.trace]))

    def _simulate(self, xyz):
        model = self.model
        self.dt = model.opt.timestep
        position, velocity, acceleration, yaw = reference(self.times, xyz, self.dt)
        data = mj.MjData(model)
        data.qpos[3:] = [np.cos(yaw[0] / 2), 0.0, 0.0, np.sin(yaw[0] / 2)]
        controller = Controller(model)
        skip = round(LEAD_IN / self.dt)
        self.states = np.empty((len(position) - skip, model.nq + model.nv + model.nu))
        self.contacts = 0
        for i in range(len(position)):
            mj.mj_step1(model, data)
            controller.update(data, position[i], velocity[i], acceleration[i], yaw[i])
            if i >= skip:
                self.states[i - skip] = np.concatenate([data.qpos, data.qvel, data.ctrl])
                self.contacts += int(data.ncon > 0)
            mj.mj_step2(model, data)
        errors = np.linalg.norm(self.states[:, :3] - position[skip:], axis=1)
        self.rmse = float(np.sqrt(np.mean(errors**2)))
        self.peak = float(errors.max())

    def sample(self, t):
        """Interpolate continuous quantities. Never reveal a discrete event ahead of time."""
        t = min(max(0.0, t), self.duration)
        j = int(self.times.searchsorted(t, side="right"))
        row = self.trace[j - 1].copy()
        if j < len(self.trace):
            future = self.trace[j]
            u = (t - row["t"]) / (future["t"] - row["t"])
            for key in ("energy", "points"):
                row[key] = row[key] + u * (future[key] - row[key])
        row.update(t=t, start=self.starts[j - 1])
        return row

    def seek(self, data, t):
        row = self.sample(t)
        t = row["t"]
        k = min(len(self.states) - 1, round(t / self.dt))
        data.time = k * self.dt
        data.qpos[:], data.qvel[:], data.ctrl[:] = np.split(
            self.states[k], [self.model.nq, self.model.nq + self.model.nv]
        )
        # The X2 is simulated. Drifting debris, sling and drop are noncolliding
        # mocap markers. Unseen objects remain below the water until detection.
        data.mocap_pos[:] = (0.0, 0.0, -3.0)
        data.mocap_pos[:-1, :2] = row["points"]
        data.mocap_pos[:-1, 2] = np.where(row["seen"], 0.033, -3.0)
        for n, (idx, start) in enumerate(self.picked.items()):
            if t < start:
                continue
            end = self.dropped.get(idx)
            mount = data.qpos[:3] - [0.0, 0.0, SLING]
            if end is None or t < end - FALL_TIME:
                data.mocap_pos[-1] = data.qpos[:3]
                data.mocap_pos[idx] = mount
            else:
                # End the fall exactly at the event time in the mission log.
                u = np.clip((t - end + FALL_TIME) / FALL_TIME, 0, 1)
                landing = HOME + np.array([0.50 * (n % 3 - 1), 0.40 * (n // 3 - 1)])
                data.mocap_pos[idx, :2] = (1 - u) * mount[:2] + u * landing
                data.mocap_pos[idx, 2] = 0.70 + (HIGH - SLING - 0.70) * (1 - u * u)
        mj.mj_forward(self.model, data)
        return row

    def layers(self, scene, row, data):
        """All markings are native, depth-tested scene geoms. All coordinates are metres."""
        xy = data.qpos[:2]
        t = row["t"]
        first = round(row["start"] / self.dt)
        last = min(len(self.states) - 1, round(t / self.dt))
        ids = np.append(np.arange(first, last, max(1, round(0.12 / self.dt))), last).astype(int)
        actual = self.states[ids, :2]
        _line(scene, actual, HIGH - 0.16, 0.12, FLOWN)
        future = remaining(row["path"], xy)
        if len(future) > 1:
            _line(scene, future, HIGH - 0.25, 0.115, PLANNED, (0.82, 0.54))
            _dot(scene, future[-1], HIGH - 0.10, 0.24, PLANNED)
        # Drift trails start at the first detection. Only recently detected
        # targets show a live trail. Stale positions use an unfilled white ring.
        i = self.times.searchsorted(t - 7.0)
        j = self.times.searchsorted(t, side="right")
        for idx in np.flatnonzero(row["seen"] & ~row["removed"]):
            fresh = t - row["last_t"][idx] <= 1.0
            color = PLANNED if fresh else WHITE
            center = row["points"][idx] if fresh else row["last_xy"][idx]
            if fresh:
                trail = [self.points[k, idx] for k in range(i, j, 2) if self.trace[k]["seen"][idx]]
                _line(scene, np.array(trail + [center]), 0.06, 0.065, color)
            radius = 0.88 if idx == row["target"] else 0.58
            _line(scene, center + CIRCLE[::2] * radius, 0.05, 0.055, color)
            if row["inspected"][idx]:
                _dot(scene, center, 0.08, 0.18, FLOWN)
        if row["phase"] == "scan":
            radius = DETAIL if row["target"] >= 0 else FOV
            _line(scene, xy + CIRCLE * radius, 0.10, 0.08, PLANNED, (0.73, 0.45))


FIELD_NAMES = ("类别", "可见度", "植被", "缠绕迹象", "外露边缘", "邻近结构")
TEXT = {
    **NAMES,
    "clear": "清晰",
    "partial": "部分遮挡",
    "poor": "低",
    "separate": "分离",
    "touching": "接触",
    "overlap": "重叠",
    "visible": "可见",
    "not_seen": "未见",
    "yes": "有",
    "no": "无",
    "unknown": "未知",
}


def observations(flight, row):
    """Translate only information revealed by this time, including the four views if inspected."""
    i = row["target"]
    if i < 0 or not row["seen"][i] or not flight.semantics:
        return None
    fields = flight.profiles[i].fields
    category = TEXT[fields["category"]]
    if not (row["near"][i] or row["inspected"][i]):
        return [category] + ["—"] * 5
    edge = TEXT[fields["exposed_edge"]]
    if row["inspected"][i] and fields["exposed_edge"] == "yes":
        edge = "东北西南"[flight.sides[i]] + "侧"
    return [
        category,
        TEXT[fields["visibility"]],
        TEXT[fields["vegetation"]],
        TEXT[fields["wrap_sign"]],
        edge,
        TEXT[fields["near_structure"]],
    ]


def caption(rgb, flight, row, speed, close):
    from PIL import Image, ImageDraw

    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    ink, cyan, grey = "#072837", "#74f5da", "#bdd5df"
    t = row["t"]

    def label(x, y, value, size, color="white", anchor="lm"):
        draw.text((x, y), value, font=font(size), fill=color, anchor=anchor)

    draw.rectangle((0, 0, WIDTH, 84), fill=ink)
    phase = PHASES[row["phase"]]
    target = row["target"]
    details = observations(flight, row)
    if row["phase"] == "scan" and target >= 0:
        phase = "多视角复核"
    if row["phase"] == "ascend" and row["carrying"] >= 0:
        phase = "带载爬升"
    if target >= 0 and row["seen"][target] and row["phase"] not in ("return", "drop"):
        phase += f"  /  目标 {target + 1:02d}"
        if row["side"] >= 0 and row["phase"] in ("approach", "intercept", "descend", "grab"):
            phase += "  /  " + "东北西南"[row["side"]] + "侧"
    if t >= flight.duration:
        phase = "本局结束"
    label(42, 42, phase, 36, cyan)
    label(690, 42, f"发现  {int(row['seen'].sum())}  ·  复核  {int(row['inspected'].sum())}", 29)
    label(1360, 42, f"用时  {t:.1f} / {flight.budget.seconds:g} 秒", 30, anchor="rm")
    left = max(0.0, flight.budget.energy - row["energy"])
    label(1876, 42, f"剩余电量  {left:.1f} / {flight.budget.energy:g}", 30, anchor="rm")
    draw.rectangle((0, 907, WIDTH, HEIGHT), fill=ink)
    if details is not None and row["phase"] not in ("return", "drop") and t < flight.duration:
        for j, (name, value) in enumerate(zip(FIELD_NAMES, details)):
            x = 42 + 315 * j
            label(x, 937, name, 26, grey)
            label(x + 125, 937, value, 29, cyan if j == 4 and row["inspected"][target] else "white")
    elif close:
        label(1876, 937, "近距视角     ·     抓取与挂载为事件模拟", 25, grey, "rm")
    else:
        label(42, 937, f"MuJoCo    /    动态河道    /    {speed:g}×", 25, grey)
        draw.line((702, 937, 776, 937), fill=FLOWN, width=6)
        label(794, 937, "实际航迹", 25)
        for x in range(951, 1022, 27):
            draw.line((x, 937, x + 17, 937), fill=PLANNED, width=6)
        label(1040, 937, "规划航线", 25)
        for x, color, desc in [(1208, PLANNED, "近期发现"), (1416, WHITE, "上次位置")]:
            draw.ellipse((x - 10, 927, x + 10, 947), outline=color, width=4)
            label(x + 24, 937, desc, 25)
        draw.ellipse((1634, 928, 1652, 946), fill=FLOWN)
        label(1675, 937, "已复核", 25)
    draw.line((40, 965, 1880, 965), fill="#235062", width=2)
    results = indicators(row)
    for k, (metric, name, suffix, detail) in enumerate(
        (
            ("per_100", "单位能耗回收量", "", "件 / 100 电量"),
            ("delivered_per_mission", "限时回收量", "", "件已投放"),
            ("tangle_pct", "抓取缠绕率", "%", f"{row['tangles']} / {row['attempts']} 次"),
            ("arrival_pct", "路径到达率", "%", f"{row['arrivals']} / {row['legs']} 段"),
        )
    ):
        x = 42 + 478 * k
        score = results[metric]
        number = "—" if score is None else f"{score:.2f}{suffix}"
        label(x, 994, name, 27, grey)
        label(x, 1041, str(row["delivered"]) if k == 1 else number, 43, cyan)
        label(x + 212, 1044, detail, 25)
    return np.asarray(image)


def export(flight, args):
    model = flight.model
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    data = mj.MjData(model)
    cam, opt = mj.MjvCamera(), mj.MjvOption()
    mj.mjv_defaultCamera(cam)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=model.ngeom + 3000) as renderer:

        def frame(t):
            row = flight.seek(data, t)
            close = args.camera == "tour" and data.qpos[2] < 3.0
            camera(cam, "follow" if close else "route", model, None, "urban", opt)
            if close:
                cam.lookat[:] = data.qpos[:3]
                cam.lookat[2] *= 0.57
                cam.azimuth, cam.elevation, cam.distance = -12, -43, 3.5 + 1.35 * data.qpos[2]
            else:
                cam.lookat[:] = (16.0, 25.0, 5.8)
                cam.azimuth, cam.elevation, cam.distance = -7.0, -55.0, 61.0
            renderer.update_scene(data, camera=cam, scene_option=opt)
            if not close:
                flight.layers(renderer.scene, row, data)
            return caption(renderer.render(), flight, row, args.speed, close)

        if args.snapshot:
            from PIL import Image

            Image.fromarray(frame(args.at)).save(args.snapshot)
            return
        fps = 24
        with video_encoder(args.video, WIDTH, HEIGHT, fps) as encoder:
            for t in np.arange(args.at, flight.duration, args.speed / fps):
                encoder.stdin.write(frame(t).tobytes())
            final = frame(flight.duration).tobytes()
            for _ in range(2 * fps):
                encoder.stdin.write(final)
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg failed with exit code {encoder.returncode}")


def main():
    from .policy import act, load, VARIANTS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/active/active/best.pt"))
    p.add_argument("--seed", type=int, default=40000)
    p.add_argument("--time-limit", type=float, default=PRIMARY.seconds)
    p.add_argument("--energy-limit", type=float, default=PRIMARY.energy)
    p.add_argument("--camera", choices=("map", "tour"), default="tour")
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--at", type=float)
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--video", type=Path)
    dest.add_argument("--snapshot", type=Path)
    dest.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.speed <= 0 or not np.isfinite(args.speed):
        p.error("Choose a positive playback speed")
    if args.video and not shutil.which("ffmpeg"):
        p.error("Video export requires ffmpeg")
    torch.set_num_threads(1)
    actor = load(args.checkpoint)
    semantics, active = VARIANTS[actor.variant]
    env = ActiveEnv(
        record=True, semantics=semantics, active=active, budget=Budget(args.time_limit, args.energy_limit)
    )
    obs, info = env.reset(seed=args.seed)
    while not env.done:
        obs, _, _, _, info = env.step(act(actor, obs))
    flight = Replay(env)
    info.pop("reward_terms", None)  # reward components refer only to the last action
    print(
        json.dumps(
            dict(
                seed=args.seed,
                variant=actor.variant,
                **info,
                **indicators(flight.trace[-1]),
                contact_steps=flight.contacts,
                tracking_rmse_m=flight.rmse,
                peak_error_m=flight.peak,
            ),
            default=float,
        ),
        flush=True,
    )
    path = args.video or args.snapshot
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.at is None:
            args.at = (
                next((r["t"] for r in flight.trace if r["phase"] == "scan"), flight.duration * 0.4)
                if args.snapshot
                else 0.0
            )
        if not 0 <= args.at <= flight.duration:
            p.error(f"Select time between 0 and {flight.duration:g} seconds")
        export(flight, args)


if __name__ == "__main__":
    main()
