"""Synchronized four-camera replay from actual X2 states. No time alignment by event."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from ..mj_scene import build
from ..mj_caption import font as zh_font
from ..mujoco_demo import video_encoder
from ..navigation import grid
from ..urban import BRIDGE
from .env import HIGH
from .field_trial import ORDER, OUTPUT, Corridor, controller, mission
from .replay import Replay, PHASES


def trial(seed, run, urban):
    torch.set_num_threads(1)
    corridor = Corridor()
    flights = []
    info = {}
    for key in ORDER:
        env, policy = controller(key, run, corridor, record=True)
        with env:
            r = mission(env, policy, seed)
            if not flights:
                layout = (
                    env.initial_points.copy(),
                    env.profiles,
                    env.draws.copy(),
                    env.open_sides.copy(),
                    env.tracks.copy(),
                )
                if not urban:
                    lab = SimpleNamespace(
                        z=HIGH,
                        profiles=env.profiles,
                        points=[grid(p) for p in env.initial_points],
                        nav=SimpleNamespace(discs=BRIDGE[1:3]),
                    )
                    model = build(lab, "lab")
            elif not all(
                np.array_equal(a, b)
                for a, b in zip(
                    layout, (env.initial_points, env.profiles, env.draws, env.open_sides, env.tracks)
                )
            ):
                raise RuntimeError("Mismatched mission layouts")
            f = Replay(env)
            if urban and not flights:
                model = f.model
            f.model = model
            legs = {}
            for row in env.trace:
                if row["path"]:
                    legs.setdefault(row["legs"], dict(start=row["t"], phase=row["phase"], xy=row["path"]))
            r["actions"] = json.loads(r["actions"])
            info[key] = dict(**r, contacts=f.contacts, rmse_m=f.rmse, waypoints=list(legs.values()))
            print(key, r["delivered"], round(f.duration, 2), f.contacts, round(f.rmse, 3), flush=True)
            if f.contacts:
                raise RuntimeError("X2 contacts during replay")
            flights.append(f)
    return flights, info


def prepare(model, center, w, h, scale, urban):
    # The wide shot uses a larger visual mesh only. The X2 has already flown at 1:1.
    marker = model.geom("x2_marker")
    mesh = model.mesh(model.geom_dataid[marker.id])
    start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
    ratio = scale / (4.2 if urban else 7.5)
    model.mesh_vert[start : start + count] *= ratio
    model.geom_pos[marker.id] *= ratio
    for target in range(model.nmocap - 1):
        obj = model.body(f"object_{target}").id
        item = model.geom_bodyid == obj
        model.geom_size[item] *= 3.6
        model.geom_pos[item] *= 3.6
    hook = model.geom_bodyid == model.body("attachment").id
    model.geom_size[hook, 0] *= 2.25
    model.geom_rgba[hook, :3] = [0.73, 0.76, 0.78]
    model.stat.center[:] = center
    model.vis.map.shadowclip = 1.35
    model.vis.quality.shadowsize = 3072
    for idx in range(model.nmat):
        if model.mat(idx).name == "floor":
            model.mat_reflectance[idx] = 0.062
    model.light_pos[0] = [center[0] - 7, center[1] - 13, 37.0]
    model.light_dir[0] = np.array([0.2, 0.35, -1.0]) / np.linalg.norm([0.2, 0.35, -1.0])
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    model.vis.global_.fovy = 32.0


def trace(scene, f, t):
    end = min(len(f.states) - 1, round(t / f.dt))
    ids = np.r_[np.arange(0, end, max(1, round(0.16 / f.dt)), dtype=int), end]
    pts = f.states[ids, :3]
    recent = max((d for d in f.dropped.values() if d < t - 1 and d < f.duration - 1), default=0.0)
    diffs = np.diff(pts, axis=0)
    for i in np.flatnonzero((diffs * diffs).sum(axis=1) > 1e-5):
        old = ids[i] * f.dt < recent
        color = [0.5, 0.69, 0.82, 0.62] if old else [1.0, 0.65, 0.09, 1.0]
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array(color, np.float32),
        )
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.049 if old else 0.078, pts[i], pts[i + 1])
        g.category = mj.mjtCatBit.mjCAT_DECOR
        g.specular = 0.03
        g.emission = 0.08 if old else 0.24
        scene.ngeom += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=40016)
    p.add_argument("--run", type=int, default=42)
    p.add_argument("--urban", action="store_true")
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--scale", type=float, default=3.8)
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--view", type=float, nargs=6, default=[36, -62, 52, 15.8, 30.6, 4.4])
    p.add_argument("--times", type=float, nargs="+")
    a = p.parse_args()
    a.out = a.out or OUTPUT / ("urban" if a.urban else "lab")
    a.out.mkdir(exist_ok=True, parents=True)
    flights, info = trial(a.seed, a.run, a.urban)
    if a.width < 640 or a.width % 32 or a.speed <= 0:
        p.error("Choose width >=640 divisible by 32 and positive playback speed")
    end = max(f.duration for f in flights)
    w, h = a.width // 2, a.width * 9 // 32
    m = flights[0].model
    prepare(m, a.view[3:], w, h, a.scale, a.urban)
    data = mj.MjData(m)
    cam, opt = mj.MjvCamera(), mj.MjvOption()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    opt.geomgroup[2], opt.geomgroup[4], opt.geomgroup[5] = 0, 1, 0
    cam.azimuth, cam.elevation, cam.distance = a.view[:3]
    cam.lookat[:] = a.view[3:]
    face = next(
        (
            str(path)
            for path in map(
                Path, ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf")
            )
            if path.is_file()
        ),
        "DejaVuSans-Bold.ttf",
    )
    font = ImageFont.truetype(face, round(w * 0.036))
    status_font = zh_font(round(w * 0.029)) if a.urban else None
    fps = 30
    metadata = dict(
        seed=a.seed,
        train_seed=a.run,
        playback_speed=a.speed,
        fps=fps,
        view=a.view,
        display_scale=a.scale,
        urban=a.urban,
        runs=info,
    )
    (a.out / "flight.json").write_text(json.dumps(metadata, indent=2, default=lambda v: v.tolist()))
    with mj.Renderer(m, height=h, width=w, max_geom=4000) as renderer:

        def frame(t):
            sheet = Image.new("RGB", (2 * w, 2 * h))
            draw = ImageDraw.Draw(sheet)
            for i, (name, f) in enumerate(zip(ORDER.values(), flights)):
                now = min(t, f.duration)
                row = f.seek(data, now)
                # Spectators see drifting objects. The policies have finite-range observations.
                data.mocap_pos[:-1, 2][~row["seen"]] = 0.033
                mj.mj_forward(m, data)
                renderer.update_scene(data, camera=cam, scene_option=opt)
                trace(renderer.scene, f, now)
                x, y = (i % 2) * w, (i // 2) * h
                sheet.paste(Image.fromarray(renderer.render()), (x, y))
                draw.text(
                    (x + round(w * 0.031), y + round(h * 0.055)),
                    name,
                    font=font,
                    fill="white",
                    anchor="lt",
                    stroke_width=max(1, round(w / 850)),
                    stroke_fill="#142b41",
                )
                if a.urban:
                    phase = PHASES[row["phase"]]
                    if row["phase"] == "scan" and row["target"] >= 0:
                        phase = "近距复查"
                    if t >= f.duration:
                        phase = "任务结束"
                    draw.text(
                        (x + round(w * 0.969), y + round(h * 0.060)),
                        f"{phase}   /   已回收 {row['delivered']} 件",
                        font=status_font,
                        fill="white",
                        anchor="rt",
                        stroke_width=max(1, round(w / 640)),
                        stroke_fill="#132c3b",
                    )
            thickness = max(1, round(w / 500))
            draw.line((w - 1, 0, w - 1, 2 * h), fill="#0c1b2c", width=thickness)
            draw.line((0, h - 1, 2 * w, h - 1), fill="#0c1b2c", width=thickness)
            return sheet

        if a.times:
            for t in a.times:
                frame(t).save(a.out / f"preview-{t:g}.png")
            return
        with video_encoder(a.out / "four.mp4", w * 2, h * 2, fps) as encoder:
            for i, t in enumerate(np.arange(0, end, a.speed / fps)):
                im = frame(t)
                if i == round(0.64 * end / a.speed * fps):
                    im.save(a.out / "routes.png")
                encoder.stdin.write(im.tobytes())
                if i % 90 == 0:
                    print("frame", i, flush=True)
            last = frame(end)
            last.save(a.out / "end.png")
            still = last.tobytes()
            for _ in range(fps):
                encoder.stdin.write(still)
        if encoder.returncode:
            raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    main()
