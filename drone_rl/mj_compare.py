"""Synchronize four single-drone runs on a fixed leg or a budgeted cleanup mission."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
import torch

from .env import DroneCleanupEnv, N
from .evaluate import load_policy
from .mj_caption import PLANNER_LABELS, budget_caption, font
from .objectives import PRIMARY, Budget, RewardWeights
from .mj_flight import Flight
from .mj_routes import DIRECT, FLOWN, INK, PLANNED, WHITE, _dot, _line, decorate, length
from .navigation import metres
from .mujoco_demo import camera, video_encoder
from .planning import HOME, PLANNERS, ROUTE_PLANNERS
from .waypoints import ZONE, WEIGHTS, RoutePolicy, context, exposure

WIDTH, HEIGHT = 960, 540


def flights_for_target(seed, target, route_policy=None, scene="lab"):
    """Bypass selection entirely. Use the same leg, world and motor controller in every panel."""
    keys = ROUTE_PLANNERS if route_policy else PLANNERS
    flights = [
        Flight(
            DroneCleanupEnv(planner=key, route_policy=route_policy), None, seed, scene=scene, target=target
        )
        for key in keys
    ]
    for f in flights:
        if not f.legs or f.legs[0].category == "end":
            raise RuntimeError(f"{f.planner} did not reach the comparison endpoint")
    return flights


def mission_flights(seed, checkpoint, route_policy, budget):
    actor, semantics = load_policy("ppo", checkpoint)
    if not semantics or not route_policy.budgeted or not route_policy.semantics:
        raise ValueError("Use the six-field task and budgeted waypoint checkpoints")
    return [
        Flight(
            DroneCleanupEnv(
                urban=True,
                planner=name,
                route_policy=route_policy if name == "ppo" else None,
                budget=budget,
                reward_weights=RewardWeights(),
            ),
            actor,
            seed,
            scene="urban",
        )
        for name in ROUTE_PLANNERS
    ]


def common_camera(flights):
    cam, opt = mj.MjvCamera(), mj.MjvOption()
    mj.mjv_defaultCamera(cam)
    # Fit once to the union of the routes, so visual lengths remain comparable.
    bounds = replace(flights[0].legs[0], grid=np.vstack([f.legs[0].path for f in flights]))
    camera(cam, "route", flights[0].model, bounds, flights[0].scene, opt)
    if flights[0].scene == "lab":
        cam.elevation = -61.0
        cam.distance *= 0.89
    return cam, opt


def mark_zones(scene, centers, weights):
    """The circles are visualization only. Their intensity tracks the six-field weight."""
    a = np.linspace(0, 2 * np.pi, 49)
    circle = ZONE * np.stack((np.cos(a), np.sin(a)), axis=1)
    for point, weight in zip(centers, weights):
        if weight <= 0:
            continue
        _dot(scene, point, 7.1, ZONE, DIRECT)
        scene.geoms[scene.ngeom - 1].rgba[3] = 0.04 + 0.23 * weight
        first = scene.ngeom
        _line(scene, point + circle, 7.12, 0.075 + 0.035 * weight, DIRECT)
        for geom in scene.geoms[first : scene.ngeom]:
            geom.rgba[3] = 0.12 + 0.84 * weight


def export(flights, directory, video=False, *, mission=False):
    directory.mkdir(parents=True, exist_ok=True)
    data = [mj.MjData(f.model) for f in flights]
    if mission:
        cam, opt = mj.MjvCamera(), mj.MjvOption()
        mj.mjv_defaultCamera(cam)
        camera(cam, "route", flights[0].model, None, "urban", opt)
        cam.azimuth, cam.elevation, cam.distance = -7, -55, 59
        cam.lookat[:] = (16, 25, 6)
    else:
        cam, opt = common_camera(flights)
    end = max(f.duration for f in flights)
    speed = 4 if mission else 1
    semantic_view = not mission and any(f.planner == "ppo" for f in flights)
    if semantic_view:
        first = flights[0]
        start, goal = first.legs[0].path[[0, -1]]
        objects = first.initial[:N, :2]
        centers, fields = context(objects, first.profiles, start, goal)
        weights = fields @ WEIGHTS
        risks = [exposure(f.legs[0].path, objects, first.profiles, start, goal) for f in flights]
    # Only dynamics differ. The four runs share a scene layout and geometry indices.
    with mj.Renderer(
        flights[0].model, height=HEIGHT, width=WIDTH, max_geom=flights[0].model.ngeom + 2400
    ) as renderer:

        def frame(t):
            sheet = Image.new("RGB", (2 * WIDTH, 2 * HEIGHT))
            text = ImageDraw.Draw(sheet)
            style = dict(stroke_width=3, stroke_fill="#0a1e32", fill="white")
            for i, (flight, state) in enumerate(zip(flights, data)):
                x, y = (i % 2) * WIDTH, (i // 2) * HEIGHT
                now = min(flight.duration, t)
                flight.seek(state, now)
                renderer.update_scene(state, camera=cam, scene_option=opt)
                if semantic_view:
                    mark_zones(renderer.scene, centers, weights)
                decorate(renderer.scene, flight, now, perspective=True, direct=False)
                rgb = renderer.render()
                if mission:
                    sheet.paste(Image.fromarray(budget_caption(rgb, flight, now, speed, panel=True)), (x, y))
                    continue
                sheet.paste(Image.fromarray(rgb), (x, y))
                text.text(
                    (x + 32, y + 38), PLANNER_LABELS[flight.planner], font=font(36), anchor="lm", **style
                )
                if semantic_view:
                    text.text(
                        (x + WIDTH / 2, y + HEIGHT - 38),
                        f"加权暴露 {risks[i]:.2f} m",
                        font=font(29),
                        anchor="mm",
                        **style,
                    )
                status = "已到达" if t >= flight.duration else f"{now:.2f} s"
                text.text((x + WIDTH - 32, y + 38), status, font=font(29), anchor="rm", **style)
                text.text(
                    (x + 32, y + HEIGHT - 38),
                    f"航程 {length(flight.legs[0].path):.2f} m",
                    font=font(30),
                    anchor="lm",
                    **style,
                )
                text.text(
                    (x + WIDTH - 32, y + HEIGHT - 38),
                    f"用时 {flight.duration:.2f} s",
                    font=font(30),
                    anchor="rm",
                    **style,
                )
            text.line((WIDTH, 0, WIDTH, 2 * HEIGHT), fill="#091c30", width=5)
            text.line((0, HEIGHT, 2 * WIDTH, HEIGHT), fill="#091c30", width=5)
            return sheet

        if mission:
            frame(end).save(directory / "final.png")
        frame(0.52 * min(f.duration for f in flights)).save(directory / "routes.png")
        if video:
            fps = 24
            with video_encoder(directory / "routes.mp4", 2 * WIDTH, 2 * HEIGHT, fps) as encoder:
                for t in np.arange(0.0, end, speed / fps):
                    encoder.stdin.write(frame(t).tobytes())
                final = frame(end).tobytes()
                for _ in range(fps * 2):
                    encoder.stdin.write(final)
            if encoder.returncode:
                raise RuntimeError(f"ffmpeg exit code {encoder.returncode}")


def overview(flight, env, title):
    """Orthographic projection of all horizontal mission legs, with arrival order."""
    width, height = WIDTH, 2 * HEIGHT
    cam, opt = mj.MjvCamera(), mj.MjvOption()
    mj.mjv_defaultCamera(cam)
    model = flight.model
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    camera(cam, "overview", model, None, flight.scene, opt, width / height)
    model.vis.global_.fovy = 68
    cam.lookat[1] += 1.0
    state = mj.MjData(model)
    flight.seek(state, 0)
    visits = [leg.path[-1] for leg in flight.legs if leg.category not in ("home", "end")]
    home = np.array(metres(HOME))
    with mj.Renderer(model, height=height, width=width, max_geom=model.ngeom + 4200) as renderer:
        renderer.update_scene(state, camera=cam, scene_option=opt)
        scene = renderer.scene
        for leg in flight.legs:
            actual, _ = leg.sections(flight, leg.end)
            if leg.category == "home":
                _line(scene, actual, 10.94, 0.12, PLANNED, (0.84, 0.66))
            else:
                _line(scene, actual, 10.37, 0.20, FLOWN)
        for point in flight.initial[:N, :2]:
            if not any(np.allclose(v, point) for v in visits):
                _dot(scene, point, 11.4, 0.85, WHITE)
                _dot(scene, point, 11.45, 0.66, INK)
        for i, pt in enumerate([home, *visits]):
            _dot(scene, pt, 11.55, 1.66, INK)
            _dot(scene, pt, 11.60, 1.48, WHITE if i == 0 else FLOWN)
        image = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(image)
    scale = height / model.vis.global_.fovy
    for i, pt in enumerate([home, *visits]):
        x, y = (pt - cam.lookat[:2]) * scale
        draw.text(
            (width / 2 + x, height / 2 - y),
            "H" if i == 0 else str(i),
            anchor="mm",
            font=font(28),
            fill=INK,
            stroke_width=1,
            stroke_fill=INK,
        )
    style = dict(stroke_width=3, stroke_fill="#0a1e32")
    draw.text((48, 54), title, anchor="lm", font=font(42), fill="white", **style)
    draw.text(
        (width - 48, 54),
        f"{sum(length(leg.path) for leg in flight.legs):.1f} m    {env.elapsed:.2f} s",
        anchor="rm",
        font=font(34),
        fill="white",
        **style,
    )
    for i, (label, value) in enumerate(
        [("访问", len(visits)), ("尝试抓取", env.attempts), ("回收", env.delivered), ("缠绕", env.tangles)]
    ):
        draw.text(
            ((i + 0.5) * width / 4, 117),
            f"{label}  {value}",
            anchor="mm",
            font=font(31),
            fill="white",
            **style,
        )
    for x, legend, color in [
        (48, "数字为访问顺序", WHITE),
        (288, "空圈未访问", WHITE),
        (494, "实线去程", FLOWN),
        (700, "虚线返航", PLANNED),
    ]:
        draw.text((x, height - 62), legend, anchor="lm", font=font(30), fill=color, **style)
    return image


def export_policies(seed, checkpoint, directory, scene="lab"):
    pair = Image.new("RGB", (2 * WIDTH, 2 * HEIGHT))
    for i, policy in enumerate(("nearest", "ppo")):
        actor, semantics = load_policy(policy, checkpoint)
        env = DroneCleanupEnv(semantics=semantics, planner="shortcut")
        flight = Flight(env, actor, seed, scene=scene)
        title = "最近目标优先" if policy == "nearest" else ("六字段 PPO" if semantics else "无语义 PPO")
        pair.paste(overview(flight, env, title), (i * WIDTH, 0))
    ImageDraw.Draw(pair).line((WIDTH, 0, WIDTH, 2 * HEIGHT), fill="#091c30", width=5)
    pair.save(directory / "policies.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("lab", "urban"), default="lab")
    parser.add_argument(
        "--budgeted", action="store_true", help="Compare four planners over one complete urban mission"
    )
    parser.add_argument("--time-limit", type=float, default=PRIMARY.seconds)
    parser.add_argument("--energy-limit", type=float, default=PRIMARY.energy)
    parser.add_argument("--seed", type=int, default=20002)
    parser.add_argument("--target", type=int, choices=range(N))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--route-checkpoint", type=Path, help="Compare waypoint PPO with A*, Dijkstra and Theta*"
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--policies", action="store_true", help="Also compare nearest and PPO mission paths")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.video and not shutil.which("ffmpeg"):
        parser.error("--video requires ffmpeg")
    if args.budgeted:
        if args.scene != "urban" or args.target is not None or args.policies:
            parser.error("Use --budgeted with --scene urban and no --target or --policies")
        try:
            budget = Budget(args.time_limit, args.energy_limit)
        except ValueError as exc:
            parser.error(str(exc))
        torch.set_num_threads(1)
        root = Path("runs/budget")
        route_policy = RoutePolicy.load(args.route_checkpoint or root / "route-ppo/best.pt")
        flights = mission_flights(
            args.seed, args.checkpoint or root / "semantic/best.pt", route_policy, budget
        )
        out = args.out or root / "route-comparison" / f"replay-{args.seed}"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in flights:
            info, scores = f.progress(f.duration)
            info.pop("reward_terms", None)
            rows.append(
                dict(
                    seed=args.seed,
                    planner=f.planner,
                    contact_steps=f.contacts,
                    time_limit=budget.seconds,
                    energy_limit=budget.energy,
                    **info,
                    **scores,
                )
            )
        result = json.dumps(rows, indent=2)
        print(result, flush=True)
        (out / "flight.json").write_text(result + "\n", encoding="utf-8")
        export(flights, out, args.video, mission=True)
        return
    args.checkpoint = args.checkpoint or Path("runs/crowdnav/best.pt")
    args.target = args.target if args.target is not None else 6
    route_policy = RoutePolicy.load(args.route_checkpoint) if args.route_checkpoint else None
    if args.out is None:
        args.out = Path("runs/route-compare" if route_policy else "runs/compare")
        if args.scene == "urban":
            args.out = Path("runs/urban") / args.out.name
    flights = flights_for_target(args.seed, args.target, route_policy, args.scene)
    for f in flights:
        print(
            f"{f.planner}: {length(f.legs[0].path):.2f} m, {f.duration:.2f} s, {f.contacts} contact steps",
            flush=True,
        )
    export(flights, args.out, args.video)
    if args.policies:
        export_policies(args.seed, args.checkpoint, args.out, args.scene)


if __name__ == "__main__":
    main()
