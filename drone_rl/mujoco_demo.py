"""Fly a single route or a full cleanup mission in MuJoCo. On macOS use mjpython for the native viewer."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

import mujoco as mj
import numpy as np
import torch

from .env import CRUISE, LOW, N, DroneCleanupEnv
from .evaluate import POLICIES, load_policy
from .mj_flight import FALL_TIME, Flight
from .mj_scene import WIDTH, HEIGHT
from .mj_routes import decorate, length, orient
from .planning import ALL_PLANNERS
from .objectives import Budget, RewardWeights, PRIMARY


def camera(cam, view, model, leg, scene, options, aspect=16 / 9):
    city = scene == "urban"
    perspective = (scene == "lab" and view == "route" and leg is not None) or (
        city and view in ("route", "canal")
    )
    # One marker at the measured pose, either the 1:1 mesh or the wide-shot mesh.
    options.geomgroup[2] = not perspective
    options.geomgroup[4] = perspective
    cam.orthographic = 0
    model.vis.global_.fovy = 47.0
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    if city and view == "canal":
        cam.lookat[:] = (19.0, 26.0, 5.5)
        cam.azimuth, cam.elevation, cam.distance = 81.0, -22.0, 44.5
    elif city and view == "route":
        cam.lookat[:] = (20.0, 27.0, 5.0)
        cam.azimuth, cam.elevation, cam.distance = -100.0, -54.0, 65.0 * max(1.0, 1.15 / aspect)
    elif view == "route" and leg is not None:
        orient(cam, model, leg, perspective)
        # The native side panels can leave less horizontal space than a 16:9 export.
        factor = max(1.0, (16 / 9) / aspect)
        if perspective:
            cam.distance *= factor
        else:
            model.vis.global_.fovy *= factor
    elif view != "follow":
        cam.orthographic = 1
        model.vis.global_.fovy = 56 / max(0.1, min(aspect, 1.0))
        cam.lookat[:] = (20.0 if city else 25.0, 25.0, 1.0)
        cam.azimuth, cam.elevation, cam.distance = 90.0, -90.0, 55.0
    else:
        cam.azimuth, cam.elevation, cam.distance = (-90.0, -12.0, 1.85) if city else (-116.0, -23.0, 1.65)


def follow(cam, data, flight, t, last_zoom=1.0):
    cam.lookat[:] = data.qpos[:3]
    cam.lookat[2] -= 0.10
    # Retain mouse zoom in the native viewer while framing both the drone and the pad.
    zoom = 1.0
    for item in flight.pickups:
        if item.drop is None:
            continue
        gap = max(0.0, item.drop - FALL_TIME - t, t - item.drop)
        if gap < 2:
            weight = (1 + np.cos(gap * np.pi / 2)) / 2
            zoom += 6.2 * weight
            cam.lookat[2] -= 3.5 * weight
    cam.distance *= zoom / last_zoom
    return zoom


def interactive(flight, args):
    import mujoco.viewer

    data = mj.MjData(flight.model)
    flight.seek(data, args.at)
    commands = []

    panels = args.scene == "lab" or args.camera == "follow"
    with mujoco.viewer.launch_passive(
        flight.model, data, key_callback=commands.append, show_left_ui=panels, show_right_ui=panels
    ) as viewer:
        view = args.camera
        zoom = 1.0
        t, paused = args.at, False
        leg = flight.leg_at(t)
        lines = True

        def reset_camera():
            viewport = viewer.viewport
            aspect = viewport.width / viewport.height if viewport.height and viewport.width else 16 / 9
            camera(viewer.cam, view, flight.model, leg, args.scene, viewer.opt, aspect)

        with viewer.lock():
            reset_camera()
        last = time.monotonic()
        while viewer.is_running():
            now = time.monotonic()
            if not paused:
                t += min(now - last, 0.1) * args.speed
            last = now
            while commands:
                key = commands.pop(0)
                if key == 32:  # Space
                    paused = not paused
                elif key in (262, 263):  # GLFW right, left
                    t += 5 if key == 262 else -5
                elif key == ord("V"):
                    views = ["route", "follow", "overview"]
                    if args.scene == "urban":
                        views.append("canal")
                    view = views[(views.index(view) + 1) % len(views)]
                    with viewer.lock():
                        reset_camera()
                        zoom = 1.0
                elif key == ord("L"):
                    lines = not lines
            t = max(0.0, t)
            if t >= args.end:
                if args.duration:
                    break
                t = 0.0
            with viewer.lock():
                flight.seek(data, t)
                if flight.leg_at(t) is not leg:
                    leg = flight.leg_at(t)
                    if view == "route":
                        reset_camera()
                viewer.user_scn.ngeom = 0
                if lines and view not in ("follow", "canal"):
                    decorate(
                        viewer.user_scn,
                        flight,
                        t,
                        perspective=args.scene in ("lab", "urban") and view == "route",
                        direct=args.scene != "urban",
                    )
                if view == "follow":
                    zoom = follow(viewer.cam, data, flight, t, zoom)
            viewer.sync()
            time.sleep(max(0.0, 1 / 60 - (time.monotonic() - now)))


def video_encoder(path, width, height, fps):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def tour_view(leg, t, y):
    """Cut on actual passage through the bridge, then show the pickup at 1:1."""
    if leg is None or t >= leg.end:
        return "follow"
    if leg.category == "home" or leg.path[-1, 1] >= 20:
        return "route"
    if y >= 36:
        return "route"
    return "canal" if y >= 22 else "follow"


def export(flight, args):
    data = mj.MjData(flight.model)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    leg = flight.leg_at(args.at)
    options = mj.MjvOption()
    width, height = (1920, 1080) if args.camera == "route" or args.scene == "urban" else (WIDTH, HEIGHT)
    flight.model.vis.global_.offwidth = width
    flight.model.vis.global_.offheight = height
    with mj.Renderer(
        flight.model, height=height, width=width, max_geom=flight.model.ngeom + 2400
    ) as renderer:

        def frame(t, phase="flight"):
            flight.seek(data, t)
            current = flight.leg_at(t)
            view = tour_view(current, t, data.qpos[1]) if args.camera == "tour" else args.camera
            camera(cam, view, flight.model, current, args.scene, options)
            perspective = args.scene in ("lab", "urban") and view == "route"
            if view == "follow":
                high = np.clip((data.qpos[2] - LOW) / (CRUISE - LOW), 0.0, 1.0)
                cam.distance = 1.42 + high * 0.45
                if args.scene != "urban":
                    cam.elevation = -18.0 - 14.0 * high
                follow(cam, data, flight, t)
            renderer.update_scene(data, camera=cam, scene_option=options)
            if view not in ("follow", "canal"):
                decorate(
                    renderer.scene,
                    flight,
                    t,
                    phase,
                    perspective=perspective,
                    direct=args.scene != "urban" or args.explain,
                )
            rgb = renderer.render()
            if args.kpi:
                from .mj_caption import budget_caption

                return budget_caption(rgb, flight, t, args.speed)
            if view == "route" and current is not None and (not perspective or args.explain):
                from .mj_caption import caption

                return caption(rgb, flight, current, t, phase, renderer.scene.camera[0])
            return rgb

        if args.snapshot:
            from PIL import Image

            Image.fromarray(frame(args.at, "plan" if args.explain else "flight")).save(args.snapshot)
            return
        fps = 30
        with video_encoder(args.video, width, height, fps) as encoder:
            if args.explain:
                # The explanatory stages are stills. Playback then uses the physics clock.
                stages = (["direct"] if leg.blocked else []) + ["grid", "plan"]
                for phase in stages:
                    still = frame(leg.start, phase).tobytes()
                    for _ in range(2 * fps):
                        encoder.stdin.write(still)
            for t in np.arange(args.at, args.end, args.speed / fps):
                encoder.stdin.write(frame(t).tobytes())
            if args.kpi:
                still = frame(args.end).tobytes()
                for _ in range(2 * fps):
                    encoder.stdin.write(still)
            elif args.explain or args.camera == "tour":
                still = frame(
                    args.end if flight.leg_at(args.end) is leg else np.nextafter(args.end, args.at)
                ).tobytes()
                for _ in range(fps):
                    encoder.stdin.write(still)
        if encoder.returncode:
            raise RuntimeError(f"ffmpeg exit code {encoder.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=None)
    parser.add_argument(
        "--kpi",
        action="store_true",
        help="Show the four cumulative mission indicators on urban video or snapshot exports",
    )
    parser.add_argument(
        "--budgeted", action="store_true", help="Use the budget-trained task policy and feasibility mask"
    )
    parser.add_argument("--time-limit", type=float, help="Mission deadline in simulated seconds")
    parser.add_argument("--energy-limit", type=float, help="Initial simulated charge")
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--planner", choices=ALL_PLANNERS, default="shortcut")
    parser.add_argument("--route-checkpoint", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--policy", choices=POLICIES, default="ppo")
    selection.add_argument(
        "--target", type=int, choices=range(N), help="Only fly HOME to this target (zero-based)"
    )
    parser.add_argument(
        "--scene", choices=("lab", "river", "urban"), default="lab", help="Lab, open river or urban canal"
    )
    parser.add_argument("--camera", choices=("follow", "overview", "route", "canal", "tour"), default="route")
    parser.add_argument("--at", type=float, default=0.0, help="Start in simulated seconds")
    parser.add_argument("--duration", type=float, help="Length in simulated seconds")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Export a captioned planning comparison or the full flight leg containing --at",
    )
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--check", action="store_true", help="Simulate without a graphics context")
    outputs.add_argument("--snapshot", type=Path, help="Render one PNG frame")
    outputs.add_argument("--video", type=Path, help="Render an MP4 with ffmpeg")
    args = parser.parse_args()
    if args.kpi and (
        args.scene != "urban" or not (args.snapshot or args.video) or args.explain or args.target is not None
    ):
        parser.error("--kpi needs --scene urban and a full mission --snapshot or --video without --explain")
    defaults = PRIMARY if args.budgeted else Budget()
    try:
        budget = Budget(
            defaults.seconds if args.time_limit is None else args.time_limit,
            defaults.energy if args.energy_limit is None else args.energy_limit,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.checkpoint is None:
        args.checkpoint = Path("runs/budget/semantic/best.pt" if args.budgeted else "runs/crowdnav/best.pt")
    if args.camera == "tour" and (args.scene != "urban" or not args.video or args.explain):
        parser.error("--camera tour requires --scene urban --video without --explain")
    if args.camera == "canal" and args.scene != "urban":
        parser.error("--camera canal is for --scene urban")
    if args.speed <= 0 or args.at < 0 or (args.duration is not None and args.duration <= 0):
        parser.error("Use nonnegative start time, positive duration and positive playback speed")
    if args.video and not shutil.which("ffmpeg"):
        parser.error("--video requires ffmpeg")
    torch.set_num_threads(1)
    actor, semantics = load_policy(args.policy, args.checkpoint) if args.target is None else (None, True)
    route_policy = None
    if args.planner == "ppo":
        from .waypoints import RoutePolicy

        root = Path("runs/urban" if args.scene == "urban" else "runs")
        if args.budgeted and args.scene == "urban":
            root = Path("runs/budget")
        route_policy = RoutePolicy.load(args.route_checkpoint or root / "route-ppo/best.pt")
    # For a fixed leg, there is no pickup or return to reserve.
    weights = RewardWeights() if args.budgeted and args.target is None else None
    env = DroneCleanupEnv(
        semantics=semantics,
        planner=args.planner,
        route_policy=route_policy,
        budget=budget,
        reward_weights=weights,
    )
    flight = Flight(env, actor, args.seed, args.scene, target=args.target)
    print(
        json.dumps(
            {
                "seed": args.seed,
                "scene": args.scene,
                "planner": args.planner,
                "route_budgeted": route_policy.budgeted if route_policy else None,
                "route_semantics": route_policy.semantics if route_policy else None,
                "event": "arrived"
                if args.target is not None and env.pos == env.points[args.target]
                else flight.event,
                "policy": args.policy if args.target is None else "fixed",
                "target": args.target,
                "horizontal_m": round(sum(length(leg.path) for leg in flight.legs), 4),
                "seconds": flight.duration,
                "mock_delivered": flight.delivered,
                "time_limit": budget.seconds,
                "energy_limit": budget.energy,
                "energy_used": round(budget.energy - env.battery, 5),
                "arrivals": env.arrivals,
                "legs": env.legs,
                "attempts": env.attempts,
                "tangles": env.tangles,
                "metrics": env.metrics(),
                "contact_steps": flight.contacts,
                "tracking_rmse_m": round(flight.rmse, 4),
                "peak_error_m": round(flight.peak, 4),
            }
        ),
        flush=True,
    )
    if args.check:
        return
    if flight.duration == 0:
        parser.error("No flight to replay. Check the budget or inspect the mission with --check.")
    if args.at >= flight.duration:
        parser.error(f"--at must be less than {flight.duration:g}")
    args.end = min(flight.duration, args.at + (args.duration or flight.duration))
    if args.explain:
        if not (args.video or args.snapshot) or args.duration is not None:
            parser.error(
                "--explain requires --video or --snapshot and selects the leg duration automatically"
            )
        leg = flight.leg_at(args.at)
        if leg is None or not len(leg.grid):
            parser.error("Choose a completed flight leg with --at")
        args.at, args.end, args.camera = leg.start, leg.end, "route"
    if args.video or args.snapshot:
        (args.video or args.snapshot).parent.mkdir(parents=True, exist_ok=True)
        export(flight, args)
    else:
        interactive(flight, args)


if __name__ == "__main__":
    main()
