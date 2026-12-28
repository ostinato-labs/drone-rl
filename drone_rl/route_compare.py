"""Compare direct PPO routes against A*, Dijkstra and Basic Theta* on matched worlds."""

import argparse
from copy import copy
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .compare import clearance, distance, mission, write_csv
from .env import DroneCleanupEnv, HORIZON, N
from .navigation import metres
from .planning import HOME, ROUTE_PLANNERS
from .waypoints import RISK_COST, RoutePolicy, ZONE, exposure

NAMES = {
    "astar8": "A*（八邻域）",
    "dijkstra8": "Dijkstra（八邻域）",
    "theta": "Theta*",
    "ppo": "六字段 PPO",
    "geometry": "去语义 PPO",
}


def measure(env, seed, target):
    goal = env.points[target]
    path, seconds, _, event = env.nav.fly(HOME, goal, HORIZON, 0.0)
    xy = np.asarray(list(map(metres, path)))
    risk = exposure(xy, list(map(metres, env.points)), env.profiles, metres(HOME), metres(goal))
    length = distance(xy)
    return dict(
        seed=seed,
        target=target,
        event=event,
        blocked_direct=int(not env.nav.visible(HOME, goal)),
        guide_m=distance(env.nav.raw_path),
        flown_m=length,
        seconds=seconds,
        exposure_m=risk,
        cost_m=length + RISK_COST * risk,
        clearance_m=clearance(xy if len(xy) > 1 else np.repeat(xy, 2, axis=0), env.nav.discs),
        waypoints=json.dumps(np.round(env.nav.raw_path, 5).tolist(), separators=(",", ":")),
    )


def swap_test(env, seed, target):
    """Rotate the existing nine non-goal profiles without moving any object or changing the policy."""
    probe = copy(env)
    probe.profiles = env.profiles.copy()
    indices = [i for i in range(N) if i != target]
    for src, dst in zip(indices, indices[1:] + indices[:1]):
        probe.profiles[dst] = env.profiles[src]
    alt = env.route_policy.plan(probe, HOME, env.points[target])
    return dict(
        seed=seed,
        target=target,
        changed=int(not np.array_equal(env.nav.raw_path, alt.path)),
        rotated_arrived=int(alt.reached),
        rotated_waypoints=json.dumps(np.round(alt.path, 5).tolist(), separators=(",", ":")),
    )


def aggregate(rows):
    """Compute rates on all cases and continuous metrics on the common successful intersection."""
    failed = {(r["seed"], r["target"]) for r in rows if r["event"] != "arrived"}
    results = []
    for name in dict.fromkeys(r["planner"] for r in rows):
        cases = [r for r in rows if r["planner"] == name]
        paired = [r for r in cases if (r["seed"], r["target"]) not in failed]
        avg = {
            key: round(fmean(r[key] for r in paired), 6) if paired else None
            for key in ("guide_m", "flown_m", "seconds", "exposure_m", "cost_m", "clearance_m")
        }
        results.append(
            dict(
                planner=name,
                n=len(cases),
                arrivals=sum(r["event"] == "arrived" for r in cases),
                collisions=sum(r["event"] == "collision" for r in cases),
                paired=len(paired),
                **avg,
            )
        )
    return results


def report(result):
    legs = result["legs"]
    urban = result.get("scene") == "urban"
    unit = "组目标布局" if urban else "张地图"
    lines = [
        "# 单无人机航点规划对比",
        "",
        f"测试种子 {result['seed']} 起共 {result['episodes']} {unit}。每组测试中，各方法均从同一回收点飞往相同的 10 个目标。每种方法的到达数和碰撞数按全部航段计算，其余指标只统计所有方法都成功的 {legs[0]['paired']} 段。",
        "",
        "| 方法 | 到达 | 碰撞 | 航程 (m) | 飞行时间 (s) | 加权暴露 (m) | 综合代价 (m) | 平均最小净空 (m) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in legs:
        values = " | ".join(
            f"{r[k]:.3f}" if r[k] is not None else "—"
            for k in ("flown_m", "seconds", "exposure_m", "cost_m", "clearance_m")
        )
        lines.append(f"| {NAMES[r['planner']]} | {r['arrivals']} / {r['n']} | {r['collisions']} | {values} |")
    lines.extend(
        [
            "",
            "所有方法使用同一张障碍图、ORCA 和 CrowdSim。航程和暴露按实际水平位移计算，飞行时间为仿真时长。A* 和 Dijkstra 使用八邻域，Theta* 在搜索中检查父节点到邻居的视线。PPO 从可见候选点中逐次选择，最多 8 步，不调用传统搜索。",
            "",
            f"模拟代价 = 航程 + {RISK_COST:g} × 加权暴露。统计在起终点之外的垃圾周围 {ZONE:g} m 内穿过的长度，按六字段触发项占比加权，重叠区累加。这是人为设定的绕行偏好，与抓取成功率和真实缠绕概率无关。传统方法只优化几何距离。去语义实验保留相同区域位置、相交长度、奖励和训练预算，只移除六字段取值。",
            "",
            "## 完整打捞任务",
            "",
            "固定最近优先策略，每次携带一件，目标位置和抓取抽样按种子配对。以下均值包含提前终止的任务。",
            "",
            "| 方法 | 任务数 | 规划中断 | 平均回收 (件) | 平均总航程 (m) | 平均总耗时 (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in result["missions"]:
        lines.append(
            f"| {NAMES[r['planner']]} | {r['n']} | {r['blocked']} | {r['delivered']:.2f} | {r['flown_m']:.2f} | {r['seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 固定几何，仅交换语义",
            "",
            "保持起终点、全部位置与网络权重不变。把其余九个目标的整组六字段按编号循环平移一位，再比较航点序列。",
        ]
    )
    for name, count in result["changed"].items():
        lines.append(f"- {NAMES[name]} 有 {count} / {legs[0]['n']} 段改变了航点。")
    lines.extend(["", "[语义交换明细](swaps.csv)"])
    if "physics" in result:
        q = result["physics"]
        lines.extend(
            [
                "",
                "## MuJoCo X2 动力学检查",
                "",
                f"前 {q['maps']} {unit}共 {q['n']} 次单航段回放，{q['contacts']} 次出现机体接触。相对平滑参考指令的最大位置误差为 {q['peak_m']:.3f} m。详见 [physics.csv](physics.csv)。",
            ]
        )
    lines.extend(
        ["", "[逐航段结果及航点](legs.csv) · [完整任务记录](missions.csv) · [模型和实验配置](summary.json)"]
    )
    if urban:
        lines.insert(
            2, "固定城市河道，按种子改变漂浮物位置和原有 mock 字段的分配。净空按 8 m 巡航层的保守包络计算。\n"
        )
    return "\n".join(lines) + "\n"


def compare(checkpoint, geometry, seed, episodes, out, physics=0, scene="lab"):
    actor = RoutePolicy.load(checkpoint)
    if not actor.semantics:
        raise ValueError("The main route checkpoint must use semantics")
    methods = {
        name: DroneCleanupEnv(
            urban=scene == "urban", planner=name, route_policy=actor if name == "ppo" else None
        )
        for name in ROUTE_PLANNERS
    }
    if geometry:
        blind = RoutePolicy.load(geometry)
        if blind.semantics:
            raise ValueError("Pass a --no-semantics checkpoint as the ablation")
        methods["geometry"] = DroneCleanupEnv(urban=scene == "urban", planner="ppo", route_policy=blind)
    legs, missions, checks, swaps = [], [], [], []
    out.mkdir(parents=True, exist_ok=True)
    for s in range(seed, seed + episodes):
        for key, env in methods.items():
            env.reset(seed=s)
            for target in range(N):
                legs.append(dict(planner=key, **measure(env, s, target)))
                if env.planner == "ppo":
                    swaps.append(dict(planner=key, **swap_test(env, s, target)))
                if s < seed + physics and key != "geometry":
                    from .mj_flight import Flight

                    f = Flight(env, None, s, scene=scene, target=target)
                    checks.append(
                        dict(
                            seed=s,
                            target=target,
                            planner=key,
                            arrived=int(env.pos == env.points[target]),
                            contact_steps=f.contacts,
                            peak_m=f.peak,
                            rmse_m=f.rmse,
                        )
                    )
            missions.append(dict(seed=s, planner=key, **mission(env, None, s)))
        if (s - seed + 1) % 10 == 0:
            print(f"Maps {s - seed + 1}/{episodes}", flush=True)
    write_csv(out / "swaps.csv", swaps)
    write_csv(out / "legs.csv", legs)
    write_csv(out / "missions.csv", missions)
    summaries = []
    for name in methods:
        rows = [r for r in missions if r["planner"] == name]
        summaries.append(
            dict(
                planner=name,
                n=len(rows),
                blocked=sum(r["event"] == "blocked" for r in rows),
                **{
                    k: fmean(r[k] for r in rows)
                    for k in ("flown_m", "seconds", "delivered", "collision", "tangles")
                },
            )
        )
    result = dict(
        seed=seed,
        episodes=episodes,
        scene=scene,
        checkpoint=str(checkpoint),
        geometry=str(geometry) if geometry else None,
        zone_m=ZONE,
        exposure_weight=RISK_COST,
        legs=aggregate(legs),
        missions=summaries,
    )
    result["changed"] = {
        k: sum(r["changed"] for r in swaps if r["planner"] == k)
        for k in methods
        if methods[k].planner == "ppo"
    }
    if checks:
        write_csv(out / "physics.csv", checks)
        result["physics"] = dict(
            maps=physics,
            n=len(checks),
            contacts=sum(r["contact_steps"] > 0 for r in checks),
            peak_m=max(r["peak_m"] for r in checks),
        )
    write_csv(out / "means.csv", result["legs"])
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report(result), encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--geometry", type=Path, help="Optional checkpoint trained without semantics")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--scene", choices=("lab", "urban"), default="lab")
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--physics", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    root = Path("runs/urban" if args.scene == "urban" else "runs")
    if args.out is None:
        args.out = root / "route-compare"
    if args.checkpoint is None:
        args.checkpoint = root / "route-ppo/best.pt"
    if args.episodes < 1 or not 0 <= args.physics <= args.episodes:
        p.error("Specify at least one episode and a valid physics subset")
    torch.set_num_threads(1)
    print(report(compare(**vars(args))))


if __name__ == "__main__":
    main()
