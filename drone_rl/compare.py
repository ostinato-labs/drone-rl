"""Paired comparisons: same endpoint navigation and complete cleanup missions."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .env import DroneCleanupEnv, HORIZON, N
from .evaluate import POLICIES, act, load_policy
from .navigation import DT, RADIUS, SPEED, metres
from .planning import HOME, PLANNERS


def distance(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def clearance(points, discs):
    """Smallest swept horizontal gap between the vehicle boundary and any obstacle."""
    centers, radii = np.asarray(discs)[:, :2], np.asarray(discs)[:, 2]
    a = points[:-1, None, :]
    vec = points[1:, None, :] - a
    delta = centers - a
    u = np.sum(delta * vec, axis=2) / np.maximum(1e-15, np.sum(vec**2, axis=2))
    offsets = delta - np.clip(u, 0, 1)[:, :, None] * vec
    return float(np.min(np.linalg.norm(offsets, axis=2) - radii - RADIUS))


def leg_result(env, start, target):
    """Evaluate a single trip independently of target selection and mission budget."""
    goal = env.points[target]
    guide = np.asarray([metres(start), *env.nav.route(start, goal)])
    path, seconds, _, event = env.nav.fly(start, goal, HORIZON, 0.0)
    points = np.asarray(list(map(metres, path)))
    stats = dict(
        planner=env.planner,
        target=target,
        arrived=int(event == "arrived"),
        collision=int(event == "collision"),
        guide_m=distance(guide),
        flown_m=distance(points),
        seconds=seconds,
        clearance_m=clearance(points, env.nav.discs),
    )
    return stats, points


def mission(env, actor, seed):
    obs, _ = env.reset(seed=seed)
    reward, total = 0.0, 0.0
    visits = []
    while not env.done:
        action = act(actor, obs)
        if action < N:
            visits.append(action)
        obs, score, _, _, info = env.step(action)
        reward += score
        if len(env.path) > 1:
            total += distance(np.asarray(list(map(metres, env.path))))
    return dict(
        delivered=info["delivered"],
        attempts=info["attempts"],
        tangles=info["tangles"],
        collision=info["collisions"],
        seconds=info["seconds"],
        energy=info["energy"],
        flown_m=total,
        reward=reward,
        event=info["event"],
        visits=" ".join(map(str, visits)),
    )


def summarize(rows, keys, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for group, cases in groups.items():
        means = {k: round(fmean(case[k] for case in cases), 5) for k in fields}
        result.append({**dict(zip(keys, group)), "n": len(cases), **means})
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        output = csv.DictWriter(file, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def check_physics(policies, seeds):
    """Replay only the requested subset, so ordinary evaluation needs no MuJoCo."""
    from .mj_flight import Flight

    rows = []
    for seed in seeds:
        for name, (actor, semantics) in policies.items():
            for planner in PLANNERS:
                env = DroneCleanupEnv(semantics=semantics, planner=planner)
                flight = Flight(env, actor, seed)
                rows.append(
                    dict(
                        seed=seed,
                        policy=name,
                        planner=planner,
                        contact_steps=flight.contacts,
                        peak_error_m=round(flight.peak, 5),
                        mock_delivered=flight.delivered,
                    )
                )
    return rows


def report(summary):
    names = {
        "astar4": "四邻域 A*",
        "astar8": "八邻域 A*",
        "dijkstra8": "八邻域 Dijkstra",
        "shortcut": "四邻域 A* + 视线简化",
    }
    policies = {
        "nearest": "最近优先",
        "rule": "避缠绕规则",
        "ppo": "六字段 PPO" if summary["ppo_semantics"] else "无语义 PPO",
    }
    seeds = summary["seeds"]
    n = len(seeds)
    lines = [
        "# 单无人机打捞对照实验",
        "",
        f"共 {n} 张地图，种子 {seeds[0]}–{seeds[-1]}。每张图共用障碍、{N} 个目标、六字段 mock 属性和每个目标的抓取随机数。PPO 权重为 `{summary['checkpoint']}`。",
        "",
        "## 固定起终点，比较绕障路径",
        "",
        f"每种方法独立飞行 {n * N} 段，每段从回收点飞到一个指定目标。所有方法共用 ORCA、{SPEED:g} m/s 限速和 {DT:g} s 步长。",
        "",
        "| 规划方法 | 到达率 | 碰撞率 | 航点折线 (m) | 水平航程 (m) | 飞行时间 (s) | 平均最小净空 (m) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["legs"]:
        lines.append(
            f"| {names[r['planner']]} | {r['arrived']:.2%} | {r['collision']:.2%} | {r['guide_m']:.2f} | {r['flown_m']:.2f} | {r['seconds']:.2f} | {r['clearance_m']:.2f} |"
        )
    lines.extend(
        [
            "",
            "航点折线为 ORCA 调速前的几何长度，水平航程累计 CrowdSim 的实际水平位移。先求每段飞行中机体边缘到障碍边缘的最小距离，再跨航段平均。飞行时间按仿真时钟计算。八邻域 A* 和 Dijkstra 的网格最短距离相同，等长解的转折位置可能不同。",
            "",
            "## 完整任务，比较选点与抓取",
            "",
            f"除缠绕率外，每行是 {n} 局的均值。比较策略时固定规划方法。最近优先逐个尝试，避缠绕规则优先访问没有明显缠绕迹象的目标。PPO 使用同一组已训练权重，按最大概率选动作。",
            "",
            "| 规划方法 | 策略 | 回收 (件) | 抓取 (次) | 缠绕 (次) | 缠绕率 | 航程 (m) | 耗时 (s) | 耗电 (单位) | 回报 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary["missions"]:
        rate = f"{r['tangles'] / r['attempts']:.2%}" if r["attempts"] else "—"
        lines.append(
            f"| {names[r['planner']]} | {policies[r['policy']]} | {r['delivered']:.2f} | {r['attempts']:.2f} | {r['tangles']:.2f} | {rate} | {r['flown_m']:.2f} | {r['seconds']:.2f} | {r['energy']:.2f} | {r['reward']:.2f} |"
        )
    lines.extend(
        [
            "",
            "仅在回收点完成投放才计入回收。总耗时包含飞行、升降、抓取、投放和跳过动作。提前空载返航会结束本局。缠绕率用全部缠绕次数除以全部抓取次数，跳过目标不计入抓取。",
            "",
            "逐航段数据见 [legs.csv](legs.csv)，逐局数据及所选目标序列见 [missions.csv](missions.csv)。结果只反映当前 mock 抓取假设。",
        ]
    )
    if "physics" in summary:
        q = summary["physics"]
        lines.extend(
            [
                "",
                "## MuJoCo 回放检查",
                "",
                f"前 {q['seeds']} 张地图的 {q['runs']} 次 X2 完整回放中，有 {q['contacts']} 次检测到接触。相对平滑参考轨迹的位置误差峰值为 {q['peak_error_m']:.4f} m。抓取与投放沿用任务环境的事件判定。[逐次回放结果](physics.csv)",
            ]
        )
    return "\n".join(lines) + "\n"


def compare(checkpoint, seeds, out, physics=0):
    seeds = list(seeds)
    if not seeds or not 0 <= physics <= len(seeds):
        raise ValueError("Provide at least one seed and a valid physics subset")
    policies = {key: load_policy(key, checkpoint) for key in POLICIES}
    legs, missions = [], []
    for seed in seeds:
        for planner in PLANNERS:
            env = DroneCleanupEnv(planner=planner)
            env.reset(seed=seed)
            for target in range(N):
                row, _ = leg_result(env, HOME, target)
                legs.append(dict(seed=seed, **row))
            for name, (actor, semantics) in policies.items():
                env = DroneCleanupEnv(semantics=semantics, planner=planner)
                missions.append(dict(seed=seed, planner=planner, policy=name, **mission(env, actor, seed)))

    leg_means = summarize(
        legs, ["planner"], ["arrived", "collision", "guide_m", "flown_m", "seconds", "clearance_m"]
    )
    mission_means = summarize(
        missions,
        ["planner", "policy"],
        ["delivered", "attempts", "tangles", "collision", "seconds", "energy", "flown_m", "reward"],
    )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "legs.csv", legs)
    write_csv(out / "missions.csv", missions)
    write_csv(out / "leg_means.csv", leg_means)
    write_csv(out / "mission_means.csv", mission_means)
    summary = {
        "checkpoint": str(checkpoint),
        "ppo_semantics": bool(policies["ppo"][1]),
        "seeds": [int(s) for s in seeds],
        "legs": leg_means,
        "missions": mission_means,
    }
    if physics:
        checks = check_physics(policies, seeds[:physics])
        write_csv(out / "physics.csv", checks)
        summary["physics"] = dict(
            seeds=physics,
            runs=len(checks),
            contacts=sum(r["contact_steps"] > 0 for r in checks),
            peak_error_m=max(r["peak_error_m"] for r in checks),
        )
    (out / "report.md").write_text(report(summary), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("runs/crowdnav/best.pt"))
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("runs/compare"))
    parser.add_argument(
        "--physics", type=int, default=0, help="Also replay the first K maps with the MuJoCo X2"
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not 0 <= args.physics <= args.episodes:
        parser.error("--physics must be in [0, episodes]")
    torch.set_num_threads(1)
    result = compare(args.checkpoint, range(args.seed, args.seed + args.episodes), args.out, args.physics)
    for key in ("legs", "missions"):
        for row in result[key]:
            print(row)


if __name__ == "__main__":
    main()
