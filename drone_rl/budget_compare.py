"""Paired end-to-end urban evaluation under time and charge limits."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean

import torch

from .compare import write_csv
from .env import DroneCleanupEnv
from .evaluate import act, load_policy
from .objectives import PRIMARY, SCENARIOS, Budget, RewardWeights, metrics
from .waypoints import RoutePolicy

# Vary the task policy on the same router; compare routers using nearest as a common control.
METHODS = (
    ("nearest", "astar8"),
    ("nearest", "dijkstra8"),
    ("nearest", "theta"),
    ("rule", "theta"),
    ("blind", "theta"),
    ("semantic", "theta"),
    ("nearest", "ppo"),
    ("legacy", "ppo"),
    ("semantic", "ppo"),
)
TASK_NAMES = {
    "nearest": "最近优先",
    "rule": "单字段规则",
    "blind": "无语义 PPO",
    "semantic": "六字段 PPO",
    "legacy": "原任务 PPO",
}
ROUTE_NAMES = {"astar8": "A*", "dijkstra8": "Dijkstra", "theta": "Theta*", "ppo": "PPO"}
KPI = ("per_100", "delivered_per_mission", "tangle_pct", "arrival_pct")


def mission(env, actor, seed):
    obs, _ = env.reset(seed=seed)
    components = {}
    visits = []
    while not env.done:
        action = act(actor, obs)
        if action < len(env.points):
            visits.append(str(action))
        obs, reward, _, _, info = env.step(action)
        for name, term in info["reward_terms"].items():
            components[name] = components.get(name, 0.0) + term
    return dict(
        seed=seed,
        **{
            k: info[k]
            for k in (
                "delivered",
                "energy",
                "seconds",
                "attempts",
                "tangles",
                "arrivals",
                "legs",
                "collisions",
                "event",
            )
        },
        reward=sum(components.values()),
        visits=" ".join(visits),
        **{f"reward_{key}": value for key, value in components.items()},
    )


def summarize(rows):
    counts = {
        key: sum(r[key] for r in rows)
        for key in ("delivered", "energy", "tangles", "attempts", "arrivals", "legs")
    }
    return dict(
        episodes=len(rows),
        **metrics(**counts, episodes=len(rows)),
        **counts,
        collisions=sum(r["collisions"] for r in rows),
        blocked=sum(r["event"] == "blocked" for r in rows),
        timeouts=sum(r["event"] == "timeout" for r in rows),
        depleted=sum(r["event"] == "battery empty" for r in rows),
        mean_seconds=fmean(r["seconds"] for r in rows),
        mean_reward=fmean(r["reward"] for r in rows),
    )


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def report(groups, budgets, seed, episodes, weights):
    lines = [
        "# 城市河道限时打捞实验",
        "",
        f"同一条河道，每组使用种子 {seed} 至 {seed + episodes - 1} 的 {episodes} 个布局。每个布局含 10 个漂浮物。模型使用已有 mock 字段，位置和潜在抓取结果在各方法间配对。",
        "",
        "## 四项指标",
        "",
        "- 单位能耗回收量用总投放件数除以实际总耗电，再折算到 100 单位模拟电量。这个数值可以高于每局回收件数。",
        "- 限时回收量按每局在两项预算内完成投放的件数取平均，中断局也计入。",
        "- 缠绕率按缠绕次数除以已完成的抓取尝试次数计算。",
        "- 路径到达率按成功抵达的航段数除以实际发起的非零航段数计算，包含返航。中断、未到达和预算耗尽导致的未完成航段均计入分母。各策略可能会选不同目标。",
        "",
        "比率按合计数计算。分母为零时显示「—」。模拟电量不对应瓦时。每局结束时重置资源。",
        "",
        f"一步奖励 = {weights.delivery:g} × 成功投放 − {weights.energy:g} × 耗电 − {weights.time:g} × 秒数 − {weights.tangle:g} × 缠绕 − {weights.collision:g} × 碰撞 − {weights.blocked:g} × 规划中断。违规动作另扣 1 分。",
        "",
        "所有方法均使用相同的预算检查。单字段规则优先选择没有可见缠绕迹象的最近目标。原任务 PPO 使用原有六字段任务权重。无语义与六字段任务 PPO 在同一 Theta* 航段规划器上训练，选用验证奖励最高的权重。PPO 航段规划使用原城市航点模型。",
        "",
    ]
    for budget in budgets:
        lines.extend(
            [
                f"## {budget.seconds:g} 秒，{budget.energy:g} 单位电量",
                "",
                "| 任务决策 | 路径规划 | 件 / 100 电量 ↑ | 限时件数 / 局 ↑ | 缠绕率 % ↓ | 路径到达率 % ↑ | 缠绕 / 尝试 | 到达 / 发起 |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in groups:
            if (r["time_limit"], r["energy_limit"]) != (budget.seconds, budget.energy):
                continue
            values = " | ".join(fmt(r[key]) for key in KPI)
            lines.append(
                f"| {TASK_NAMES[r['task']]} | {ROUTE_NAMES[r['planner']]} | {values} | {r['tangles']} / {r['attempts']} | {r['arrivals']} / {r['legs']} |"
            )
        lines.append("")
    lines.extend(["[逐局明细](episodes.csv) · [汇总数据](summary.csv) · [实验配置](config.json)", ""])
    return "\n".join(lines)


def run(args, budgets):
    torch.set_num_threads(1)
    paths = {"semantic": args.semantic, "blind": args.blind, "legacy": args.legacy}
    actors = {name: load_policy("ppo", path) for name, path in paths.items()}
    actors.update({key: load_policy(key, None) for key in ("nearest", "rule")})
    if not actors["semantic"][1] or actors["blind"][1]:
        raise ValueError("Check semantic and blind checkpoint assignments")
    route = RoutePolicy.load(args.route_checkpoint)
    weights = RewardWeights()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, groups = [], []
    for budget in budgets:
        for task, planner in METHODS:
            actor, sem = actors[task]
            env = DroneCleanupEnv(
                urban=True,
                semantics=sem,
                planner=planner,
                route_policy=route if planner == "ppo" else None,
                budget=budget,
                reward_weights=weights,
            )
            key = dict(time_limit=budget.seconds, energy_limit=budget.energy, task=task, planner=planner)
            trials = [
                dict(**key, **mission(env, actor, s)) for s in range(args.seed, args.seed + args.episodes)
            ]
            rows.extend(trials)
            groups.append(dict(**key, **summarize(trials)))
        print(f"Completed {budget.seconds:g}s / {budget.energy:g} units, {len(rows)} missions", flush=True)
    config = dict(
        seed=args.seed,
        episodes=args.episodes,
        budgets=[asdict(b) for b in budgets],
        weights=asdict(weights),
        models={k: str(v) for k, v in paths.items()},
        route_checkpoint=str(args.route_checkpoint),
    )
    write_csv(args.out / "episodes.csv", rows)
    write_csv(args.out / "summary.csv", groups)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(
        report(groups, budgets, args.seed, args.episodes, weights), encoding="utf-8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--time-limit", type=float)
    p.add_argument("--energy-limit", type=float)
    p.add_argument("--semantic", type=Path, default=Path("runs/budget/semantic/best.pt"))
    p.add_argument("--blind", type=Path, default=Path("runs/budget/blind/best.pt"))
    p.add_argument("--legacy", type=Path, default=Path("runs/crowdnav/best.pt"))
    p.add_argument("--route-checkpoint", type=Path, default=Path("runs/urban/route-ppo/best.pt"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.episodes < 1:
        p.error("Use at least one episode")
    budgets = SCENARIOS
    if args.time_limit is not None or args.energy_limit is not None:
        try:
            budgets = (
                Budget(
                    PRIMARY.seconds if args.time_limit is None else args.time_limit,
                    PRIMARY.energy if args.energy_limit is None else args.energy_limit,
                ),
            )
        except ValueError as exc:
            p.error(str(exc))
    if args.out is None:
        args.out = Path("runs/budget") / ("comparison" if len(budgets) > 1 else "single")
    run(args, budgets)


if __name__ == "__main__":
    main()
