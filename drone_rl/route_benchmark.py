"""Compare waypoint planners while holding the task actor and paired mock layouts fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .budget_compare import KPI, fmt, mission, summarize
from .compare import write_csv
from .env import DroneCleanupEnv
from .evaluate import load_policy
from .navigation import metres
from .objectives import PRIMARY, SCENARIOS, Budget, RewardWeights
from .planning import HOME, ROUTE_PLANNERS
from .route_compare import swap_test
from .waypoints import RoutePolicy

LABELS = {
    "astar8": "A*",
    "dijkstra8": "Dijkstra",
    "theta": "Theta*",
    "ppo": "六字段航点 PPO",
    "blind": "去语义航点 PPO",
    "previous": "原航点 PPO",
}


class TracedRoute:
    """Keep the last planned leg for a terminal failure, without modifying any action."""

    def __init__(self, policy):
        self.policy = policy

    def plan(self, env, start, goal):
        self.start = start
        self.goal = goal
        self.time_left = env.budget.seconds - env.elapsed
        self.charge_left = env.battery
        self.loaded = env.carrying
        self.route = self.policy.plan(env, start, goal)
        return self.route

    def failure(self, row):
        r = self.route
        cause = row["event"]
        if cause == "blocked":
            cause = "tracker" if r.reached else "waypoint limit" if r.mask.any() else "dead end"
        return dict(
            seed=row["seed"],
            leg=row["legs"],
            loaded=int(self.loaded),
            start_m=metres(self.start),
            goal_m=metres(self.goal),
            time_left=self.time_left,
            charge_left=self.charge_left,
            cause=cause,
            steps=len(r.path) - 1,
            path=json.dumps(np.round(r.path, 3).tolist(), separators=(",", ":")),
        )


def evaluate_group(job):
    budget, method, args = job
    torch.set_num_threads(1)
    task, semantics = load_policy("ppo", args.task_checkpoint)
    if not semantics:
        raise ValueError("Expected the shared six-field task policy")
    route = None
    if method in ("ppo", "blind", "previous"):
        route = RoutePolicy.load(getattr(args, method))
        if (route.semantics, route.budgeted) != (method != "blind", method != "previous"):
            raise ValueError(f"Wrong waypoint model for {method}")
    if method == "ppo":
        route = TracedRoute(route)
    env = DroneCleanupEnv(
        urban=True,
        semantics=True,
        planner="ppo" if route else method,
        route_policy=route,
        budget=budget,
        reward_weights=RewardWeights(),
    )
    key = dict(time_limit=budget.seconds, energy_limit=budget.energy, task="semantic", planner=method)
    rows, failures = [], []
    for seed in range(args.seed, args.seed + args.episodes):
        row = dict(**key, **mission(env, task, seed))
        rows.append(row)
        if method == "ppo" and row["arrivals"] < row["legs"]:
            failures.append(dict(**key, **route.failure(row)))
    return rows, dict(**key, **summarize(rows)), failures


def probes(args, budget):
    """Change only the identities of the nine other profiles. Keep target, resources and geometry."""
    rows = []
    for name in ("ppo", "blind"):
        policy = RoutePolicy.load(getattr(args, name))
        env = DroneCleanupEnv(
            urban=True, planner="ppo", route_policy=policy, budget=budget, reward_weights=RewardWeights()
        )
        for seed in range(args.seed, args.seed + args.episodes):
            env.reset(seed=seed)
            for idx, goal in enumerate(env.points):
                if not env.can_deliver(HOME, goal):
                    continue
                original = policy.plan(env, HOME, goal)
                env.nav.raw_path = original.path
                alt = swap_test(env, seed, idx)
                rows.append(
                    dict(
                        planner=name,
                        reached=int(original.reached),
                        waypoints=json.dumps(np.round(original.path, 5).tolist(), separators=(",", ":")),
                        **alt,
                    )
                )
    return rows


def report(groups, config, swaps, failures):
    lines = [
        "# 限时限电下的航点规划对比",
        "",
        f"同一六字段任务 PPO 负责选目标与打捞。每种方法测试相同的 {config['episodes']} 个城市河道布局，"
        f"起始种子为 {config['seed']}。同一目标共享抓取随机数，实际飞行耗时和耗电会影响后续决策。",
        "",
        "## 统计口径",
        "",
        "- 单位能耗回收量按投放总件数 × 100 / 实际总耗电计算，耗电为模拟单位。",
        "- 限时回收量为预算内完成返航投放的总件数除以所有局数，包含提前结束的任务。",
        "- 抓取缠绕率按缠绕总次数 / 已完成抓取总次数计算。抓取结果由已有 mock 和配对随机数决定。"
        "路径通过可用时间、电量和目标序列间接影响缠绕率。",
        "- 到达率按成功抵达的航段数 / 发起的非零航段数计算，包含返航、中断和耗尽资源的航段。分母为零时显示「—」。",
        "",
        "所有方法共享任务动作掩码、碰撞包络和 ORCA 跟踪器。A* 与 Dijkstra 使用八邻域，Theta* 使用视线检查。"
        "航点 PPO 直接选择候选航点，无网格搜索回退。去语义对照只屏蔽航点输入中的字段，任务层仍保留语义。"
        "原航点 PPO 使用旧城市权重。",
        "",
    ]
    for b in config["budgets"]:
        lines.extend(
            [
                f"## {b['seconds']:g} 秒，{b['energy']:g} 单位电量",
                "",
                "| 航点规划 | 件 / 100 电量 ↑ | 限时件 / 局 ↑ | 缠绕率 % ↓ | 到达率 % ↑ | 投放总数 | 缠绕 / 抓取 | 到达 / 发起 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in groups:
            if (r["time_limit"], r["energy_limit"]) == (b["seconds"], b["energy"]):
                vals = " | ".join(fmt(r[k]) for k in KPI)
                lines.append(
                    f"| {LABELS[r['planner']]} | {vals} | {r['delivered']} | "
                    f"{r['tangles']} / {r['attempts']} | {r['arrivals']} / {r['legs']} |"
                )
        lines.append("")
    if failures:
        lines.extend(
            [
                "## 六字段航点 PPO 未到达航段",
                "",
                "按每个航段开始时的剩余预算记录。航点坐标以米计。航点序列是策略输出，资源耗尽时实际飞行可能提前结束。",
                "",
                "[查看未到达航段、原因和航点序列](failures.csv)",
                "",
            ]
        )
    if swaps:
        lines.extend(
            [
                "## 固定几何的语义交换检查",
                "",
                "使用首组预算，从回收点飞向每个可选目标。保持目标、位置和预算不变，将其余九件物品的六字段整体轮换一位。"
                "以下统计比较规划航点序列，独立于整局评测，不能据此推断回收量提高。",
                "",
            ]
        )
        for name in ("ppo", "blind"):
            s = [row for row in swaps if row["planner"] == name]
            lines.append(f"- {LABELS[name]} 有 {sum(r['changed'] for r in s)} / {len(s)} 条路径发生变化。")
        lines.extend(["", "[航点序列明细](swaps.csv)", ""])
    lines.extend(["[逐局记录](episodes.csv) · [四指标汇总](summary.csv) · [评测配置](config.json)", ""])
    return "\n".join(lines)


def run(args, budgets):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(b, m, args) for b in budgets for m in (*ROUTE_PLANNERS, "blind", "previous")]
    episodes, groups, failures = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows, group, missed in pool.map(evaluate_group, jobs):
            failures.extend(missed)
            episodes.extend(rows)
            groups.append(group)
            print(
                f"{len(groups)}/{len(jobs)}  {group['time_limit']}s {group['energy_limit']} "
                f"{group['planner']}  " + " / ".join(fmt(group[k]) for k in KPI),
                flush=True,
            )
    config = dict(
        comparison="waypoints",
        seed=args.seed,
        episodes=args.episodes,
        budgets=[asdict(b) for b in budgets],
        weights=asdict(RewardWeights()),
        models={name: str(getattr(args, name)) for name in ("task_checkpoint", "ppo", "blind", "previous")},
    )
    write_csv(args.out / "episodes.csv", episodes)
    write_csv(args.out / "summary.csv", groups)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if failures:
        write_csv(args.out / "failures.csv", failures)
    swaps = probes(args, budgets[0])
    if swaps:
        write_csv(args.out / "swaps.csv", swaps)
    (args.out / "report.md").write_text(report(groups, config, swaps, failures), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--time-limit", type=float)
    p.add_argument("--energy-limit", type=float)
    p.add_argument("--task-checkpoint", type=Path, default=Path("runs/budget/semantic/best.pt"))
    p.add_argument("--ppo", type=Path, default=Path("runs/budget/route-ppo/best.pt"))
    p.add_argument("--blind", type=Path, default=Path("runs/budget/route-blind/best.pt"))
    p.add_argument("--previous", type=Path, default=Path("runs/urban/route-ppo/best.pt"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if min(args.episodes, args.workers) < 1:
        p.error("Use positive episode and worker counts")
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
        args.out = Path("runs/budget") / ("route-comparison" if len(budgets) > 1 else "route-single")
    run(args, budgets)


if __name__ == "__main__":
    main()
