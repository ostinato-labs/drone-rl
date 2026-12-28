"""Paired closed-loop evaluation of single-UAV active sensing and pickup decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from ..compare import write_csv
from ..objectives import Budget, PRIMARY, metrics, RewardWeights
from . import controls
from .env import ActiveEnv
from .policy import Actor, VARIANTS, act, load

BUDGETS = (PRIMARY, Budget(75, 100), Budget(300, 25), Budget(200, 70))
MAIN = ("nearest_astar", "nearest_theta", "greedy", "mpc", "blind", "passive", "active")
CHECKS = ("init", "no_scan", "no_lead", "static")
LABELS = dict(
    nearest_astar="最近优先 + A*",
    nearest_theta="最近优先 + Theta*",
    greedy="六字段贪心",
    mpc="两步 MPC",
    blind="无语义 PPO",
    passive="被动感知 PPO",
    active="主动感知 PPO",
    init="主动模型初始化",
    no_scan="主动模型禁用复查",
    no_lead="关闭末段拦截提前量",
    static="静止漂浮物",
)
KPI = ("per_100", "delivered_per_mission", "tangle_pct", "arrival_pct")
COUNTS = ("delivered", "energy", "tangles", "attempts", "arrivals", "legs")


def controller(method, root, budget):
    planner = "astar8" if method == "nearest_astar" else "theta"
    variant = method if method in VARIANTS else "active"
    sem, active = VARIANTS[variant]
    env = ActiveEnv(
        semantics=sem,
        active=active and method != "no_scan",
        budget=budget,
        planner=planner,
        current=method != "static",
        lead=method != "no_lead",
    )
    rules = dict(
        nearest_astar=controls.nearest,
        nearest_theta=controls.nearest,
        greedy=controls.greedy,
        mpc=controls.mpc,
    )
    if method in rules:
        return env, rules[method]
    if method == "init":
        data = torch.load(root / "active/best.pt", weights_only=True, map_location="cpu")
        initial = root / "active/initial.pt"
        if initial.exists():
            actor = load(initial)
        else:
            # Old v1 runs saved only trained weights and used the hand-written prior.
            torch.manual_seed(data["seed"])
            actor = Actor(action_prior=data.get("action_prior", True)).eval()
    else:
        actor = load(root / variant / "best.pt")
        if actor.variant != variant:
            raise ValueError(f"Checkpoint mismatch for {variant}")
    return env, lambda obs: act(actor, obs)


def mission(env, decide, seed):
    obs, info = env.reset(seed=seed)
    steps = []
    reward = 0.0
    components = {}
    while not env.done:
        action = decide(obs)
        if not obs["mask"][action]:
            raise ValueError("Policy selected a masked action")
        obs, r, _, _, info = env.step(action)
        reward += r
        for k, v in info["reward_terms"].items():
            components[k] = components.get(k, 0.0) + v
        steps.append(
            [action, info["event"], info["side"], round(info["seconds"], 4), round(info["energy"], 4)]
        )
        if len(steps) > 30:
            raise RuntimeError("No progress within the finite action set")
    row = {
        k: info[k]
        for k in (
            *COUNTS,
            "collisions",
            "scans",
            "surveys",
            "discovered",
            "inspected",
            "seconds",
            "lost",
            "home",
            "event",
            "carrying",
        )
    }
    return dict(
        seed=seed,
        **row,
        reward=reward,
        **{f"reward_{k}": v for k, v in components.items()},
        actions=json.dumps(steps, separators=(",", ":")),
    )


def summarize(rows):
    n = len(rows)
    sums = {k: sum(row[k] for row in rows) for k in COUNTS}
    mean = {
        k: fmean(row[k] for row in rows)
        for k in ("reward", "home", "scans", "surveys", "discovered", "inspected", "lost", "seconds")
    }
    return dict(
        episodes=n,
        **metrics(**sums, episodes=n),
        **sums,
        scans_per_mission=mean["scans"],
        inspected_per_mission=mean["inspected"],
        discovered_per_mission=mean["discovered"],
        surveys_per_mission=mean["surveys"],
        missed_intercepts_per_mission=mean["lost"],
        home_pct=100 * mean["home"],
        mean_reward=mean["reward"],
        mean_seconds=mean["seconds"],
        collisions=sum(r["collisions"] for r in rows),
        blocked=sum(r["event"] == "blocked" for r in rows),
    )


def group(job):
    method, root, budget, seed, n, run = job
    torch.set_num_threads(1)
    env, decide = controller(method, root, budget)
    key = dict(
        time_limit=budget.seconds,
        energy_limit=budget.energy,
        method=method,
        train_seed=run,
        planner=env.planner,
    )
    trials = [dict(**key, **mission(env, decide, seed + i)) for i in range(n)]
    return trials, dict(**key, **summarize(trials))


def paired(rows, samples=3000, *, treatment="active"):
    """Pair by layout. Replicated models share the same layout resampling index."""
    groups = {}
    for row in rows:
        key = (row["seed"], row.get("train_seed", ""))
        by_key = groups.setdefault(row["method"], {})
        if key in by_key:
            raise ValueError(f"Duplicate mission {key}")
        by_key[key] = [row[k] for k in COUNTS]
    layouts = sorted({k[0] for k in groups[treatment]})
    reps = sorted({k[1] for k in groups[treatment]})
    n = len(layouts)
    indices = np.random.default_rng(174).integers(n, size=(samples, n))
    scores = {}
    for name, group in groups.items():
        # The original benchmark also pairs deterministic rules (no train seed)
        # with a single network. A replicated experiment needs every seed.
        seeds = sorted({k[1] for k in group})
        if len(seeds) != len(reps) or (len(reps) > 1 and seeds != reps) or len(group) != n * len(reps):
            raise ValueError(f"Unpaired training runs for {name}")
        if {k[0] for k in group} != set(layouts):
            raise ValueError(f"Unpaired layouts for {name}")
        data = np.asarray([[group[layout, rep] for rep in seeds] for layout in layouts], float).mean(axis=1)
        totals = np.vstack((data.sum(axis=0), data[indices].sum(axis=1)))
        d, e, t, a, g, legs = totals.T
        with np.errstate(divide="ignore", invalid="ignore"):
            scores[name] = np.column_stack((100 * d / e, d / n, 100 * t / a, 100 * g / legs))
    comparisons = []
    for name in scores:
        if name == treatment:
            continue
        diff = scores[treatment] - scores[name]
        for j, k in enumerate(KPI):
            series = diff[1:, j]
            valid = series[np.isfinite(series)]
            lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
            comparisons.append(
                dict(
                    reference=name,
                    metric=k,
                    delta=diff[0, j] if np.isfinite(diff[0, j]) else None,
                    lower=lo,
                    upper=hi,
                    valid_draws=len(valid),
                )
            )
    return comparisons


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


def report(groups, config, replicas, deltas):
    lines = [
        "# 单无人机主动感知与动态打捞",
        "",
        f"每组使用 {config['episodes']} 个配对布局，从种子 {config['seed']} 开始。每局 10 个物品，均取自原有 12 个 mock。"
        "已知城市障碍图，初始垃圾位置未知。各组共用初始位置、朝向、漂流曲线和逐目标抓取抽样，静态对照单独冻结水流。",
        "",
        "## 指标与决策边界",
        "",
        "每 100 模拟电量的投放件数按总投放除以实际总耗电折算。限时件数仅计成功带回并投放的物品，包含中断局。"
        "缠绕率分母为已接触目标的抓取次数。到达率分母为已发起的非零航段，包含调查、复查、接近、末段拦截和返航。"
        "未拦截到目标的次数另列在汇总表。分母为零时显示「—」。",
        "",
        "任务控制器只读公开观测。除第一组使用八邻域 A* 外，其他组均用 Theta*。语义贪心按预估单位时间收益选目标。"
        "两步滚动时域 MPC 对抓取成功、落空和缠绕分别估算下一次决策价值，并按观察结果比较先复查和直接抓取。"
        "规则使用启发式概率。三组 PPO 训练预算、动作打分网络和初始化相同，只有主动感知组可额外付费复查。"
        "评测用仿真动力学。MuJoCo 回放验证独立于批量统计。",
        "",
    ]
    for j, b in enumerate(config["budgets"]):
        lines.extend(
            [
                f"## {b['seconds']:g} 秒与 {b['energy']:g} 单位电量",
                "",
                "| 方法 | 件 / 100 电量 ↑ | 件 / 局 ↑ | 缠绕率 % ↓ | 到达率 % ↑ | 缠绕 / 抓取 | 到达 / 发起 | 复查 / 局 | 回到基地 % |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in groups:
            if (r["time_limit"], r["energy_limit"]) != (b["seconds"], b["energy"]):
                continue
            values = " | ".join(fmt(r[k]) for k in KPI)
            lines.append(
                f"| {LABELS[r['method']]} | {values} | {r['tangles']} / {r['attempts']} | {r['arrivals']} / {r['legs']} | {r['scans_per_mission']:.2f} | {r['home_pct']:.1f} |"
            )
        lines.append("")
        if not j:
            lines.extend(
                [
                    "末四行用于解释模型行为。初始化模型含距离、抓取侧与动作类型的可训练偏好。禁用复查保留已训练参数。"
                    "关闭提前量仅取消末段对下降和抓取期间漂移的预测。静止对照保留同一组初始物品。",
                    "",
                    "### 主动感知减去对照组的差值",
                    "",
                    "括号内为整局配对重采样 3000 次的 95% 区间。比例指标的差值为百分点。只反映所测布局的波动，未纳入模型训练或仿真假设的不确定性。",
                    "",
                    "| 对照 | 件 / 100 电量 | 件 / 局 | 缠绕率 | 到达率 |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for control in ("passive", "mpc", "init", "no_scan"):
                cells = [
                    f"{fmt(d['delta'])} ({fmt(d['lower'])}, {fmt(d['upper'])})"
                    for d in deltas
                    if d["reference"] == control
                ]
                lines.append("| " + LABELS[control] + " | " + " | ".join(cells) + " |")
            lines.append("")
    if replicas:
        lines.extend(
            [
                "## 训练种子复验",
                "",
                "在主预算下保持测试布局不变，每个训练种子独立选取验证回报最高的更新后权重。",
                "",
                "| 训练种子 | 策略 | 件 / 100 电量 | 件 / 局 | 缠绕率 % | 到达率 % | 复查 / 局 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in replicas:
            lines.append(
                "| "
                + str(r["train_seed"])
                + " | "
                + LABELS[r["method"]]
                + " | "
                + " | ".join(fmt(r[k]) for k in (*KPI, "scans_per_mission"))
                + " |"
            )
        lines.append("")
    lines.extend(
        ["[逐局记录](episodes.csv) · [汇总](summary.csv) · [配对差值](paired.csv) · [配置](config.json)", ""]
    )
    return "\n".join(lines)


def run(args):
    root = args.models
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(
        episodes=args.episodes,
        seed=args.seed,
        budgets=list(map(asdict, BUDGETS)),
        weights=asdict(RewardWeights()),
        models=str(root),
        replicas=args.replicas,
        actions=["action_index", "event", "executed_side", "seconds", "energy"],
    )
    updates = {}

    def training_seed(folder, method):
        ckpt = torch.load(folder / method / "best.pt", weights_only=True, map_location="cpu")
        updates[f"{method}-{ckpt['seed']}"] = ckpt["update"]
        return ckpt["seed"]

    jobs = []
    for b in BUDGETS:
        for m in MAIN + CHECKS if b == PRIMARY else MAIN:
            variant = m if m in VARIANTS else "active"
            run = training_seed(root, variant) if m in VARIANTS or m in CHECKS else ""
            jobs.append((m, root, b, args.seed, args.episodes, run))
    cut = len(jobs)
    for k in args.replicas:
        folder = root / "replicas" / str(k)
        for name in (m for m in MAIN if m in VARIANTS):
            if training_seed(folder, name) != k:
                raise ValueError("Training seed mismatch")
            jobs.append((name, folder, PRIMARY, args.seed, args.episodes, k))
    config["selected_updates"] = updates
    groups, episodes, replicas, repeat_trials = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (rows, result) in enumerate(pool.map(group, jobs)):
            if i < cut:
                episodes.extend(rows)
                groups.append(result)
            else:
                repeat_trials.extend(rows)
            if args.replicas and result["method"] in VARIANTS and jobs[i][2] == PRIMARY:
                replicas.append(result)
            print(
                f"{i + 1}/{len(jobs)} {result['method']} " + " ".join(fmt(result[k]) for k in KPI), flush=True
            )
    primary = [
        r for r in episodes if (r["time_limit"], r["energy_limit"]) == (PRIMARY.seconds, PRIMARY.energy)
    ]
    deltas = paired(primary)
    for name, rows in (
        ("episodes", episodes),
        ("summary", groups),
        ("paired", deltas),
        ("replicas", replicas),
        ("replica_episodes", repeat_trials),
    ):
        if rows:
            write_csv(args.out / f"{name}.csv", rows)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(report(groups, config, replicas, deltas), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("runs/active"))
    p.add_argument("--out", type=Path, default=Path("runs/active/comparison"))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=40000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--replicas", type=int, nargs="*", default=[])
    args = p.parse_args()
    if min(args.episodes, args.workers) < 1:
        p.error("Choose positive episode and worker counts")
    run(args)


if __name__ == "__main__":
    main()
