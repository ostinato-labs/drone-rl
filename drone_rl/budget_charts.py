"""Create Chinese 16:9 figures from budget_compare CSV files. No re-simulation."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .budget_compare import KPI, TASK_NAMES, ROUTE_NAMES
from .route_benchmark import LABELS

INK, MUTED, RULE = "#132E44", "#485F70", "#D8E3E9"
TEAL, BLUE, LIGHT, AMBER = "#057E72", "#456F9E", "#8299AE", "#C96920"
HEADS = ["单位能耗回收量", "限时回收量", "抓取缠绕率", "路径到达率"]
UNITS = ["件 / 100 单位电量", "件 / 局", "缠绕次数 / 抓取次数", "到达航段 / 发起航段"]


def configure():
    for name in ("PingFang SC", "Heiti SC", "Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Zen Hei"):
        if any(f.name == name for f in fm.fontManager.ttflist):
            matplotlib.rcParams.update(
                {
                    "font.family": [name],
                    "text.color": INK,
                    "svg.fonttype": "path",
                    "axes.unicode_minus": False,
                }
            )
            return
    raise RuntimeError("Install Noto Sans CJK SC or another supported Chinese font")


def title(fig, heading, note):
    fig.text(0.039, 0.916, heading, fontsize=24, weight="semibold")
    fig.text(0.04, 0.864, note, fontsize=13, color=MUTED)


def rule(fig, y, linewidth=1):
    fig.add_artist(Line2D([0.04, 0.96], [y, y], transform=fig.transFigure, color=RULE, lw=linewidth))


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=150, facecolor="white")
    fig.savefig(folder / f"{name}.svg", facecolor="white")
    plt.close(fig)


def figure_table(folder, rows, config):
    routes = config.get("comparison") == "waypoints"
    t, b = rows[0]["time_limit"], rows[0]["energy_limit"]
    fig = plt.figure(figsize=(16, 9))
    title(
        fig,
        "同一打捞策略下的航点规划对比" if routes else "城市河道打捞的四项指标",
        f"任务上限  {t:g} 秒     /     起始电量  {b:g} 单位     /     每种方法  {config['episodes']} 局，同一批布局与抓取抽样",
    )
    rule(fig, 0.827)
    x0, width = 0.27, 0.177
    headings = [(0.04, "航点规划器")] if routes else [(0.04, "任务决策"), (0.176, "航段规划")]
    for x, name in headings:
        fig.text(x, 0.757, name, fontsize=14, weight="semibold")
    for k, head in enumerate(HEADS):
        x = x0 + width * k
        fig.text(x, 0.765, head + (" ↓" if k == 2 else " ↑"), fontsize=15, weight="semibold")
        fig.text(x, 0.722, UNITS[k], fontsize=11, color=MUTED)
    rule(fig, 0.694)
    ys = np.linspace(0.651, 0.197, len(rows))
    for i, (y, r) in enumerate(zip(ys, rows)):
        if i == 4 if routes else i and (r["planner"] == "ppo" and rows[i - 1]["planner"] != "ppo" or i == 3):
            rule(fig, (ys[i - 1] + y) / 2)
        emphasis = r["planner"] == "ppo" if routes else r["task"] == "semantic"
        labels = (
            [(0.04, LABELS[r["planner"]])]
            if routes
            else [(0.04, TASK_NAMES[r["task"]]), (0.176, ROUTE_NAMES[r["planner"]])]
        )
        for x, name in labels:
            fig.text(
                x,
                y,
                name,
                fontsize=13.4,
                color=TEAL if emphasis else INK,
                va="center",
                weight="semibold" if emphasis else "normal",
            )
    for k, metric in enumerate(KPI):
        vals = [r[metric] for r in rows]
        maxval = 100 if k == 3 else max([v for v in vals if np.isfinite(v)] + [1])
        x = x0 + width * k
        ax = fig.add_axes([x, ys[-1] - 0.028, 0.09, ys[0] - ys[-1] + 0.056])
        ax.set_ylim(ys[-1] - 0.028, ys[0] + 0.028)
        ax.set_xlim(0, maxval)
        ax.set_axis_off()
        ax.patch.set_visible(False)
        for y, val, r in zip(ys, vals, rows):
            semantic = r["planner"] == "ppo" if routes else r["task"] == "semantic"
            color = TEAL if semantic else LIGHT
            if np.isfinite(val):
                ax.barh(y, val, height=0.029 if routes else 0.021, color=color)
            value = (f"{val:.2f}" + ("%" if k >= 2 else "")) if np.isfinite(val) else "—"
            fig.text(
                x + 0.158,
                y,
                value,
                va="center",
                ha="right",
                fontsize=13.4,
                color=TEAL if semantic else INK,
                weight="semibold" if semantic else "normal",
            )
    rule(fig, 0.150)
    fig.text(
        0.04,
        0.096,
        "所有组共享六字段任务 PPO。分隔线下为航点去语义对照和重训前的航点模型。"
        if routes
        else "绿色标出本次训练的六字段任务 PPO。上箭头表示越高越好，下箭头表示越低越好。",
        fontsize=12,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.048,
        "只计返航投放成功的物品。路径统计包含返航和中断航段。电量与抓取结果来自单无人机仿真。",
        fontsize=11.6,
        color=MUTED,
    )
    save(fig, folder, "four_metrics")


def sweeps(folder, rows, config):
    routes = config.get("comparison") == "waypoints"
    series = (
        [
            ("semantic", "astar8", "A*", BLUE, "s"),
            ("semantic", "dijkstra8", "Dijkstra", "#8768aa", "D"),
            ("semantic", "theta", "Theta*", AMBER, "^"),
            ("semantic", "ppo", "六字段航点 PPO", TEAL, "o"),
        ]
        if routes
        else [
            ("blind", "theta", "无语义 PPO + Theta*", BLUE, "s"),
            ("rule", "theta", "单字段规则 + Theta*", AMBER, "^"),
            ("semantic", "theta", "六字段 PPO + Theta*", TEAL, "o"),
        ]
    )
    fig = plt.figure(figsize=(16, 9))
    title(
        fig,
        "时间与电量如何影响打捞表现",
        f"任务 PPO 固定，每组 {config['episodes']} 个配对布局。上排仅改变时间上限，下排仅改变初始电量。"
        if routes
        else f"固定 Theta* 规划航段，每个预算下测试 {config['episodes']} 组相同的城市河道布局。每次只改变一项资源上限。",
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, ms=7, lw=2.4, label=label) for _, _, label, c, m in series
        ],
        loc="upper left",
        bbox_to_anchor=(0.033, 0.833),
        ncol=len(series),
        frameon=False,
        fontsize=13,
        borderaxespad=0,
        columnspacing=2.6,
    )
    rule(fig, 0.764)
    for k, metric in enumerate(KPI):
        x = 0.085 + 0.227 * k
        fig.text(x, 0.711, HEADS[k] + (" ↓" if k == 2 else " ↑"), fontsize=14, weight="semibold")
        for j in (0, 1):
            ax = fig.add_axes([x, 0.445 - 0.343 * j, 0.18, 0.215])
            for task, planner, _, color, marker in series:
                points = sorted(
                    (r["time_limit" if not j else "energy_limit"], r[metric])
                    for r in rows
                    if r["task"] == task
                    and r["planner"] == planner
                    and (r["energy_limit"] == 100 if not j else r["time_limit"] == 300)
                )
                xx, yy = zip(*points)
                ax.plot(xx, yy, lw=2.15, marker=marker, ms=6, mec=color, mfc="white", mew=1.8, color=color)
            ax.set_xticks(xx)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=RULE, lw=0.85)
            ax.tick_params(length=0, pad=6, labelsize=10.7, labelcolor=MUTED)
            ax.set_xlabel("时间上限 / 秒" if not j else "初始电量 / 单位", color=MUTED, fontsize=11)
            if k >= 2:
                ax.yaxis.set_major_formatter("{x:g}%")
            if k == 3:
                ax.set_ylim(min(95, ax.get_ylim()[0]), 100.45)
            elif k in (1, 2):
                ax.set_ylim(bottom=0)
    fig.text(0.025, 0.55, "电量固定为 100", rotation=90, ha="center", va="center", fontsize=12, color=INK)
    fig.text(0.025, 0.208, "时间固定为 300 秒", rotation=90, ha="center", va="center", fontsize=12, color=INK)
    save(fig, folder, "budget_sweeps")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("runs/budget/comparison"))
    args = p.parse_args()
    configure()
    config = json.loads((args.dir / "config.json").read_text(encoding="utf-8"))
    with (args.dir / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in (*KPI, "time_limit", "energy_limit"):
            row[k] = float(row[k]) if row[k] else np.nan
    main_budget = config["budgets"][0]
    primary = [
        r
        for r in rows
        if (r["time_limit"], r["energy_limit"]) == (main_budget["seconds"], main_budget["energy"])
    ]
    figure_table(args.dir, primary, config)
    if len(config["budgets"]) > 1:
        sweeps(args.dir, rows, config)


if __name__ == "__main__":
    main()
