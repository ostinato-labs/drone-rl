"""Render 16:9 presentation graphics from saved, paired active mission results."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path

from ..budget_charts import HEADS, INK, KPI, LIGHT, MUTED, TEAL, UNITS, configure, plt, rule, save, title
from matplotlib.patches import Rectangle

METHODS = {
    "nearest_astar": "最近优先 + A*",
    "nearest_theta": "最近优先 + Theta*",
    "greedy": "语义加权贪心",
    "mpc": "滚动时域规划 MPC",
    "blind": "无语义 PPO",
    "passive": "被动感知 PPO",
    "active": "主动感知 PPO",
}
CONTROLS = {
    "active": "主动感知 PPO",
    "no_scan": "禁用主动复查",
    "no_lead": "关闭提前拦截",
    "static": "改为静水环境",
    "passive": "被动感知 PPO",
    "init": "未训练的初始策略",
}


def value(row, key):
    cell = row.get(key, "")
    if not cell:
        return None
    x = float(cell)
    return x if isfinite(x) else None


def format_value(x, percent=False):
    return "—" if x is None else f"{x:.2f}" + ("%" if percent else "")


def caption(config):
    b = config["budgets"][0]
    return (
        f"时间上限  {b['seconds']:g} 秒     /     初始电量  {b['energy']:g} 单位"
        f"     /     每组 {config['episodes']} 局，使用相同的河道布局与抓取抽样"
    )


def rows_for(records, b, labels):
    return [records.get((b["seconds"], b["energy"], k), {}) for k in labels]


def comparison(folder, config, records, *, budgets=False):
    fig = plt.figure(figsize=(16, 9))
    if budgets:
        title(
            fig,
            "不同预算下的限时回收量",
            f"每组 {config['episodes']} 局     /     单位为件 / 局     /     仅计成功投放的物品",
        )
        headings = [(f"{b['seconds']:g} 秒", f"初始电量 {b['energy']:g} 单位") for b in config["budgets"]]
        columns = [
            [value(r, "delivered_per_mission") for r in rows_for(records, b, METHODS)]
            for b in config["budgets"]
        ]
    else:
        title(fig, "动态河道打捞的四项指标", caption(config))
        headings = [(h + (" ↓" if k == 2 else " ↑"), u) for k, (h, u) in enumerate(zip(HEADS, UNITS))]
        rows = rows_for(records, config["budgets"][0], METHODS)
        columns = [[value(r, key) for r in rows] for key in KPI]
    rule(fig, 0.826)
    fig.text(0.04, 0.755, "决策方法", fontsize=15, weight="semibold")
    rule(fig, 0.695)
    y = [0.648 - 0.073 * i for i in range(len(METHODS))]
    fig.add_artist(
        Rectangle(
            (0.035, y[-1] - 0.035),
            0.93,
            0.07,
            transform=fig.transFigure,
            facecolor="#E8F5F2",
            edgecolor="none",
            zorder=-1,
        )
    )
    rule(fig, (y[3] + y[4]) / 2)
    for yy, (method, name) in zip(y, METHODS.items()):
        main = method == "active"
        fig.text(
            0.04,
            yy,
            name,
            fontsize=14.6,
            va="center",
            color=TEAL if main else INK,
            weight="semibold" if main else "normal",
        )
    step = 0.724 / len(columns)
    common_max = max([x for values in columns for x in values if x is not None] + [1])
    for k, ((heading, unit), values) in enumerate(zip(headings, columns)):
        left = 0.246 + step * k
        fig.text(left, 0.761, heading, fontsize=15, weight="semibold")
        fig.text(left, 0.722, unit, fontsize=11.7, color=MUTED)
        scale = common_max if budgets else max([x for x in values if x is not None] + [1])
        if not budgets and k == 3:
            scale = 100
        for yy, method, v in zip(y, METHODS, values):
            main = method == "active"
            if v is not None:
                fig.add_artist(
                    Rectangle(
                        (left, yy - 0.014),
                        0.49 * step * v / scale,
                        0.028,
                        transform=fig.transFigure,
                        facecolor=TEAL if main else LIGHT,
                        edgecolor="none",
                    )
                )
            fig.text(
                left + step * 0.885,
                yy,
                format_value(v, not budgets and k >= 2),
                fontsize=14.4,
                va="center",
                ha="right",
                weight="semibold" if main else "normal",
                color=TEAL if main else INK,
            )
    rule(fig, 0.157)
    notes = (
        (
            "所有列使用同一长度比例，绿色表示主动感知 PPO。",
            "各列分别设定时间与电量上限，先耗尽任一预算即停止任务。",
        )
        if budgets
        else (
            "各列从零开始独立缩放。绿色标出主动感知 PPO，箭头指向更优的指标方向。",
            "只计完成返航投放的物品。路径统计包含中断和返航航段。能耗与抓取结果来自单无人机仿真。",
        )
    )
    for yy, note in zip((0.1, 0.052), notes):
        fig.text(0.04, yy, note, fontsize=12.3, color=MUTED)
    save(fig, folder, "budget_comparison" if budgets else "four_metrics")


def ablations(folder, config, records):
    fig = plt.figure(figsize=(16, 9))
    title(fig, "主动感知与拦截策略的对照实验", caption(config))
    rule(fig, 0.826)
    fig.text(0.04, 0.756, "试验条件", fontsize=15, weight="semibold")
    metrics = [
        ("复查次数", "次 / 局", "scans_per_mission"),
        ("发现目标", "个 / 局", "discovered_per_mission"),
        ("单位能耗回收量", "件 / 100 电量", "per_100"),
        ("限时回收量", "件 / 局", "delivered_per_mission"),
        ("抓取缠绕率", "缠绕 / 抓取", "tangle_pct"),
        ("路径到达率", "到达 / 发起", "arrival_pct"),
    ]
    x = (0.288, 0.396, 0.548, 0.680, 0.810, 0.948)
    for xx, (heading, unit, _) in zip(x, metrics):
        fig.text(xx, 0.762, heading, ha="right", fontsize=14, weight="semibold")
        fig.text(xx, 0.722, unit, ha="right", fontsize=11.7, color=MUTED)
    rule(fig, 0.694)
    rows = rows_for(records, config["budgets"][0], CONTROLS)
    fig.add_artist(
        Rectangle(
            (0.035, 0.611), 0.93, 0.08, transform=fig.transFigure, facecolor="#E8F5F2", edgecolor="none"
        )
    )
    for i, (row, label) in enumerate(zip(rows, CONTROLS.values())):
        y = 0.651 - i * 0.081
        if i == 4:
            rule(fig, y + 0.0405)
        style = dict(
            va="center",
            fontsize=14.6,
            color=TEAL if i == 0 else INK,
            weight="semibold" if i == 0 else "normal",
        )
        fig.text(0.04, y, label, **style)
        for xx, (_, _, key) in zip(x, metrics):
            fig.text(xx, y, format_value(value(row, key), key.endswith("_pct")), ha="right", **style)
    rule(fig, 0.199)
    for yy, note in zip(
        (0.144, 0.099, 0.054),
        (
            "前四行使用同一组主动感知 PPO 权重，每个对照单独改变一项设置。静水组改变的是环境条件。",
            "被动感知 PPO 单独训练。初始策略保留训练前的动作偏好，用于衡量后续策略更新带来的变化。",
            "复查次数统计主动抵近观察操作，发现目标按每局累计识别的不同物品计数。缺少有效分母时显示「—」。",
        ),
    ):
        fig.text(0.04, yy, note, fontsize=12, color=MUTED)
    save(fig, folder, "ablations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("runs/active/comparison"))
    folder = parser.parse_args().dir
    config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        records = {
            (float(row["time_limit"]), float(row["energy_limit"]), row["method"]): row
            for row in csv.DictReader(f)
        }
    configure()
    comparison(folder, config, records)
    ablations(folder, config, records)
    if len(config["budgets"]) > 1:
        comparison(folder, config, records, budgets=True)


if __name__ == "__main__":
    main()
