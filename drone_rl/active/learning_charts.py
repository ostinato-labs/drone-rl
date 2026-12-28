"""Plot initial versus learned behavior directly from paired experiment logs."""

import csv

import numpy as np

from ..budget_charts import (
    AMBER,
    BLUE,
    HEADS,
    INK,
    MUTED,
    RULE,
    TEAL,
    UNITS,
    configure,
    plt,
    rule,
    save,
    title,
)
from .benchmark import KPI
from .learning import LABELS, ROOT, SEEDS, legacy_folder

OUT = ROOT / "neutral/comparison"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def results():
    rows = {r["method"]: r for r in read(OUT / "summary.csv")}
    n = int(rows["active"]["episodes"]) // len(SEEDS)
    fig = plt.figure(figsize=(16, 9))
    title(
        fig,
        "手工初始偏好对无人机打捞的影响",
        f"每局 120 秒、40 单位模拟电量      /      {n} 个相同布局 × {len(SEEDS)} 个训练种子      /      各组共用 Theta* 航段规划与合法动作掩码",
    )
    rule(fig, 0.82)
    x = [0.285, 0.446, 0.603, 0.761, 0.904]
    fig.text(0.04, 0.743, "任务策略", size=15, weight="semibold")
    headings = [*HEADS, "复查次数"]
    for i, (pos, head, unit) in enumerate(zip(x, headings, [*UNITS, "次 / 局"])):
        fig.text(
            pos,
            0.755,
            head + (" ↑" if i in (0, 1, 3) else " ↓" if i == 2 else ""),
            size=14,
            ha="center",
            weight="semibold",
        )
        fig.text(pos, 0.712, unit, color=MUTED, size=11, ha="center")
    rule(fig, 0.684)
    methods = (
        "prior_only",
        "prior_init",
        "prior_best",
        "initial",
        "active",
        "uniform",
        "uniform_best",
        "active_blind",
        "passive",
    )
    for i, method in enumerate(methods):
        row = rows[method]
        y = 0.651 - 0.062 * i
        if i in (3, 5, 7):
            rule(fig, y + 0.031)
        color = {"active": TEAL, "prior_best": BLUE, "uniform_best": AMBER}.get(method, INK)
        weight = "semibold" if color != INK else "normal"
        fig.text(0.04, y, LABELS[method], color=color, size=14, va="center", weight=weight)
        for pos, k in zip(x, (*KPI, "scans_per_mission")):
            value = f"{float(row[k]):.2f}" + ("%" if k.endswith("_pct") else "") if row[k] else "—"
            fig.text(pos, y, value, ha="center", va="center", size=15, color=color, weight=weight)
    rule(fig, 0.122)
    fig.text(
        0.04,
        0.065,
        "旧版含手工打分。随机打分组只清零手工权重，等概率组同时清零输出层。后两行为随机打分起步的独立重训对照。",
        size=12,
        color=MUTED,
    )
    save(fig, OUT, "comparison")


def curves():
    fig = plt.figure(figsize=(16, 9))
    title(
        fig,
        "训练过程中，回收量和复查次数如何变化",
        "同一组 16 个验证布局      /      实线为 3 个训练种子的均值，色带为最小值至最大值      /      每 4 轮评测一次",
    )
    rule(fig, 0.82)
    for i, (key, head) in enumerate(
        [("delivered_per_mission", "每局回收量（件）"), ("scans", "每局复查次数（次）")]
    ):
        ax = fig.add_axes([0.075 + 0.48 * i, 0.217, 0.389, 0.46])
        fig.text(0.075 + 0.48 * i, 0.719, head, size=16, weight="semibold")
        for family, label, color in (
            ("", "旧版初始偏好", BLUE),
            ("neutral", "随机打分", TEAL),
            ("uniform", "等概率起步", AMBER),
        ):
            folders = [
                legacy_folder(ROOT, seed) if not family else ROOT / family / str(seed) / "active"
                for seed in SEEDS
            ]
            logs = [read(path / "metrics.csv") for path in folders]
            updates = [int(r["update"]) for r in logs[0]]
            y = np.asarray([[float(r[key]) for r in rows] for rows in logs])
            ax.fill_between(updates, y.min(0), y.max(0), color=color, alpha=0.13, linewidth=0)
            ax.plot(updates, y.mean(0), color=color, label=label, linewidth=2.6, marker="o", ms=4)
        ax.set_xticks(np.arange(0, 65, 8))
        ax.set_xlim(-1, 65)
        ax.set_ylim(bottom=-0.03)
        ax.set_xlabel("PPO 更新轮次", fontsize=12, color=MUTED, labelpad=8)
        ax.tick_params(length=0, labelsize=12, colors=MUTED, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=RULE)
        ax.set_axisbelow(True)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=14,
        bbox_to_anchor=(0.5, 0.03),
    )
    save(fig, OUT, "training")


def behavior():
    summary = {r["method"]: r for r in read(OUT / "summary.csv")}
    probes = read(OUT / "directions.csv")
    fig = plt.figure(figsize=(16, 9))
    title(
        fig,
        "PPO 学会了按语义选目标和方向，实际很少先复查",
        "前三列用同一批模拟复查观测比较动作选择，最后一列统计无人机自主执行任务时的决策。",
    )
    rule(fig, 0.82)
    methods = ("prior_init", "prior_best", "initial", "active", "uniform_best")
    colors = (BLUE, BLUE, MUTED, TEAL, AMBER)
    rows = []
    for method in methods:
        sample = [r for r in probes if r["method"] == method]
        n = sum(int(r["cases"]) for r in sample)
        vals = [sum(int(r[k]) for r in sample) / n for k in ("matches", "clear_chosen", "other_chosen")]
        trial = summary[method]
        rows.append(vals + [int(trial["reviewed"]) / int(trial["recoveries"])])
    for i, method in enumerate(methods):
        fig.text(
            0.04,
            0.599 - 0.092 * i,
            LABELS[method],
            va="center",
            fontsize=14,
            color=colors[i],
            weight="semibold",
        )
    for j, (heading, subtitle) in enumerate(
        (
            ("选中外露侧", "仅比较同一目标四侧"),
            ("选中清晰模板", "全动作中选择该目标"),
            ("选中较差模板", "同类，替换语义模板"),
            ("抓取前已复查", "占实际抓取决策的比例"),
        )
    ):
        left = 0.23 + j * 0.19
        fig.text(left, 0.747, heading, fontsize=15, weight="semibold")
        fig.text(left, 0.702, subtitle, fontsize=11, color=MUTED)
        ax = fig.add_axes([left, 0.185, 0.164, 0.46])
        ax.set(xlim=(0, 1.55), ylim=(4.5, -0.5))
        ax.axis("off")
        for i, row in enumerate(rows):
            ax.barh(i, 1, 0.34, color="#EAF0F4")
            ax.barh(i, row[j], 0.34, color=colors[i])
            ax.text(1.54, i, f"{row[j]:.1%}", ha="right", va="center", fontsize=13, color=colors[i])
    rule(fig, 0.158)
    fig.text(
        0.04,
        0.1,
        "方向测试轮换四个外露侧。同类测试保持位置与类别不变，切换两套原有语义模板。两列选中率来自独立测试，无需相加。",
        fontsize=12,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.054,
        "抓取前已复查表示此前成功复查过该目标，包含之后未接触到物品的抓取决策。",
        fontsize=12,
        color=MUTED,
    )
    save(fig, OUT, "behavior")


if __name__ == "__main__":
    configure()
    curves()
    results()
    behavior()
