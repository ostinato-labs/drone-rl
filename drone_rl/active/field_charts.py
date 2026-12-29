"""Two presentation figures from the saved mission table, with no manual score entries."""

import argparse
import csv
import subprocess
from pathlib import Path

from matplotlib.patches import Rectangle

from ..budget_charts import INK, MUTED, TEAL, configure, plt, rule, save
from .field_trial import KPI, ORDER, OUTPUT

SCALES = (6, 2, 25, 100)
LABELS = dict(
    ORDER,
    active_blind="抓取前复查，无语义",
    flat="未分组，自主复查",
    grouped="分组，自主复查",
    initial="任务策略未训练",
)
HEADERS = ("单位电量回收量", "限时回收量", "抓取缠绕率", "航段到达率")
NOTES = ("件 / 100 单位电量", "件 / 局", "缠绕次数 / 抓取次数", "到达航段 / 发起航段")


def render(folder, data, control):
    keys = ("initial", "flat", "grouped", "active_blind", "ppo") if control else tuple(ORDER)
    title = "六字段与抓取前复查的作用" if control else "相同任务策略下的四种航线规划方法"
    label = "任务策略" if control else "航线规划"
    fig = plt.figure(figsize=(16, 9))

    def text(x, y, string, size, color=INK, bold=False, align="left"):
        fig.text(
            x,
            y,
            string,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="semibold" if bold else "normal",
        )

    def bar(x, y, w, h, c):
        fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure, facecolor=c, edgecolor="none"))

    text(0.046, 0.905, title, 29, bold=True)
    text(
        0.047,
        0.834,
        "城市河道仿真     /     100 个布局 × 3 个训练种子     /     每局 120 秒、40 单位电量     /     原有 12 条模拟语义记录",
        15,
        MUTED,
    )
    xs = (0.34, 0.523, 0.703, 0.882)
    text(0.047, 0.724, label, 17, bold=True)
    for x, h, n in zip(xs, HEADERS, NOTES):
        text(x, 0.737, h, 17, bold=True, align="center")
        text(x, 0.691, n, 13, MUTED, align="center")
    rule(fig, 0.65)
    step = 0.444 / len(keys)
    for i, name in enumerate(keys):
        y = 0.65 - step * (i + 0.5)
        focus = name == "ppo"
        if focus:
            bar(0.04, y - step * 0.47, 0.92, step * 0.94, "#edf7f5")
        title = "抓取前复查，六字段" if focus and control else LABELS[name]
        text(0.047, y, title, 17 if control else 21, TEAL if focus else INK, focus)
        for j, (x, k) in enumerate(zip(xs, KPI)):
            value = data[name][k]
            string = f"{value:.2f}" + ("%" if j > 1 else "")
            text(x, y + 0.009, string, 19, TEAL if focus else INK, focus, "center")
            bar(x - 0.054, y - 0.029, 0.108, 0.005, "#d9e3e9")
            bar(
                x - 0.054,
                y - 0.029,
                0.108 * value / max(SCALES[j], *(data[key][k] for key in keys)),
                0.005,
                TEAL if focus else "#829db0",
            )
    rule(fig, 0.20)
    ppo = data["ppo"]
    if control:
        other = data["active_blind"]
        main = f"同样执行抓取前复查，使用六字段后每局多回收 {ppo['delivered_per_mission'] - other['delivered_per_mission']:.2f} 件，缠绕率下降 {other['tangle_pct'] - ppo['tangle_pct']:.2f} 个百分点。"
        foot = (
            "各组共用城市航点网络。屏蔽组在两个层级关闭语义输入并重新训练任务策略。复查仅在预算允许时执行。"
        )
    else:
        other = data["theta"]
        main = f"PPO 与 Theta* 的回收量最接近，平均每局相差 {abs(ppo['delivered_per_mission'] - other['delivered_per_mission']):.2f} 件。"
        foot = "四组共用六字段任务策略和抓取前复查规则。前两列越高越好，缠绕率越低越好。到达率只统计已发起的航段。"
    text(0.047, 0.134, main, 18, TEAL, True)
    text(0.047, 0.067, foot, 14, MUTED)
    save(fig, folder, "ablation" if control else "planners")


def presentation(folder):
    """Append the two result frames to the uncut urban replay at 1080p."""
    sources = ["-i", str(folder / "urban/four.mp4")]
    for name, seconds in (("planners", 6), ("ablation", 8)):
        sources.extend(
            ["-loop", "1", "-framerate", "30", "-t", str(seconds), "-i", str(folder / (name + ".png"))]
        )
    filters = "".join(
        f"[{i}:v]scale=1920:1080:flags=lanczos,setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v{i}];"
        for i in range(3)
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            *sources,
            "-filter_complex",
            filters + "[v0][v1][v2]concat=n=3:v=1:a=0[full]",
            "-map",
            "[full]",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(folder / "presentation.mp4"),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument(
        "--presentation", action="store_true", help="Also append both figures to urban/four.mp4"
    )
    args = parser.parse_args()
    out = args.out
    configure()
    with (out / "metrics.csv").open(encoding="utf-8-sig") as file:
        data = {r["method"]: {k: float(r[k]) for k in KPI} for r in csv.DictReader(file)}
    for control in (False, True):
        render(out, data, control)
    if args.presentation:
        presentation(out)


if __name__ == "__main__":
    main()
