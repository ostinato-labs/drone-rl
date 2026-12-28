"""Chinese labels for the 16:9 route exports. All paths are rendered by MuJoCo."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mj_routes import DIRECT, FLOWN, GRID, PLANNED, length
from .navigation import metres
from .planning import HOME

PLANNER_LABELS = {
    "theta": "Theta*",
    "ppo": "PPO 航点规划",
    "astar4": "A*（四邻域）",
    "astar8": "A*（八邻域）",
    "dijkstra8": "Dijkstra（八邻域）",
    "shortcut": "A*（四邻域简化）",
}

NAMES = {
    "home": "回收点",
    "bottle": "塑料瓶",
    "foam": "泡沫块",
    "cap": "瓶盖",
    "polythene": "塑料袋",
    "shoe": "鞋子",
    "wrapper": "包装纸",
    "end": "航段终点",
}


@lru_cache
def font(size):
    for path in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise RuntimeError("Install a Chinese font for route exports (e.g. fonts-noto-cjk).")


def caption(rgb, flight, leg, t, phase, camera):
    """Add a legend and endpoint labels in the fixed 1920 x 1080 orthographic export."""
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    target = NAMES[leg.category]
    planner = PLANNER_LABELS[flight.planner]
    grid_name = {"theta": "Theta*", "ppo": "PPO", "dijkstra8": "Dijkstra"}.get(flight.planner, "A*")
    guide_label = f"{grid_name} 航点" if flight.planner in ("ppo", "theta") else f"{grid_name} 网格路径"
    if phase == "direct":
        title = "直线返航路径受阻" if leg.category == "home" else f"飞往{target}的直线路径受阻"
    elif phase == "grid":
        title = {"ppo": "PPO 逐步选择可见航点", "theta": "Theta* 搜索时检查跨节点直飞"}.get(
            flight.planner, f"{grid_name} 沿可通行网格规划路径"
        )
    elif phase == "plan":
        savings = 1 - length(leg.path) / length(leg.grid)
        title = (
            f"合并可直飞的航段后，路径比 A* 网格路径短 {savings:.1%}"
            if flight.planner == "shortcut" and savings > 0.001
            else f"{planner} 规划航线，ORCA 调整速度"
        )
    elif t >= leg.end:
        title = f"无人机抵达{target}上方" if leg.category != "end" else "本航段结束"
    else:
        title = "无人机沿规划航线避障" if leg.blocked else "无人机沿规划航线飞行"
    # Leave the checkerboard full bleed. The overhead map has a dedicated caption area.
    lab = flight.scene in ("lab", "urban")
    style = dict(stroke_width=3, stroke_fill="#0c2037") if lab else {}
    if not lab:
        draw.rectangle((0, 0, w, 105), fill="#092731")
    draw.text((62, 58), title, font=font(44), fill="white", anchor="lm", **style)
    clock = f"本段 {min(t, leg.end) - leg.start:.2f} s" if phase == "flight" else "路径规划"
    draw.text((w - 62, 51), f"MuJoCo 仿真    {clock}", font=font(33), fill="#ecf7ff", anchor="rm", **style)

    # Project each beacon with the same frustum as MuJoCo.
    scale = h / (camera.frustum_top - camera.frustum_bottom)
    start = "回收点" if np.allclose(leg.path[0], metres(HOME)) else "起点"
    goal = target if leg.category in ("home", "end") else f"目标  {target}"
    for pt, label in [(leg.path[0], start), (leg.path[-1], goal)]:
        delta = np.r_[pt, 8.0 if lab else 0.0] - camera.pos
        pixels = scale if camera.orthographic else scale * camera.frustum_near / (delta @ camera.forward)
        x = w / 2 + pixels * (delta @ np.cross(camera.forward, camera.up))
        y = h / 2 - pixels * (delta @ camera.up)
        draw.text(
            (np.clip(x, 155, w - 155), y - (135 if lab else 82) if y > 230 else y + 82),
            label,
            font=font(34),
            fill="white",
            anchor="mm",
            stroke_width=3,
            stroke_fill="#082b3a",
        )

    keys = []
    if leg.blocked:
        keys.append((DIRECT, "受阻直线", leg.direct, 14))
    if phase in ("grid", "plan") and len(leg.grid):
        keys.append((GRID, guide_label, length(leg.grid), 0))
    if phase in ("plan", "flight"):
        keys.append((PLANNED, "规划全长", length(leg.path), 28))
    if phase == "flight":
        a, b = round(leg.start / flight.dt), round(min(t, leg.end) / flight.dt)
        keys.append((FLOWN, "仿真已飞", length(flight.states[a : b + 1, :2]), 0))

    if not lab:
        draw.rectangle((0, h - 112, w, h), fill="#092731")
    for i, (color, label, value, dash) in enumerate(keys):
        x = round(w * (i + 0.5) / len(keys)) - 234
        y = h - 57
        for offset in range(0, 116 - (dash or 115), dash * 3 // 2 if dash else 115):
            draw.line((x + offset, y, x + min(offset + (dash or 115), 115), y), fill=color, width=10)
        draw.text((x + 142, y), f"{label}  {value:.2f} m", font=font(34), fill="white", anchor="lm", **style)
    return np.asarray(image)


def budget_caption(rgb, flight, t, speed, *, panel=False):
    """Event-aligned mission telemetry over a native MuJoCo frame."""
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    unit = w / 1920

    def label(x, y, text, size, color="white", anchor="lm"):
        draw.text(
            (round(x * unit), round(y * unit)), text, anchor=anchor, fill=color, font=font(round(size * unit))
        )

    info, scores = flight.progress(t)
    left = max(0, flight.budget.energy - info["energy"])
    draw.rectangle((0, 0, w, int(74 * unit)), fill="#062637")
    if panel:
        name = "六字段航点 PPO" if flight.planner == "ppo" else PLANNER_LABELS[flight.planner]
        label(44, 37, f"{name}    /    {speed:g}×", 38, "#67ead2" if flight.planner == "ppo" else "white")
    else:
        label(44, 37, f"城市河道打捞    /    {PLANNER_LABELS[flight.planner]}    /    仿真 {speed:g}×", 30)
    label(1260, 37, f"用时   {t:.1f} / {flight.budget.seconds:g} 秒", 30, anchor="rm")
    label(1874, 37, f"剩余电量   {left:.1f} / {flight.budget.energy:g}", 30, anchor="rm")
    draw.rectangle((0, h - int(118 * unit), w, h), fill="#062637")

    def value(k, unit):
        return "—" if scores[k] is None else f"{scores[k]:.2f}{unit}"

    data = [
        ("单位能耗回收量", value("per_100", ""), "件 / 100 电量"),
        ("限时回收量", str(info["delivered"]), "件已投放"),
        ("抓取缠绕率", value("tangle_pct", "%"), f"{info['tangles']} / {info['attempts']} 次"),
        ("路径到达率", value("arrival_pct", "%"), f"{info['arrivals']} / {info['legs']} 段"),
    ]
    for i, (name, number, detail) in enumerate(data):
        x = 44 + i * 478
        label(x, 995, name, 31 if panel else 27, "#bfd9e6")
        label(x, 1044, number, 43, "#67ead2")
        label(x + 215, 1046, detail, 25)
    return np.asarray(image)
