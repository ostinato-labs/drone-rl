"""Scrubbable, time-based replay of a single PPO mission. No inference during playback."""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, pi, sin
from pathlib import Path

import numpy as np
import pygame as pg

from .env import DROP, GRAB, N, SKIP
from .evaluate import act
from .navigation import metres
from .planning import HOME

WIDTH, HEIGHT = 1112, 808
MAP = 676
LEFT, TOP = 20, 72
SCALE = 2
INK, GREY, RULE = "#132f42", "#546d7b", "#dfebee"
BLUE, TEAL, GOLD = "#2056dc", "#087766", "#e88627"
WHITE = "#ffffff"
SPEEDS = (1, 2, 4, 8, 16)
EVENT = {"descend": "下降接近", "ascend": "爬升至巡航高度", "return": "返回回收点",
         "drop": "投放至回收点", "skip": "跳过目标", "grab": "尝试抓取",
         "picked up": "抓取成功", "tangled": "发生缠绕", "missed": "抓取未命中",
         "blocked": "航路受阻", "timeout": "时间耗尽", "collision": "发生碰撞",
         "battery empty": "电量耗尽"}
LABELS = ("垃圾类别", "可见度", "植被关系", "缠绕迹象", "边缘外露", "临近结构")
ZH = dict(bottle="塑料瓶", cap="瓶盖", foam="泡沫", polythene="塑料薄膜", shoe="鞋子",
          wrapper="包装物", clear="清晰", partial="部分可见", poor="不清晰", separate="分离",
          touching="接触", overlap="重叠", visible="可见", not_seen="未见",
          yes="是", no="否", unknown="未知")


@dataclass
class Leg:
    start: float
    end: float
    path: list
    target: int | None
    action: int
    event: str
    z: float
    battery: float
    delivered: int
    attempts: int
    tangles: int
    reward: float
    available: np.ndarray
    carrying: bool


def record(env, actor, seed):
    obs, _ = env.reset(seed=seed)
    legs, total, target = [], 0., None
    while not env.done:
        a = act(actor, obs)
        if a < N:
            target = a
        start = env.elapsed
        obs, reward, _, _, info = env.step(a)
        total += reward
        legs.append(Leg(start, env.elapsed, [xy(metres(p)) for p in env.path],
                        target, a, info["event"], env.z, env.battery, env.delivered,
                        env.attempts, env.tangles, total, env.available.copy(), env.carrying))
        if a in (DROP, SKIP) or (a == GRAB and not env.carrying):
            target = None
    return legs


def xy(point):
    return tuple(base + 25 + v*(MAP-50)/50 for base, v in zip((LEFT, TOP), point))


def scaled(coords):
    return tuple(round(c*SCALE) for c in coords)


@lru_cache(None)
def font(size, style):
    mac = Path("/System/Library/Fonts")
    if style == "cn":
        path = mac / "Hiragino Sans GB.ttc"
    else:
        path = mac / "Supplemental" / ("Arial Bold.ttf" if style == "bold" else "Arial.ttf")
    if path.exists():
        return pg.font.Font(path, size*SCALE)
    return pg.font.SysFont("pingfangsc,microsoftyahei,notosanscjksc,arial", size*SCALE,
                           bold=style == "bold")


def clock(t):
    return f"{int(t)//60:02d}:{int(t)%60:02d}"


class Viewer:
    def __init__(self, env, actor, seed):
        self.env, self.seed = env, seed
        self.legs = record(env, actor, seed)
        self.ends = [leg.end for leg in self.legs]
        self.duration = self.ends[-1]
        self.speed = 2
        self.paused = False
        self.canvas = pg.Surface(scaled((WIDTH, HEIGHT)))
        self.canvas.fill(WHITE)
        self.background()
        self.base = self.canvas.copy()

    def text(self, x, y, value, size=15, color=INK, style="cn", anchor="midleft"):
        surface = font(size, style).render(str(value), True, color)
        self.canvas.blit(surface, surface.get_rect(**{anchor: scaled((x, y))}))

    def line(self, points, color, width=1):
        if len(points) > 1:
            pg.draw.lines(self.canvas, color, False, [scaled(p) for p in points], round(width*SCALE))

    def dot(self, p, r, color, width=0):
        pg.draw.circle(self.canvas, color, scaled(p), round(r*SCALE), round(width*SCALE))

    def rect(self, x, y, w, h, color, radius=0):
        pg.draw.rect(self.canvas, color, scaled((x, y, w, h)), border_radius=radius*SCALE)

    def polygon(self, points, color):
        pg.draw.polygon(self.canvas, color, [scaled(p) for p in points])

    def background(self):
        # Stylized depth contours are decorative. Only the outlined discs block flight.
        u, v = np.mgrid[0:MAP*SCALE, 0:MAP*SCALE] / SCALE
        field = (np.sin(.011*u+.007*v) + .47*np.cos(.018*v-.008*u)
                 + .19*np.sin(.032*u+.019*v) + .14*np.cos(.039*v-.017*u))
        depth = .5 + field*.24 + .10*(np.abs(np.sin(field*12)) < .033)
        pixels = [np.uint8(a+(b-a)*depth) for a, b in ((221, 151), (246, 217), (245, 222))]
        pg.surfarray.blit_array(self.canvas.subsurface(scaled((LEFT, TOP, MAP, MAP))),
                                np.stack(pixels, axis=-1))
        for x in range(5, 50, 5):
            for y in range(5, 50, 5):
                px, py = xy((x, y))
                for dx, dy in ((3, 0), (0, 3)):
                    self.line([(px-dx, py-dy), (px+dx, py+dy)], "#87c5ca", .7)
        for i in range(0, 51, 10):
            x, y = xy((i, i))
            self.text(x, TOP+12, str(i), 10, "#416e7d", "regular", "center")
            self.text(LEFT+12, y, str(50-i), 10, "#416e7d", "regular", "center")
        for x, y, radius in self.env.nav.discs:
            center = xy((x, y))
            r = radius * (MAP-50)/50
            for d, color in ((11, "#ffffff"), (7, "#719da4")):
                self.dot(center, r+d, color, .7)
            self.dot(center, r, "#536e79")
            self.dot(center, r-1.5, "#81979e")
            for i in range(-int(r)+5, int(r)-3, 7):
                edge = ((r-3)**2-i*i)**.5
                self.line([(center[0]+(i+t)*.707, center[1]+(i-t)*.707)
                           for t in (-edge, edge)], "#9fb2b6", 1.1)
            self.dot(center, 11, "#58717b")
            for sign in (1, -1):
                self.line([(center[0]-4, center[1]-4*sign),
                           (center[0]+4, center[1]+4*sign)], WHITE, 1.8)
        # Header and map key
        for r in (12, 7):
            self.dot((37, 36), r, BLUE, 1.6)
        self.polygon([(32, 38), (46, 27), (42, 43), (38, 38)], BLUE)
        self.text(64, 36, "CrowdNav", 25, INK, "bold")
        self.line([(209, 24), (209, 48)], RULE)
        self.text(226, 36, "无人机水面回收", 18)
        self.text(1086, 36, f"PPO     /     SEED {self.seed}     /     50 × 50 m", 13, GREY, "bold", "midright")
        self.line([(716, 72), (716, 748)], RULE)
        self.line([(20, 760), (1092, 760)], RULE)
        self.text(742, 528, "图例", 14, GREY)
        for i, (color, title) in enumerate(((BLUE,"无人机航迹"), (TEAL,"回收点"),
                                              (GOLD,"待回收目标"), ("#81979e","固定障碍"))):
            x, y = 751 + (i%2)*175, 560 + (i//2)*32
            if not i:
                self.line([(x-8, y), (x+8, y)], BLUE, 3)
            elif i == 1:
                self.rect(x-6, y-6, 12, 12, color, 3)
            else:
                self.dot((x, y), 6, color)
            self.text(x+17, y, title, 14)
        self.line([(742, 623), (1084, 623)], RULE)
        self.text(742, 649, "任务统计", 14, GREY)
        for j, label in enumerate(("已回收", "抓取次数", "缠绕次数")):
            self.text(742+j*120, 723, label, 13, GREY)
        for y in (239, 497):
            self.line([(742, y), (1084, y)], RULE)

    def drone(self, p, heading, altitude):
        x, y = p
        r = 8 + altitude*.6
        self.dot((x+2, y+3), r+9, "#589ba4")
        self.dot(p, r+9, WHITE)
        self.dot(p, r+8, BLUE)
        self.dot(p, r+6, "#193765")
        for dx, dy in ((-1,-1), (-1,1), (1,-1), (1,1)):
            rotor = (x+r*.67*dx, y+r*.67*dy)
            self.line([p, rotor], WHITE, 2)
            self.dot(rotor, 4.4, "#193765")
            self.dot(rotor, 4.4, WHITE, 1.6)
        self.rect(x-3.5, y-5, 7, 10, WHITE, 2)
        self.polygon([(x+length*cos(heading+a), y+length*sin(heading+a))
                      for length, a in ((r+17, 0), (r+6, -.30), (r+6, .30))], BLUE)

    def frame(self, t):
        self.canvas.blit(self.base, (0, 0))
        index = min(bisect_right(self.ends, t), len(self.legs)-1)
        leg = self.legs[index]
        last = self.legs[index-1] if index else None
        progress = min(1., max(0., (t-leg.start)/max(leg.end-leg.start, 1e-8)))
        prev = leg if t >= self.duration else last
        alt = last.z if last else 8.
        alt += progress*(leg.z-alt)
        battery = last.battery if last else 100.
        battery += progress*(leg.battery-battery)
        for old in self.legs[:index]:
            self.line(old.path, "#659fae", 1.5)
        path = leg.path
        k = min(int(progress*(len(path)-1)), max(0, len(path)-2))
        a, b = path[k], path[min(k+1, len(path)-1)]
        point = tuple(x+(y-x)*(progress*(len(path)-1)-k) for x,y in zip(a,b))
        for j in range(k+1, len(path)):
            self.dot(path[j], 2.2, BLUE)
        self.line([*path[:k+1], point], WHITE, 6)
        self.line([*path[:k+1], point], BLUE, 3.5)
        for i, pos in enumerate(self.env.points):
            p = xy(metres(pos))
            if prev and not prev.available[i]:
                self.dot(p, 4, "#719eab")
                continue
            active = leg.target == i
            if active:
                self.dot(p, 22, BLUE, 1.5)
            self.dot(p, 14, WHITE)
            self.dot(p, 12, BLUE if active else GOLD)
            self.text(*p, f"{i:02}", 12, WHITE if active else "#402909", "bold", "center")
        hx, hy = xy(metres(HOME))
        self.rect(hx-16, hy-16, 32, 32, WHITE, 8)
        self.rect(hx-14, hy-14, 28, 28, TEAL, 6)
        self.text(hx, hy, "H", 18, WHITE, "bold", "center")
        self.drone(point, atan2(b[1]-a[1], b[0]-a[0]), alt)
        event = EVENT.get(leg.event, "飞往目标")
        if leg.action == GRAB:
            event = EVENT["grab"]
        if t >= self.duration:
            event = EVENT.get(leg.event, "任务结束") if leg.event not in ("drop", "return") else "任务完成"
        self.text(742, 93, event, 25, INK)
        self.text(1084, 93, "载物" if prev and prev.carrying else "空载", 15, TEAL, anchor="midright")
        self.text(742, 142, "高度", 13, GREY)
        self.text(742, 170, f"{alt:.1f} m", 21, INK, "bold")
        self.text(860, 142, "剩余电量", 13, GREY)
        self.text(860, 170, f"{battery:.0f}%", 21, INK, "bold")
        self.text(985, 142, "累计奖励", 13, GREY)
        self.text(985, 170, f"{prev.reward if prev else 0:.1f}", 21, INK, "bold")
        self.rect(742, 203, 342, 6, RULE, 3)
        self.rect(742, 203, 3.42*battery, 6, TEAL if battery>20 else GOLD, 3)
        target = leg.target
        title = f"目标 {target:02}" if target is not None else "回收点"
        self.text(742, 271, title, 18)
        self.text(1084, 271, "模拟语义" if self.env.semantics else "仅几何", 13, GREY, anchor="midright")
        values = []
        if target is not None and self.env.semantics:
            values = list(self.env.profiles[target].fields.values())
        for j, label in enumerate(LABELS):
            y = 312+j*29
            self.text(742, y, label, 14, GREY)
            key = values[j] if values else None
            self.text(1084, y, ZH.get(key, "—"), 15, INK, anchor="midright")
        stats = (prev.delivered, prev.attempts, prev.tangles) if prev else (0,0,0)
        for j, val in enumerate(stats):
            self.text(742+j*120, 690, val, 29, TEAL if j==0 else INK, "bold")
        self.controls(t)
        return self.canvas

    def controls(self, t):
        self.dot((41, 783), 17, BLUE)
        if self.paused:
            self.polygon([(37,776),(48,783),(37,790)], WHITE)
        else:
            for x in (36,43):
                self.rect(x, 777, 3, 12, WHITE, 1)
        self.text(75, 783, f"{clock(t)} / {clock(self.duration)}", 14, INK, "bold")
        self.rect(204, 780, 784, 6, RULE, 3)
        x = 784*t/self.duration
        self.rect(204, 780, x, 6, BLUE, 3)
        for leg in self.legs:
            if leg.action == DROP:
                self.dot((204+784*leg.end/self.duration, 783), 3, TEAL)
        self.dot((204+x, 783), 7, BLUE)
        self.text(1055, 783, f"{SPEEDS[self.speed]}×", 17, BLUE, "bold", "center")


def replay(env, actor, seed, snapshot=None, at=0.):
    pg.font.init()
    try:
        viewer = Viewer(env, actor, seed)
        t = min(max(0., at), viewer.duration)
        if snapshot:
            viewer.paused = True
            pg.image.save(viewer.frame(t), str(snapshot))
            return
        pg.display.init()
        screen = pg.display.set_mode((WIDTH, HEIGHT), pg.RESIZABLE)
        pg.display.set_caption("CrowdNav · 无人机水面回收")
        timer = pg.time.Clock()
        dragging = False
        while True:
            dt = timer.tick(40)/1000
            viewport = pg.Rect(0, 0, WIDTH, HEIGHT).fit(screen.get_rect())
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    return
                if e.type == pg.KEYDOWN:
                    if e.key == pg.K_SPACE:
                        if t >= viewer.duration:
                            t = 0
                        viewer.paused = not viewer.paused
                    if e.key in (pg.K_LEFT, pg.K_RIGHT):
                        t = min(viewer.duration, max(0., t + (5 if e.key == pg.K_RIGHT else -5)))
                if e.type == pg.MOUSEBUTTONUP:
                    dragging = False
                if e.type in (pg.MOUSEBUTTONDOWN, pg.MOUSEMOTION):
                    x = (e.pos[0]-viewport.left)*WIDTH/max(1,viewport.w)
                    y = (e.pos[1]-viewport.top)*HEIGHT/max(1,viewport.h)
                    if e.type == pg.MOUSEBUTTONDOWN and e.button == 1 and y > 760:
                        if x < 70:
                            if t >= viewer.duration:
                                t = 0
                            viewer.paused = not viewer.paused
                        elif x > 1000:
                            viewer.speed = (viewer.speed+1) % len(SPEEDS)
                        elif x >= 190:
                            dragging = True
                    if dragging:
                        t = viewer.duration*min(1., max(0., (x-204)/784))
            if not viewer.paused and not dragging:
                t = min(t+dt*SPEEDS[viewer.speed], viewer.duration)
                viewer.paused = t >= viewer.duration
            screen.fill("#eeeef0")
            screen.blit(pg.transform.smoothscale(viewer.frame(t), viewport.size), viewport)
            pg.display.flip()
    finally:
        font.cache_clear()
        pg.quit()
