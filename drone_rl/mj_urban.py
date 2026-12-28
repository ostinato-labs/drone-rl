"""Procedural MJCF for a single-drone urban canal. All dimensions in metres."""

from math import cos, pi, sin
from xml.etree import ElementTree as ET

import numpy as np

from .urban import ARCHES, BRIDGE_Y, HALF_DECK, LINES, LINE_Y, POLES, TREES, arch_z, wire_z

STEEL = ".125 .19 .225"
STONE = ".70 .68 .60"
TRIM = ".85 .84 .76"
RED = ".735 .172 .099"
GLASS = ".17 .305 .38"
WOOD = ".57 .36 .19"
WHITE = ".92 .94 .91"


def xyz(values):
    return " ".join(f"{x:.5f}" for x in values)


def part(world, kind, color, name=None, **attrs):
    # Only the structural geometry enters the contact solver.
    if name:
        attrs.update(name=name)
    else:
        attrs.update(contype="0", conaffinity="0")
    return ET.SubElement(world, "geom", type=kind, rgba=color + " 1", **attrs)


def box(world, pos, half, color, name=None):
    return part(world, "box", color, name, pos=xyz(pos), size=xyz(half))


def bar(world, a, b, r, color, name=None):
    part(world, "capsule", color, name, fromto=xyz((*a, *b)), size=str(r))


def bridge(w):
    # Steel through arch. Two side gates carry the deck above the towpaths.
    y = BRIDGE_Y
    box(w, (20, y, 3.06), (22, HALF_DECK + 0.24, 0.34), STONE, "bridge_deck")
    box(w, (20, y, 3.43), (22, HALF_DECK, 0.045), ".51 .425 .35")
    for x in (3, 37):
        box(w, (x, y, 1.3), (2.1, 2.9, 1.55), ".455 .48 .47", f"pier_{x}")
        box(w, (x, y, 0.38), (2.25, 3.03, 0.42), STEEL)
        for dy in (-1, 1):
            for dx in (-1, 1):
                box(w, (x + dx * 1.52, y + dy * 2, 5.72), (0.31, 0.34, 2.34), TRIM, f"gate_{x}_{dx}_{dy}")
            box(w, (x, y + dy * 2, 7.43), (1.55, 0.22, 0.58), GLASS)
            box(w, (x, y + dy * 2, 6.84), (1.82, 0.36, 0.09), RED)
        box(w, (x, y, 8.05), (2.24, 2.64, 0.24), STEEL, f"gate_roof_{x}")
        box(w, (x, y, 8.36), (2.04, 2.47, 0.10), STONE)
    for k, yy in enumerate(ARCHES):
        box(w, (20, yy, 3.06), (16, 0.32, 0.32), RED)
        box(w, (20, yy, 2.68), (16, 0.36, 0.065), STEEL)
        for h in (3.91, 4.48):
            bar(w, (4, yy, h), (36, yy, h), 0.057, TRIM)
        for x in range(5, 36):
            bar(w, (x, yy, 3.42), (x, yy, 4.48), 0.038, STEEL)
        for x in range(4, 36):
            bar(w, (x, yy, arch_z(x)), (x + 1, yy, arch_z(x + 1)), 0.35, RED, f"arch_{k}_{x}")
        for x in (6, 8, 10, 12, 28, 30, 32, 34):
            bar(w, (x, yy, 3.5), (x, yy, arch_z(x)), 0.102, TRIM, f"hanger_{k}_{x}")
            box(w, (x, yy, 4.55), (0.16, 0.16, 0.125), RED)
    for x in (12, 16, 20, 24, 28):
        z = arch_z(x)
        bar(w, (x, ARCHES[0], z), (x, ARCHES[1], z), 0.17, RED, f"tie_{x}")
    for x in (12, 16, 20, 24):
        bar(w, (x, ARCHES[0], arch_z(x)), (x + 4, ARCHES[1], arch_z(x + 4)), 0.075, RED)
    # A distant concrete viaduct sets the depth of the reach.
    for y in (-29, 91):
        box(w, (20, y, 4.6), (36, 4.3, 0.55), STONE)
        box(w, (20, y, 5.18), (36, 4.25, 0.065), ".23 .25 .28")
        for x in (6, 20, 34):
            box(w, (x, y, 2), (0.84, 3.4, 2.1), STONE)
            box(w, (x, y, 3.8), (1.8, 4, 0.45), TRIM)
        for dy in (-4.2, 4.2):
            box(w, (20, y + dy, 5.54), (36, 0.08, 0.35), TRIM)
            for x in range(-6, 48, 12):
                bar(w, (x, y + dy, 5.7), (x, y + dy, 8.7), 0.065, STEEL)
                box(w, (x, y + dy * 0.9, 8.7), (0.09, 0.48, 0.08), STEEL)


def transmission(w):
    dark = ".048 .062 .085"
    for x in POLES:
        bar(w, (x, LINE_Y, 3), (x, LINE_Y, 13.08), 0.235, ".51 .52 .49", f"pole_{x}")
        box(w, (x, LINE_Y, 12.84), (0.17, 1.48, 0.13), STEEL)
        for sign in (-1, 1):
            bar(w, (x, LINE_Y, 11.5), (x, LINE_Y + sign * 1.25, 12.8), 0.08, STEEL)
        for y in LINES:
            bar(w, (x, y, 12.95), (x, y, 13.5), 0.082, dark)
            for h in (13.06, 13.21, 13.36):
                part(w, "cylinder", ".27 .55 .57", pos=xyz((x, y, h)), size=".185 .046")
    for k, y in enumerate(LINES):
        for x in range(*POLES, 2):
            bar(w, (x, y, wire_z(x)), (x + 2, y, wire_z(x + 2)), 0.058, dark, f"wire_{k}_{x}")
        # Aerial marker balls make the otherwise thin span visible at a distance.
        if k != 1:
            for i, x in enumerate(range(4 + k * 2, 38, 8)):
                color = "1 .31 .035" if i % 2 == 0 else WHITE
                part(w, "sphere", color, f"marker_{k}_{x}", pos=xyz((x, y, wire_z(x))), size=".255")


def foliage(asset, rng):
    # Reuse four convex crown meshes, with a different silhouette at each scale.
    for n, r in enumerate((0.82, 1.16, 1.50, 2.08)):
        v = []
        for j in range(42):
            a = 2.39996 * j
            z = 2 * (j + 0.5) / 42 - 1
            s = (1 - z * z) ** 0.5
            v.extend(r * rng.uniform(0.82, 1.05) * np.array([s * cos(a), s * sin(a), 1.18 * z]))
        ET.SubElement(asset, "mesh", name=f"leaf{n}", vertex=xyz(v))


def tree(w, rng, x, y, r, index=None):
    green = rng.choice([".23 .42 .17", ".28 .48 .19", ".16 .37 .21", ".38 .52 .17", ".18 .405 .24"])
    bark = ".31 .215 .144"
    z = 7.97 if index is not None else 4.4 + 1.23 * r
    name = None if index is None else f"tree_{index}"
    bar(w, (x, y, 2.67), (x, y, z), 0.19, bark, name)
    n = 3 if r >= 3.25 else 2 if r > 2 else 1

    def leaves(i, px, py, pz, scale, shade):
        color = xyz([float(v) * shade for v in green.split()])
        part(
            w,
            "mesh",
            color,
            f"crown_{index}_{i}" if name else None,
            mesh=f"leaf{scale}",
            pos=xyz((px, py, pz)),
            euler=xyz((0, 0, rng.uniform(0, 360))),
        )

    leaves(0, x, y, z + 0.36 * r, n, 1.12)
    for i in range(6):
        angle = i * pi / 3 + (0.38 if y % 2 else 0)
        scale = n - 1 if i % 3 else n
        offset = r - (0.82, 1.16, 1.50, 2.08)[scale] * 1.06
        px = x + offset * cos(angle)
        py = y + offset * sin(angle)
        pz = z + rng.uniform(-0.18, 0.20) * r
        if i % 2 == 0:
            bar(w, (x, y, z - 2.25), (px, py, pz), 0.115, bark)
        leaves(i + 1, px, py, pz, scale, rng.uniform(0.79, 1.08))


def building(w, rng, side, y, setback, floors, span, detailed):
    front = 20 + side * (19 + setback)
    depth = rng.uniform(4.3, 7.1)
    x = front + side * depth
    h = floors * 3.04 + 0.8
    facade = rng.choice([STONE, TRIM, ".63 .714 .743", ".68 .53 .415", ".52 .595 .615", ".86 .78 .68"])
    glass = rng.choice([GLASS, ".235 .39 .495", ".254 .34 .39", ".21 .275 .33"])
    box(w, (x, y, 3 + h / 2), (depth, span, h / 2), facade)
    box(w, (x, y, 3.04 + h), (depth + 0.18, span + 0.18, 0.16), TRIM)
    box(w, (x, y, 3.35 + h), (depth - 0.45, span - 0.45, 0.22), ".385 .445 .46")
    box(w, (x, y + 1, 4.33 + h), (1.95, 2.44, 0.81), facade)
    if not detailed:
        for level in range(0, floors, 2):
            box(w, (x, y, 4.8 + level * 3.04), (depth + 0.03, span + 0.03, 1.01), glass)
        return
    for level in range(floors):
        z = 4.85 + level * 3.04
        box(w, (x, y, z), (depth + 0.026, span + 0.026, 0.93), glass)
        box(w, (front - side * 0.19, y, z - 1.01), (0.37, span + 0.14, 0.085), TRIM)
    for j in np.linspace(-span + 0.12, span - 0.12, round(span * 1.12)):
        box(
            w,
            (front - side * 0.045, y + j, 3 + h / 2),
            (0.13, 0.11 if abs(j) < span - 0.3 else 0.25, h / 2),
            facade,
        )
    for j in np.linspace(-depth + 0.2, depth - 0.2, 5):
        box(w, (x + j, y, 3 + h / 2), (0.18, span + 0.11, h / 2), facade)
    box(w, (front - side * 0.89, y, 6.05), (1.02, span * 0.63, 0.14), rng.choice([RED, STEEL, ".21 .47 .42"]))
    for k in (-1, 1):
        box(w, (x + 2.85, y + 2.72 * k, 3.96 + h), (0.68, 0.65, 0.4), TRIM)
        box(w, (x + 2.85, y + 2.72 * k, 4.41 + h), (0.51, 0.51, 0.06), STEEL)


def traffic(w, rng, x, y, d):
    paint = rng.choice([WHITE, STEEL, ".27 .45 .61", ".73 .225 .13", ".855 .59 .105"])
    box(w, (x, y, 3.20), (0.94, 2.04, 0.35), paint)
    box(w, (x, y - 0.23 * d, 3.78), (0.84, 1.18, 0.27), GLASS)
    box(w, (x, y - 0.23 * d, 4.06), (0.87, 1.18, 0.055), paint)
    for i in (-1, 1):
        box(w, (x + 0.62 * i, y + 2.04 * d, 3.27), (0.215, 0.025, 0.093), WHITE)
        box(w, (x + 0.62 * i, y - 2.04 * d, 3.27), (0.24, 0.025, 0.09), RED)
        for j in (-1, 1):
            part(
                w,
                "cylinder",
                ".09 .115 .12",
                pos=xyz((x + 0.89 * i, y + 1.32 * j, 3)),
                size=".345 .123",
                quat="1 0 1 0",
            )


def banks(w, asset):
    rng = np.random.default_rng(172)
    foliage(asset, rng)
    for side in (-1, 1):
        edge = 20 + side * 19
        box(w, (edge + side * 43, 20, 0.58), (43, 156, 2.14), STONE, f"bank_{side}")
        box(w, (edge, 20, 0.38), (0.13, 156, 0.45), ".265 .34 .34")
        box(w, (edge, 20, 2.59), (0.18, 156, 0.16), TRIM)
        box(w, (edge + side * 3, 20, 2.735), (2.91, 155, 0.027), ".69 .67 .60")
        box(w, (edge + side * 5.35, 20, 2.78), (0.78, 155, 0.06), ".36 .50 .207")
        road = edge + side * 10
        box(w, (road, 20, 2.747), (3.8, 155, 0.025), ".24 .277 .30")
        for j in (-1, 1):
            box(w, (road + j * 3.58, 20, 2.78), (0.047, 150, 0.008), TRIM)
        for y in range(-77, 120, 6):
            box(w, (road, y, 2.78), (0.072, 1.25, 0.008), WHITE)
        for y in range(-40, 95, 5):
            box(w, (edge, y, 1.69), (0.08, 0.15, 0.94), ".57 .555 .505")
            if (abs(y - 45) < 3 and side == -1) or y == 25:
                continue
            for dy in (-1.25, 1.25):
                box(w, (edge + side * 0.2, y + dy, 3.21), (0.055, 0.055, 0.54), STEEL)
            for z in (3.28, 3.74):
                box(w, (edge + side * 0.2, y, z), (0.04, 2.5, 0.04), STEEL)
        for y in range(-35, 101, 13):
            x = edge + side * 4.55
            bar(w, (x, y, 2.78), (x, y, 7.88), 0.082, STEEL)
            bar(w, (x, y, 7.88), (x - side * 0.8, y, 8.17), 0.085, STEEL)
            box(w, (x - side * 1.26, y, 8.15), (0.5, 0.175, 0.096), STEEL)
            box(w, (x - side * 1.26, y, 8.05), (0.48, 0.159, 0.032), WHITE)
        for y in range(-52, 108, 7):
            if abs(y - 25) > 4:
                tree(w, rng, edge + side * 5.34, y, rng.uniform(2.21, 3.01))
            if (y < 0 or y > 51) and abs(y + 29) > 6 and abs(y - 91) > 6:
                tree(w, rng, edge + side * 1.4, y, rng.uniform(2.53, 3.49))
        for y in (-8, 5, 19, 36, 54, 70):
            x = edge + side * 3.3
            for z in (3.08, 3.43):
                box(
                    w,
                    (x if z < 3.2 else x + side * 0.225, y, z),
                    (0.27 if z < 3.2 else 0.064, 1.05, 0.066 if z < 3.2 else 0.18),
                    WOOD,
                )
            for dy in (-0.79, 0.79):
                box(w, (x, y + dy, 2.93), (0.21, 0.045, 0.18), STEEL)
        for y in range(-40, 83, 12):
            d = rng.choice([-1, 1])
            traffic(w, rng, road + 1.78 * d, y + rng.uniform(-3, 3), d)
        for row in range(2):
            y = -100
            while y < 132:
                span = rng.uniform(5.9, 10.0)
                y += span
                floors = int(rng.integers(4, 10) if not row else rng.integers(8, 21))
                building(
                    w, rng, side, y, 16 + row * 18 + rng.uniform(0, 3), floors, span, not row and -56 < y < 95
                )
                y += span + rng.uniform(1.6, 4.6)
    for i, (x, y, r) in enumerate(TREES):
        box(w, (x, y, 1.35), (1.48, 1.63, 1.38), STONE)
        box(w, (x, y, 2.77), (1.43, 1.56, 0.08), ".34 .48 .19")
        tree(w, rng, x, y, r, i)
    # The bank bends out of sight beyond each viaduct.
    for end in (-1, 1):
        y = 25 + end * 86
        box(w, (20, y + end * 21, 1.1), (19, 21, 1.46), ".47 .54 .34")
        for x in range(1, 40, 5):
            tree(w, rng, x, y + end * 2.2, rng.uniform(2.7, 3.65))
        for x in range(-2, 49, 9):
            top = rng.uniform(14, 33)
            pos = (x, y + end * rng.uniform(10, 21))
            box(w, (*pos, top / 2), (4.15, 4.15, top / 2), ".585 .683 .75")
            for shift in (-3.15, 0, 3.15):
                box(w, (x + shift, pos[1], top / 2), (0.19, 4.28, top / 2), ".68 .75 .81")
            for h in np.arange(6, top, 3.85):
                box(w, (*pos, h), (4.2, 4.2, 0.45), ".684 .766 .81")
            box(w, (*pos, top + 0.85), (2.8, 2.8, 0.87), STONE)
    # Stairs and a pontoon for the home pad, below the hover at (5, 45).
    for i in range(11):
        box(w, (1.12 + 0.22 * i, 45, 1.46 - 0.099 * i), (0.113, 1.55, 1.23 - 0.099 * i), STONE)
    for i in range(12):
        box(w, (3.39 + 0.305 * i, 45, 0.36), (0.149, 1.96, 0.14), WOOD)
    for x in (3.56, 6.65):
        for y in (43.2, 46.8):
            bar(w, (x, y, -0.4), (x, y, 1.1), 0.125, STEEL)


def waterfront(root, world, asset):
    root.find("visual/map").attrib.update(fogstart="2.35", fogend="6.5", shadowclip="2.2")
    root.find("visual/rgba").attrib.update(haze=".78 .865 .924 1", fog=".765 .845 .92 1")
    root.find("visual/headlight").attrib.update(ambient=".445 .47 .51", diffuse=".22 .21 .20")
    root.find("visual/quality").set("shadowsize", "4096")
    world.find("light").attrib.update(dir=".46 .38 -1", diffuse=".67 .618 .534")
    asset.find("material[@name='water']").attrib.update(
        texrepeat=".11 .11", reflectance=".235", specular=".10"
    )
    banks(world, asset)
    bridge(world)
    transmission(world)
