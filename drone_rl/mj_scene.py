"""MuJoCo scene for the existing 50 m cleanup mission. All positions in metres."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .navigation import metres
from .planning import HOME, SIZE, CELL

X2 = Path(__file__).parent / "assets" / "skydio_x2"
WIDTH, HEIGHT = 1280, 720


def vec(items):
    return " ".join(map(str, items))


def geom(parent, shape, pos, size, color, **attrs):
    return ET.SubElement(parent, "geom", type=shape, pos=vec(pos), size=vec(size), rgba=color + " 1", **attrs)


def water_texture(model):
    """Tileable, anisotropic ripples on the reflective plane."""
    index = model.texture("ripples").id
    n = model.tex_height[index]
    start = model.tex_adr[index]
    y, x = np.mgrid[:n, :n] * (2 * np.pi / n)
    rng = np.random.default_rng(321)
    wave = np.zeros_like(x)
    for _ in range(42):
        freq = rng.integers(6, 65)
        wave += np.sin(freq * x + rng.integers(-25, 26) * y + rng.random() * 6) / freq**0.35
    wave = wave / wave.std()
    brightness = 0.92 + 0.065 * wave + 0.06 * np.maximum(wave - 1.8, 0) ** 2
    rgb = np.clip(brightness[..., None] * [41, 112, 133], 0, 255).astype(np.uint8)
    model.tex_data[start : start + rgb.size] = rgb.ravel()


def shoreline(world):
    rng = np.random.default_rng(7)
    extent = SIZE * CELL
    for bank, side in [(-1.5, -1), (extent + 1.5, 1)]:
        geom(world, "box", (bank + 40 * side, 25, -0.52), (40, 150, 1), ".31 .47 .28")
        geom(world, "box", (bank, 25, -0.16), (0.5, 150, 0.45), ".82 .75 .55")
        for y in range(-45, 98, 3):
            x = bank + side * rng.uniform(2, 10)
            h = rng.uniform(2.5, 7)
            geom(world, "cylinder", (x, y, h * 0.28), (0.16, h * 0.28), ".33 .25 .14")
            leaves = rng.choice([".22 .44 .26", ".40 .57 .21", ".27 .51 .31", ".14 .36 .25"])
            geom(world, "ellipsoid", (x, y, h * 0.75), (h * 0.36, h * 0.39, h * 0.54), leaves)
            geom(world, "ellipsoid", (x + 0.35 * h, y, h * 0.62), (h * 0.28, h * 0.30, h * 0.33), leaves)
            if side == 1 or abs(y - metres(HOME)[1]) > 3:
                geom(
                    world,
                    "ellipsoid",
                    (bank + 0.9 * side, y, 0.54),
                    (0.8, 1.7, rng.uniform(0.5, 1.15)),
                    leaves,
                )
    x, y = metres(HOME)
    for i in range(23):
        geom(world, "box", (-1.8 + i * 0.4, y, 0.32), (0.192, 1.9, 0.19), ".58 .41 .26")
    pad(world)


def pad(world):
    x, y = metres(HOME)
    geom(world, "box", (x, y, 0.55), (1.52, 1.52, 0.04), ".97 .67 .16")
    geom(world, "box", (x, y, 0.60), (1.40, 1.40, 0.02), ".11 .20 .26")
    for dx in (-0.53, 0.53):
        geom(world, "box", (x + dx, y, 0.63), (0.13, 0.85, 0.01), ".97 .98 1")
    geom(world, "box", (x, y, 0.63), (0.40, 0.13, 0.01), ".97 .98 1")


def litter(body, kind):
    if kind == "bottle":
        geom(body, "capsule", (0, 0, 0), (0.057, 0.107), ".74 .92 .98", quat="1 0 1 0")
        geom(body, "cylinder", (-0.018, 0, 0), (0.059, 0.060), ".06 .42 .79", quat="1 0 1 0")
        geom(body, "cylinder", (0.174, 0, 0), (0.029, 0.025), ".96 .29 .04", quat="1 0 1 0")
    elif kind == "cap":
        geom(body, "cylinder", (0, 0, 0), (0.079, 0.035), ".96 .30 .035")
    elif kind == "shoe":
        geom(body, "ellipsoid", (0, 0, 0), (0.16, 0.065, 0.06), ".85 .17 .08")
        geom(body, "ellipsoid", (0, 0, -0.03), (0.17, 0.07, 0.04), ".92 .94 .88")
    else:
        color = dict(foam=".96 .97 .94", polythene=".35 .83 .55", wrapper="1 .58 .06")
        geom(body, "box", (0, 0, 0), (0.18, 0.11, 0.045), color[kind], euler="0 6 28")


def lab_floor(root, world, asset):
    """MuJoCo checker plane with a subtle reflection and fading horizon."""
    root.find("visual/map").attrib.update(fogstart="1.5", fogend="4.5")
    root.find("visual/rgba").attrib.update(haze=".11 .19 .29 1", fog=".10 .18 .29 1")
    root.find("visual/headlight").attrib.update(ambient=".31 .33 .36", diffuse=".4 .4 .42")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        width="512",
        height="3072",
        rgb1=".27 .42 .64",
        rgb2=".035 .065 .11",
    )
    ET.SubElement(
        asset,
        "texture",
        type="2d",
        name="checker",
        builtin="checker",
        mark="edge",
        rgb1=".18 .29 .42",
        rgb2=".10 .19 .30",
        markrgb=".47 .60 .74",
        width="384",
        height="384",
    )
    ET.SubElement(
        asset,
        "material",
        name="floor",
        texture="checker",
        texrepeat=".25 .25",
        texuniform="true",
        reflectance=".13",
        specular=".11",
        shininess=".42",
    )
    ET.SubElement(world, "geom", type="plane", name="surface", size="0 0 .1", material="floor")
    x, y = metres(HOME)
    geom(world, "box", (x, y, 0.255), (1.52, 1.52, 0.255), ".27 .33 .41")
    pad(world)


def marker(asset, world, scale):
    # Wide shots display this enlarged marker. All physical geoms stay at 1:1.
    ET.SubElement(asset, "mesh", name="x2_marker", file="X2_lowpoly.obj", scale=vec((scale,) * 3))
    ET.SubElement(
        world.find("body"),
        "geom",
        name="x2_marker",
        mesh="x2_marker",
        material="phong3SG",
        group="4",
        quat="0 0 1 1",
        **{"class": "visual"},
    )


def river_floor(world, asset):
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        width="512",
        height="3072",
        rgb1=".22 .47 .78",
        rgb2=".90 .96 1",
    )
    ET.SubElement(asset, "texture", type="2d", name="ripples", builtin="flat", width="512", height="512")
    ET.SubElement(
        asset,
        "material",
        name="water",
        texture="ripples",
        texrepeat=".18 .18",
        texuniform="true",
        reflectance=".17",
        specular=".16",
        shininess=".54",
    )
    ET.SubElement(world, "geom", type="plane", name="surface", size="0 0 .1", material="water")


def piers(world, discs):
    for x, y, radius in discs:
        geom(world, "cylinder", (x, y, 4.6), (radius, 4.8), ".61 .66 .67")
        for z, h, color in [
            (0.29, 0.3, ".17 .27 .31"),
            (8.78, 0.25, ".17 .20 .23"),
            (8.80, 0.10, ".99 .63 .08"),
            (9.30, 0.12, ".17 .21 .23"),
        ]:
            geom(world, "cylinder", (x, y, z), (radius + 0.015 + (0.02 if h == 0.10 else 0), h), color)
        # Recessed cap with a high-visibility rim for the overhead view.
        geom(world, "cylinder", (x, y, 9.43), (radius - 0.12, 0.025), ".84 .49 .06")
        geom(world, "cylinder", (x, y, 9.46), (radius - 0.30, 0.02), ".22 .27 .29")


def build(env, scene="lab"):
    # Assemble the upstream Menagerie asset in memory. Keep its mesh, sensors,
    # inertia, collision shapes, actuator limits and thrust sites unchanged.
    root = ET.parse(X2 / "x2.xml").getroot()
    root.find("compiler").set("assetdir", str(X2 / "assets"))
    root.find("option").set("integrator", "implicitfast")
    root.remove(root.find("keyframe"))
    root.find("asset/texture").set("nchannel", "4")
    world = root.find("worldbody")
    world.find("body").set("pos", vec((*metres(HOME), env.z)))
    root.append(
        ET.fromstring(f"""
    <visual>
      <global offwidth="{WIDTH}" offheight="{HEIGHT}" fovy="47"/>
      <quality shadowsize="2048" offsamples="4"/>
      <map znear=".001" zfar="14" fogstart="1.3" fogend="3.55" shadowclip="2.75"/>
      <headlight ambient=".39 .4 .43" diffuse=".37 .37 .36" specular=".16 .16 .16"/>
      <rgba haze=".78 .87 .94 1" fog=".78 .87 .94 1"/>
    </visual>""")
    )
    ET.SubElement(root, "statistic", extent="24", center="25 25 2", meansize=".35")
    asset = root.find("asset")
    ET.SubElement(
        world,
        "light",
        type="directional",
        pos="25 25 40",
        dir=".35 .45 -1",
        diffuse=".65 .62 .55",
        specular=".55 .54 .49",
    )
    if scene == "lab":
        lab_floor(root, world, asset)
        marker(asset, world, 0.075)
    elif scene == "urban":
        from .mj_urban import waterfront

        river_floor(world, asset)
        waterfront(root, world, asset)
        pad(world)
        marker(asset, world, 0.042)
    else:
        river_floor(world, asset)
        shoreline(world)
    if scene != "urban":
        piers(world, env.nav.discs)
    for i, (point, profile) in enumerate(zip(env.points, env.profiles)):
        body = ET.SubElement(
            world, "body", name=f"object_{i}", mocap="true", pos=vec((*metres(point), 0.033))
        )
        litter(body, profile.fields["category"])
        for g in body:
            g.attrib.update(contype="0", conaffinity="0")
    # This non-colliding line only marks a successful mock pickup.
    link = ET.SubElement(world, "body", name="attachment", mocap="true", pos="0 0 -3")
    geom(link, "cylinder", (0, 0, -0.17), (0.004, 0.17), ".16 .18 .19", contype="0", conaffinity="0")
    geom(link, "cylinder", (0, 0, -0.296), (0.024, 0.02), ".83 .46 .04", contype="0", conaffinity="0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if scene in ("river", "urban"):
        water_texture(model)
    return model
