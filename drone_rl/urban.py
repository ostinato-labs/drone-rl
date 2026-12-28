"""Shared canal survey in metres. No MuJoCo or rendering dependency for training."""

from math import hypot

BOUNDS = ((3.0, 1.0), (37.0, 49.0))
BRIDGE_Y, HALF_DECK = 25.0, 2.2
LINE_Y, SPACING = 12.0, 1.0
POLES = (-2, 42)
ARCHES = (BRIDGE_Y - HALF_DECK, BRIDGE_Y + HALF_DECK)
LINES = (LINE_Y - SPACING, LINE_Y, LINE_Y + SPACING)
# Only these mature trees overhang the flight corridor. Smaller park trees are set back.
TREES = (
    (0.5, 4.0, 3.4),
    (0.5, 19.0, 3.6),
    (0.5, 34.0, 4.3),
    (39.5, 5.0, 3.4),
    (39.5, 19.0, 3.5),
    (39.5, 33.0, 3.9),
    (39.5, 45.0, 4.2),
)


def arch_z(x):
    return 3.55 + 9.85 * (1 - ((x - 20) / 16) ** 2)


def wire_z(x):
    return 7.45 + 6.05 * ((x - 20) / 22) ** 2


# Conservative circular covers of the occupied parts of the 8 m cruise layer.
# Both ribs and all hangers crossing that layer lie in the two side lobes.
# The sagging span is occupied in the middle only. The outer lanes remain open.
BRIDGE = tuple((x, BRIDGE_Y, 4.4) for x in (3.0, 10.0, 30.0, 37.0))
WIRES = tuple((x, LINE_Y, 3.45) for x in (11.0, 17.0, 23.0, 29.0))
OBSTACLES = BRIDGE + WIRES + TREES


def can_descend(x, y):
    """Reserve a clear vertical column all the way to the water."""
    return (
        abs(y - BRIDGE_Y) > HALF_DECK + 1.5
        and abs(y - LINE_Y) > SPACING + 1.0
        and not (x < 8 and abs(y - 45) < 3.5)
        and all(hypot(x - tx, y - ty) > r + 1.1 for tx, ty, r in TREES)
    )
