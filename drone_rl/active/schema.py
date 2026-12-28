"""Public observation and action layout for the active single-UAV mission."""

import numpy as np

from ..semantics import SEMANTIC_DIM

N = 10
SURVEY = 0
LOOK = 9
PICK = LOOK + N
END = PICK + 4 * N
COUNT = END + 1
# Direction of approach, measured from the target toward the staging waypoint.
SIDES = np.array(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)))
NAMES = ("east", "north", "west", "south")
# Per action. LOS, velocity and intercept use only detections, the known map and public flow.
(
    SCOUT,
    INSPECT,
    RECOVER,
    RETURN,
    DX,
    DY,
    DIST,
    TRIP_S,
    TRIP_E,
    BACK_S,
    BACK_E,
    SLACK_S,
    SLACK_E,
    VX,
    VY,
    AGE,
    CLOSE,
    SIDE_X,
    SIDE_Y,
    FRESH,
    OPEN,
    SEM,
) = range(22)
FEATURES = SEM + SEMANTIC_DIM
# x, y, time remaining, charge remaining, known remaining, scanned sectors, delivered,
# attempts, tangles, inspections, targets ever seen, elapsed fraction.
STATE = 12


def decode(action):
    if action < LOOK:
        return "scout", -1, -1
    if action < PICK:
        return "inspect", action - LOOK, -1
    if action < END:
        return "recover", (action - PICK) // 4, (action - PICK) % 4
    return "return", -1, -1
