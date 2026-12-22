"""CSE490D -- The Predictability Trap.

Shared configuration and small helpers used by every script of the project.

Coordinates follow the StatsBomb convention: a 120 x 80 pitch, x increasing
towards the goal the team in possession is attacking, y increasing towards the
left touchline from the perspective of the attacking team.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# ---- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "Figures"
OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = ROOT / "tables"

for _d in (FIG_DIR, OUTPUT_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Pitch geometry (StatsBomb) -----------------------------------------
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
CENTRE_X, CENTRE_Y = PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0

# ---- Pitch partitioning --------------------------------------------------
# The base paper (Garrido et al., 2020) builds "pitch passing networks" whose
# nodes are rectangular pitch divisions and found that m ~ 50 nodes captured
# team identity best. We use the same idea with a 5 x 10 grid (m = 50).
GRID_ROWS = 5   # across the width  (y)
GRID_COLS = 10  # along the length (x)
N_ZONES = GRID_ROWS * GRID_COLS

ZONE_LABELS = []
for _r in range(GRID_ROWS):
    for _c in range(GRID_COLS):
        ZONE_LABELS.append(f"{_r}{_c}")  # row-column id

# ---- Event / analysis constants -----------------------------------------
# A possession ends when the ball changes team, a shot is taken, the period
# ends, or the chain of passes is broken. A turnover is specifically the case
# where the opponent wins the ball as a direct consequence of a pass.
TURNOVER_WINDOW = 3   # events after a pass in which a turnover may occur

SEED = 42

# ---- Poster palette (matches researchposter.cls defaults) ----------------
ACCENT = "#006F94"    # main colour, used for our contribution
SECOND = "#C2500C"    # secondary series / warnings
INK = "#18181C"
SOFT = "#5C5C62"
LINE = "#C8C8CC"
GREY = "#A4A4A8"

# One poster column is 10.8 inches wide, so figures can be sized in inches and
# the font sizes print as set.
FIGURE_WIDTH = 10.8


def zone_of(x: float | None, y: float | None) -> int | None:
    """Return the pitch-zone index (row-major, 5 x 10) of a location."""
    if x is None or y is None:
        return None
    if not (0 <= x <= PITCH_LENGTH and 0 <= y <= PITCH_WIDTH):
        return None
    col = min(int(x / (PITCH_LENGTH / GRID_COLS)), GRID_COLS - 1)
    row = min(int((PITCH_WIDTH - y) / (PITCH_WIDTH / GRID_ROWS)), GRID_ROWS - 1)
    return row * GRID_COLS + col


def zone_label(zone: int | None) -> str:
    if zone is None:
        return "NA"
    return ZONE_LABELS[zone]


def zone_centre(zone: int) -> tuple[float, float]:
    """Centre point of a zone, used to place network nodes on the pitch."""
    row, col = divmod(zone, GRID_COLS)
    x = (col + 0.5) * (PITCH_LENGTH / GRID_COLS)
    y = PITCH_WIDTH - (row + 0.5) * (PITCH_WIDTH / GRID_ROWS)
    return x, y


def distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def forward_progress(x1: float, x2: float) -> float:
    """Signed advance towards the attacked goal (positive = forward)."""
    return x2 - x1


def pass_direction(x1: float, y1: float, x2: float, y2: float) -> str:
    """Coarse directional label of a pass relative to the attacking direction."""
    dx = forward_progress(x1, x2)
    dy = y2 - y1
    if dx > 15:
        return "forward"
    if dx < -15:
        return "backward"
    if abs(dy) > 25 and abs(dx) <= 15:
        return "lateral"
    return "square"


def save_json(obj, name: str) -> Path:
    path = OUTPUT_DIR / name
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path
