# ---------------------------------------------------------------------------
# _regen_fig4.py -- regenerate only Figure 4 (turnover rate by pitch zone).
#
# Figure 4 is the one EDA figure whose value labels collided when the
# figure was scaled down for the poster, so the labels are rotated.
# This script regenerates that single figure from the authoritative
# feature table; all other figures are left untouched.
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import eda_analysis as eda

df = eda.load()
print("Loaded", df.shape)

zones = eda.fig_turnover_by_zone(df)
print("figure 4 regenerated")
print(zones.head(12))
