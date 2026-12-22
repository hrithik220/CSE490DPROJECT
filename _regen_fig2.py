# ---------------------------------------------------------------------------
# _regen_fig2.py -- regenerate only Figure 2 (pitch passing network).
#
# The figure title was one long line that ran past the right-hand edge of
# the figure once it was scaled for the poster, so it is now wrapped onto
# two lines.  This script regenerates that single figure from the
# authoritative feature table; all other figures are left untouched.
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import eda_analysis as eda

df = eda.load()
print("Loaded", df.shape)

team, match_id = eda.fig_pitch_network(df)
print("figure 2 regenerated:", team, match_id)
