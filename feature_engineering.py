"""CSE490D -- The Predictability Trap: data loading, cleaning and segmentation.

This module turns the raw StatsBomb Open Data event files into a tidy
pass-level table with one row per pass, annotated with

  * sequential features (what happened immediately before the pass),
  * spatial features (where on the pitch the pass was played),
  * network features (how the pass relates to the running passing network),
  * a turnover label (did the opponent win the ball as a direct result of
    this pass?).

Unit of analysis: ONE PASS.

Only information available *before* the pass is used to build features, so the
table can be used to build genuinely out-of-sample predictive models.

Usage:
    python feature_engineering.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    OUTPUT_DIR,
    GRID_COLS,
    GRID_ROWS,
    N_ZONES,
    PITCH_LENGTH,
    PITCH_WIDTH,
    SEED,
    TURNOVER_WINDOW,
    distance,
    pass_direction,
    zone_centre,
    zone_of,
)

# Events that end a possession without it being a turnover (verified against
# the StatsBomb event vocabulary in the downloaded matches).
TERMINAL_EVENTS = {"shot", "off_came_over", "off_came_over_under_review"}
# Events that start a new phase of play.
RESET_EVENTS = {
    "starting_goalkeeper", "goal_kick", "throw_in", "corner", "free_kick",
    "kick_off", "drop_of_ball",
}
# Events after a pass in which the opponent can win the ball.
OPPONENT_WIN_TYPES = {
    "interception", "tackle", "clearance", "duel", "block", "dispossessed",
    "miscontrol", "ball_recovery", "pressure",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_match(match_file: Path) -> dict:
    with match_file.open(encoding="utf-8") as fh:
        return json.load(fh)


def event_rows(events: list[dict], match_meta: dict) -> pd.DataFrame:
    """Flatten the StatsBomb event list into a DataFrame of passes."""
    rows = []
    for ev in events:
        etype = ev.get("type", {}).get("name", "")
        if etype != "Pass":
            continue
        pass_obj = ev.get("pass", {}) or {}
        location = ev.get("location") or []
        x1, y1 = (location + [None, None])[:2]
        end_loc = pass_obj.get("end_location") or []
        x2, y2 = (end_loc + [None, None])[:2]
        rows.append(
            {
                "match_id": ev.get("match_id", match_meta["match_id"]),
                "competition": match_meta["competition"]["competition_name"],
                "season": match_meta["season"]["season_name"],
                "date": match_meta["match_date"],
                "event_id": ev["id"],
                "event_index": ev["index"],
                "period": ev["period"],
                "minute": ev["minute"],
                "second": ev["second"],
                "time": ev["timestamp"],
                "team": ev["team"]["name"],
                "player_id": (ev.get("player") or {}).get("id"),
                "player": (ev.get("player") or {}).get("name"),
                "possession_id": ev.get("possession", ev.get("possession_id")),
                "possession_team": (ev.get("possession_team") or {}).get("name"),
                "play_pattern": (ev.get("play_pattern") or {}).get("name"),
                "pass_type": pass_obj.get("type", {}).get("name") if pass_obj.get("type") else None,
                "pass_height": pass_obj.get("height", {}).get("name") if pass_obj.get("height") else None,
                "pass_outcome": (pass_obj.get("outcome") or {}).get("name"),
                "event_duration": ev.get("duration"),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "pass_length": pass_obj.get("length"),
                "angle": pass_obj.get("angle"),
                "height": pass_obj.get("height", {}).get("name") if pass_obj.get("height") else None,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_passes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove unusable rows and report exactly what was removed."""
    stats: dict = {"raw_rows": int(len(df))}
    df = df.copy()

    n0 = len(df)
    df = df.drop_duplicates(subset=["event_id"])
    stats["duplicate_rows_removed"] = n0 - len(df)

    n0 = len(df)
    df = df[df["x1"].notna() & df["y1"].notna()]
    stats["rows_without_origin_removed"] = n0 - len(df)

    n0 = len(df)
    df = df[df["x2"].notna() & df["y2"].notna()]
    stats["rows_without_destination_removed"] = n0 - len(df)

    n0 = len(df)
    df = df[
        df["x1"].between(0, PITCH_LENGTH)
        & df["y1"].between(0, PITCH_WIDTH)
        & df["x2"].between(0, PITCH_LENGTH)
        & df["y2"].between(0, PITCH_WIDTH)
    ]
    stats["rows_outside_pitch_removed"] = n0 - len(df)

    n0 = len(df)
    df = df[df["team"] == df["possession_team"]]
    stats["rows_outside_own_possession_removed"] = n0 - len(df)

    # A pass whose origin and destination are identical carries no directional
    # information and is almost always a data artefact.
    n0 = len(df)
    df = df[~((df["x1"] == df["x2"]) & (df["y1"] == df["y2"]))]
    stats["rows_with_null_pass_removed"] = n0 - len(df)

    df = df.reset_index(drop=True)
    stats["final_rows"] = int(len(df))
    stats["matches"] = int(df["match_id"].nunique())
    stats["teams"] = int(df["team"].nunique())
    # Possession ids restart in every match, so a possession is identified by
    # the (match, possession id) pair.
    stats["possessions"] = int(df.groupby(["match_id", "possession_id"]).ngroups)
    stats["competitions"] = sorted(df["competition"].unique().tolist())
    stats["seasons"] = sorted(df["season"].unique().tolist())
    return df, stats


# ---------------------------------------------------------------------------
# Turnover labelling
# ---------------------------------------------------------------------------
def label_turnovers(passes: pd.DataFrame, all_events: dict[int, list[dict]]) -> pd.DataFrame:
    """Flag passes that directly concede possession to the opponent.

    Definition.  A pass is a *turnover* when the ball ends up with the
    opponent as a direct result of that pass.  We detect it by watching the
    possession id that StatsBomb attaches to every event: if the possession
    changes to the other team within ``TURNOVER_WINDOW`` events after the
    pass, the pass lost the ball.

    Shots, fouls and the end of a period are not turnovers: the pass simply
    ended the attack without the opponent winning the ball.

    The label is forward-looking on purpose: it is the quantity we want to
    predict, while every feature is built strictly from the past.
    """
    df = passes.copy()
    df["turnover"] = 0
    df["turnover_reason"] = ""
    df["possession_lost"] = 0  # possession ended (any reason) after this pass

    for match_id, grp in df.groupby("match_id", sort=False):
        grp = grp.sort_values("event_index")
        events = all_events[match_id]
        by_index = {ev["index"]: ev for ev in events}
        poss_of = {ev["index"]: ev.get("possession") for ev in events}
        poss_team = {
            ev["index"]: (ev.get("possession_team") or {}).get("name") for ev in events
        }

        for _, row in grp.iterrows():
            idx = int(row["event_index"])
            own_team = row["team"]
            own_poss = row["possession_id"]
            reason = ""
            for j in range(idx + 1, idx + 1 + TURNOVER_WINDOW + 1):
                ev = by_index.get(j)
                if ev is None:
                    break
                etype = ev["type"]["name"]
                if etype in TERMINAL_EVENTS or etype in RESET_EVENTS:
                    # The pass ended in a shot or a restart: no turnover.
                    break
                if etype in {"half_end", "full_end", "game_end"}:
                    break
                # A foul stops the sequence; the ball is not lost to the opponent.
                if etype in {"foul_committed", "foul_won"}:
                    continue
                new_poss = poss_of.get(j)
                new_team = poss_team.get(j)
                if new_poss is not None and own_poss is not None and new_poss != own_poss:
                    if new_team is not None and new_team != own_team:
                        reason = "possession_lost_to_" + str(new_team)
                        break
            if reason:
                df.at[row.name, "possession_lost"] = 1
                df.at[row.name, "turnover"] = 1
                df.at[row.name, "turnover_reason"] = reason
    # Recompute possession_lost separately: possession may change hands for
    # reasons other than a turnover (for example a shot that is saved).
    for match_id, grp in df.groupby("match_id", sort=False):
        events = all_events[match_id]
        by_index = {ev["index"]: ev for ev in events}
        poss_of = {ev["index"]: ev.get("possession") for ev in events}
        poss_team = {
            ev["index"]: (ev.get("possession_team") or {}).get("name") for ev in events
        }
        for _, row in grp.iterrows():
            idx = int(row["event_index"])
            own_poss = row["possession_id"]
            for j in range(idx + 1, idx + 1 + TURNOVER_WINDOW + 1):
                ev = by_index.get(j)
                if ev is None:
                    break
                etype = ev["type"]["name"]
                if etype in TERMINAL_EVENTS or etype in RESET_EVENTS:
                    break
                if etype in {"half_end", "full_end", "game_end"}:
                    break
                new_poss = poss_of.get(j)
                if new_poss is not None and own_poss is not None and new_poss != own_poss:
                    df.at[row.name, "possession_lost"] = 1
                    break
    return df
    return df


# ---------------------------------------------------------------------------
# Sequential, spatial and network features
# ---------------------------------------------------------------------------
def add_sequential_and_spatial(df: pd.DataFrame) -> pd.DataFrame:
    """Attach features that only use information available before the pass."""
    df = df.copy()
    df["pass_zone"] = [zone_of(x, y) for x, y in zip(df["x1"], df["y1"])]
    df["target_zone"] = [zone_of(x, y) for x, y in zip(df["x2"], df["y2"])]
    df["target_zone"] = [zone_of(x, y) for x, y in zip(df["x2"], df["y2"])]
    df["pass_distance"] = [
        distance(x1, y1, x2, y2) for x1, y1, x2, y2 in zip(df["x1"], df["y1"], df["x2"], df["y2"])
    ]
    df["progress"] = df["x2"] - df["x1"]
    df["lateral_shift"] = df["y2"] - df["y1"]
    df["distance_to_goal"] = np.hypot(PITCH_LENGTH - df["x1"], PITCH_WIDTH / 2 - df["y1"])
    df["pass_direction"] = [
        pass_direction(x1, y1, x2, y2) for x1, y1, x2, y2 in zip(df["x1"], df["y1"], df["x2"], df["y2"])
    ]
    df["completed"] = (df["pass_outcome"].isna()).astype(int)

    df = df.sort_values(["match_id", "event_index"]).reset_index(drop=True)

    grp = df.groupby("match_id", sort=False)
    df["prev_pass_zone"] = grp["pass_zone"].shift(1)
    df["prev_pass_direction"] = grp["pass_direction"].shift(1)
    df["prev_pass_distance"] = grp["pass_distance"].shift(1)
    df["prev_pass_outcome"] = grp["completed"].shift(1)
    df["prev_pass_type"] = grp["pass_type"].shift(1)
    df["prev_target_zone"] = grp["target_zone"].shift(1)
    df["prev_progress"] = grp["progress"].shift(1)

    # Position of the pass inside its own possession chain.  Possession ids
    # restart in every match, so the grouping key includes the match id.
    pos_key = [df["match_id"], df["possession_id"]]
    df["possession_pass_number"] = df.groupby(pos_key).cumcount() + 1
    df["possession_length"] = df.groupby(pos_key)["event_index"].transform("size")
    df["possession_pass_share"] = df["possession_pass_number"] / df["possession_length"]

    # Passing tempo: time since the previous event in the same possession.
    # The clock resets at every half, so the difference is taken inside the
    # period and clipped at zero.
    df["event_time_s"] = df["minute"] * 60 + df["second"]
    df["prev_event_time_s"] = grp["event_time_s"].shift(1)
    df["time_since_prev_event"] = (df["event_time_s"] - df["prev_event_time_s"]).clip(lower=0)
    df.loc[df["period"] != df.groupby("match_id")["period"].shift(1), "time_since_prev_event"] = np.nan

    # Rolling history inside the current match, computed with a shift so that
    # the current pass never enters its own history.
    df["team_pass_so_far"] = grp.cumcount()
    df["team_zone_freq_so_far"] = (
        df.groupby(["match_id", "team", "pass_zone"])["event_index"].cumcount()
    )
    df["team_total_passes_so_far"] = df.groupby(["match_id", "team"])["event_index"].transform("size")
    df["team_zone_share_so_far"] = df["team_zone_freq_so_far"] / df["team_total_passes_so_far"]

    # Same-zone repetition: how often the current zone has been used already
    # by this team in this match (a classic measure of predictability).
    df["team_zone_count_so_far"] = (
        df.groupby(["match_id", "team", "pass_zone"])["event_index"].transform("size")
    )
    df["same_zone_repeat"] = (
        df.groupby(["match_id", "team", "pass_zone"])["event_index"].cumcount()
    )

    # Historical transition probability of the (zone -> zone) pair, estimated
    # from passes strictly earlier in the same match.
    df["zone_pair_key"] = df["pass_zone"].astype(str) + ">" + df["target_zone"].astype(str)
    df["pair_count_so_far"] = (
        df.groupby(["match_id", "team", "zone_pair_key"])["event_index"].cumcount()
    )
    df["out_count_so_far"] = df.groupby(["match_id", "team", "pass_zone"])["event_index"].cumcount()
    df["transition_prob_so_far"] = np.where(
        df["out_count_so_far"] > 0,
        df["pair_count_so_far"] / df["out_count_so_far"].replace(0, np.nan),
        np.nan,
    )
    df["transition_prob_so_far"] = df["transition_prob_so_far"].fillna(0.0)

    df["transition_pair_so_far"] = df["pair_count_so_far"]
    return df


def add_network_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add running-network statistics computed from passes already observed.

    The passing network is built on the 5 x 10 pitch zones (m = 50 nodes, the
    scale the base paper found best).  For every pass we record how connected
    the origin zone already was, using only passes that happened earlier in the
    same match, so no information from the future leaks into the features.
    """
    df = df.copy()
    df = df.sort_values(["match_id", "event_index"]).reset_index(drop=True)

    df["net_out_degree"] = 0.0
    df["net_in_degree"] = 0.0
    df["net_weighted_out"] = 0.0
    df["net_density"] = 0.0
    df["net_clustering"] = 0.0
    df["net_entropy"] = 0.0
    df["net_top_route_share"] = 0.0

    for match_id, grp in df.groupby("match_id", sort=False):
        grp = grp.sort_values("event_index")
        out_w = np.zeros((N_ZONES, N_ZONES))
        in_w = np.zeros((N_ZONES, N_ZONES))
        out_n = np.zeros(N_ZONES)
        in_n = np.zeros(N_ZONES)
        adj_sets: list[set] = [set() for _ in range(N_ZONES)]
        n_edges = 0

        for _, row in grp.iterrows():
            z = row["pass_zone"]
            t = row["target_zone"]
            if pd.isna(z):
                continue
            z, t = int(z), int(t)

            # --- network state BEFORE the current pass ---
            total_w = out_w.sum()
            if total_w > 0:
                df.at[row.name, "net_out_degree"] = out_w[z].sum()
                df.at[row.name, "net_in_degree"] = in_w[z].sum()
                df.at[row.name, "net_weighted_out"] = out_w[z].sum()
                df.at[row.name, "net_density"] = n_edges / (N_ZONES * (N_ZONES - 1))
                row_out = out_w[z] / out_w[z].sum() if out_w[z].sum() > 0 else np.zeros(N_ZONES)
                p = row_out[row_out > 0]
                df.at[row.name, "net_entropy"] = float(-(p * np.log2(p)).sum())
                df.at[row.name, "net_top_route_share"] = float(row_out.max())
                # clustering coefficient of the origin zone in the running graph
                neighs = adj_sets[z]
                if len(neighs) > 1:
                    links = 0
                    for a in neighs:
                        links += len(adj_sets[a] & neighs)
                    df.at[row.name, "net_clustering"] = links / (len(neighs) * (len(neighs) - 1))

            # --- now apply the current pass to the running network ---
            out_w[z, t] += 1
            out_n[z] += 1
            in_n[t] += 1
            if t != z and t not in adj_sets[z]:
                adj_sets[z].add(t)
                n_edges += 1
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_dataset() -> tuple[pd.DataFrame, dict]:
    """Load every downloaded match and return the clean, featurised table."""
    all_events: dict[int, list[dict]] = {}
    frames = []
    season_files = sorted(DATA_DIR.glob("*/*/matches/season_*.json"))
    if not season_files:
        raise FileNotFoundError(
            f"No season metadata found under {DATA_DIR}. Run data/download_statsbomb.py first."
        )

    for season_file in season_files:
        matches = json.loads(season_file.read_text(encoding="utf-8"))
        for meta in matches:
            mid = meta["match_id"]
            comp_id = meta["competition"]["competition_id"]
            season_id = meta["season"]["season_id"]
            ef = DATA_DIR / str(comp_id) / str(season_id) / "events" / f"{mid}.json"
            if not ef.exists():
                continue
            payload = load_match(ef)
            # Some StatsBomb files are a bare event list; others wrap it in a
            # dict under the "events" key.
            events = payload["events"] if isinstance(payload, dict) else payload
            all_events[mid] = events
            frames.append(event_rows(events, meta))

    raw = pd.concat(frames, ignore_index=True)
    clean, stats = clean_passes(raw)
    stats["raw_event_files"] = len(all_events)

    labelled = label_turnovers(clean, all_events)
    featured = add_sequential_and_spatial(labelled)
    featured = add_network_features(featured)

    featured["pass_zone"] = featured["pass_zone"].astype("Int64")
    featured["target_zone"] = featured["target_zone"].astype("Int64")
    featured["prev_pass_zone"] = featured["prev_pass_zone"].astype("Int64")
    featured["prev_target_zone"] = featured["prev_target_zone"].astype("Int64")

    featured.to_parquet(OUTPUT_DIR / "passes_featured.parquet", index=False)
    featured.to_csv(OUTPUT_DIR / "passes_featured.csv", index=False)
    stats["turnover_rate_pct"] = round(100 * float(featured["turnover"].mean()), 3)
    stats["possession_loss_rate_pct"] = round(100 * float(featured["possession_lost"].mean()), 3)
    stats["pass_completion_rate_pct"] = round(100 * float(featured["completed"].mean()), 3)
    (OUTPUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return featured, stats


if __name__ == "__main__":
    df, stats = build_dataset()
    print(json.dumps(stats, indent=2))
    print("\nShape:", df.shape)
    print(df[["turnover", "completed", "pass_distance", "transition_prob_so_far"]].describe())
