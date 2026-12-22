"""Download StatsBomb Open Data for the competitions used in this study.

Source: https://github.com/statsbomb/open-data
Licence: CC BY-NC-SA 4.0 -- attribution to StatsBomb is required in any reuse.

Repository layout (verified against the live repository):
    data/matches/<competition_id>/<season_id>.json      season index + match metadata
    data/events/<match_id>.json                        one file per match

The base paper (Garrido et al., Sci. Rep. 10:19735, 2020) analysed the
LaLiga 2018/2019 season, so we keep that competition for direct comparability
and add two further competitions for out-of-sample validation.

Usage:
    python data/download_statsbomb.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
DATA_DIR = Path(__file__).resolve().parent

# (competition_id, competition_name, season_id, season_name)
TARGETS = [
    (11, "La Liga", 4, "2018/2019"),
    (11, "La Liga", 90, "2020/2021"),
    (7, "Ligue 1", 235, "2022/2023"),
]


def _get(url: str, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cse490d-poster/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:  # pragma: no cover
            last_err = exc
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"failed to fetch {url}: {last_err}")


def download_competition(comp_id: int, comp_name: str, season_id: int, season_name: str) -> list[dict]:
    comp_dir = DATA_DIR / str(comp_id) / str(season_id)
    events_dir = comp_dir / "events"
    matches_dir = comp_dir / "matches"
    events_dir.mkdir(parents=True, exist_ok=True)
    matches_dir.mkdir(parents=True, exist_ok=True)

    season_file = matches_dir / f"season_{comp_id}_{season_id}.json"
    matches = json.loads(_get(f"{BASE_URL}/matches/{comp_id}/{season_id}.json"))
    season_file.write_text(json.dumps(matches, indent=2), encoding="utf-8")

    n_ok = 0
    for m in matches:
        mid = m["match_id"]
        efile = events_dir / f"{mid}.json"
        if efile.exists() and efile.stat().st_size > 0:
            n_ok += 1
            continue
        try:
            efile.write_bytes(_get(f"{BASE_URL}/events/{mid}.json"))
            n_ok += 1
        except RuntimeError as exc:
            print(f"  ! {mid}: {exc}", file=sys.stderr)
    print(f"{comp_name} {season_name}: {len(matches)} matches, {n_ok} event files", flush=True)
    return matches


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    index_path = DATA_DIR / "competitions.json"
    if not index_path.exists():
        index_path.write_bytes(_get(f"{BASE_URL}/competitions.json"))

    summary = []
    for comp_id, comp_name, season_id, season_name in TARGETS:
        matches = download_competition(comp_id, comp_name, season_id, season_name)
        summary.append(
            {
                "competition_id": comp_id,
                "competition": comp_name,
                "season_id": season_id,
                "season": season_name,
                "matches": len(matches),
                "teams": len(
                    {m["home_team"]["home_team_name"] for m in matches}
                    | {m["away_team"]["away_team_name"] for m in matches}
                ),
            }
        )
    (DATA_DIR / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
