"""
Fetch all 149 official StatsBomb Open Data full-match event streams across:
  - FIFA World Cup 2022 (comp=43, season=106 -> 64 matches)
  - UEFA Euro 2024 (comp=55, season=282 -> 51 matches)
  - Bundesliga 2023/24 Invincible Bayer Leverkusen (comp=9, season=281 -> 34 matches)

Outputs compact normalized event table (~500K+ real events) for BOTH:
  - football-vaep-xt-action-valuation/data/raw/statsbomb_events_149_matches.csv
  - football-pressing-tactical-intelligence/data/raw/statsbomb_events_149_matches.csv
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "data" / "raw" / "statsbomb_events_149_matches.csv"
MIRROR_CSV = ROOT.parent / "football-pressing-tactical-intelligence" / "data" / "raw" / "statsbomb_events_149_matches.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
MIRROR_CSV.parent.mkdir(parents=True, exist_ok=True)

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMP_SEASONS = [
    (43, 106, "World Cup 2022"),
    (55, 282, "UEFA Euro 2024"),
    (9,  281, "Bundesliga 2023/24"),
]

KEEP_TYPES = {
    "Pass", "Carry", "Shot", "Dribble", "Duel", "Interception",
    "Pressure", "Ball Recovery", "Clearance", "Block", "Dispossessed",
    "Miscontrol", "Foul Committed", "Ball Receipt*",
}


import time

CACHE_DIR = ROOT / "data" / "raw" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str, cache_key: str | None = None):
    if cache_key:
        cp = CACHE_DIR / f"{cache_key}.json"
        if cp.exists() and cp.stat().st_size > 100:
            return json.loads(cp.read_text(encoding="utf-8"))
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MostafaSaad-FootballLab/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                txt = resp.read().decode("utf-8")
            if cache_key:
                (CACHE_DIR / f"{cache_key}.json").write_text(txt, encoding="utf-8")
            return json.loads(txt)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))


def parse_match(match_meta: dict, comp_label: str) -> list[dict]:
    mid = match_meta["match_id"]
    mdate = match_meta.get("match_date", "")
    home_team = match_meta["home_team"]["home_team_name"]
    away_team = match_meta["away_team"]["away_team_name"]
    home_score = match_meta.get("home_score", 0)
    away_score = match_meta.get("away_score", 0)

    events = fetch_json(f"{BASE}/events/{mid}.json", cache_key=f"ev_{mid}")
    rows = []
    for ev in events:
        etype = ev.get("type", {}).get("name", "")
        if etype not in KEEP_TYPES:
            continue
        loc = ev.get("location")
        if not loc or len(loc) < 2:
            continue
        x, y = float(loc[0]), float(loc[1])
        end_x, end_y = x, y
        outcome = "Complete"
        body_part = ""
        pass_height = ""
        pass_type = ""
        pass_length = 0.0
        pass_angle = 0.0
        is_cross = 0
        is_through = 0
        is_switch = 0
        shot_xg = 0.0
        is_goal = 0
        counterpress = int(bool(ev.get("counterpress", False)))
        under_pressure = int(bool(ev.get("under_pressure", False)))
        play_pattern = ev.get("play_pattern", {}).get("name", "Regular Play")

        if etype == "Pass":
            p = ev.get("pass", {})
            el = p.get("end_location")
            if el and len(el) >= 2:
                end_x, end_y = float(el[0]), float(el[1])
            outcome = p.get("outcome", {}).get("name", "Complete")
            body_part = p.get("body_part", {}).get("name", "")
            pass_height = p.get("height", {}).get("name", "")
            pass_type = p.get("type", {}).get("name", "Open Play")
            pass_length = float(p.get("length", 0.0))
            pass_angle = float(p.get("angle", 0.0))
            is_cross = int(bool(p.get("cross", False)))
            is_through = int(bool(p.get("through_ball", False)))
            is_switch = int(bool(p.get("switch", False)))
        elif etype == "Carry":
            c = ev.get("carry", {})
            el = c.get("end_location")
            if el and len(el) >= 2:
                end_x, end_y = float(el[0]), float(el[1])
        elif etype == "Shot":
            s = ev.get("shot", {})
            el = s.get("end_location")
            if el and len(el) >= 2:
                end_x, end_y = float(el[0]), float(el[1])
            outcome = s.get("outcome", {}).get("name", "")
            body_part = s.get("body_part", {}).get("name", "")
            shot_xg = float(s.get("statsbomb_xg", 0.0))
            is_goal = int(outcome == "Goal")
        elif etype == "Dribble":
            d = ev.get("dribble", {})
            outcome = d.get("outcome", {}).get("name", "")
        elif etype == "Duel":
            du = ev.get("duel", {})
            outcome = du.get("outcome", {}).get("name", "")
        elif etype == "Interception":
            ic = ev.get("interception", {})
            outcome = ic.get("outcome", {}).get("name", "")
        elif etype == "Ball Receipt*":
            br = ev.get("ball_receipt", {})
            outcome = br.get("outcome", {}).get("name", "Complete")

        team_name = ev.get("team", {}).get("name", "")
        opp_team = away_team if team_name == home_team else home_team
        player = ev.get("player", {})
        pos_name = ev.get("position", {}).get("name", "")
        ts = str(ev.get("timestamp", "00:00:00"))
        parts = ts.split(":")
        sec_in_period = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]) if len(parts) == 3 else 0.0

        rows.append({
            "match_id": mid,
            "competition": comp_label,
            "match_date": mdate,
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "event_index": int(ev.get("index", 0)),
            "period": int(ev.get("period", 1)),
            "minute": int(ev.get("minute", 0)),
            "second": int(ev.get("second", 0)),
            "sec_in_period": round(sec_in_period, 2),
            "possession": int(ev.get("possession", 0)),
            "possession_team": ev.get("possession_team", {}).get("name", ""),
            "team": team_name,
            "opponent": opp_team,
            "player_id": int(player.get("id", 0)) if player else 0,
            "player_name": player.get("name", "") if player else "",
            "position": pos_name,
            "event_type": etype,
            "play_pattern": play_pattern,
            "x": round(x, 2),
            "y": round(y, 2),
            "end_x": round(end_x, 2),
            "end_y": round(end_y, 2),
            "outcome": outcome,
            "body_part": body_part,
            "pass_height": pass_height,
            "pass_type": pass_type,
            "pass_length": round(pass_length, 2),
            "pass_angle": round(pass_angle, 3),
            "is_cross": is_cross,
            "is_through": is_through,
            "is_switch": is_switch,
            "under_pressure": under_pressure,
            "counterpress": counterpress,
            "shot_xg": round(shot_xg, 5),
            "is_goal": is_goal,
        })
    return rows


def main():
    match_tasks = []
    for cid, sid, label in COMP_SEASONS:
        matches = fetch_json(f"{BASE}/matches/{cid}/{sid}.json")
        print(f"Loaded {len(matches)} matches for {label}")
        for m in matches:
            match_tasks.append((m, label))

    print(f"Downloading full event streams for {len(match_tasks)} official StatsBomb matches...")
    all_rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(parse_match, m, lbl): m["match_id"] for m, lbl in match_tasks}
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.extend(res)
            done += 1
            if done % 30 == 0 or done == len(match_tasks):
                print(f"  Completed {done}/{len(match_tasks)} matches ({len(all_rows):,} events)")

    df = pd.DataFrame(all_rows).sort_values(["match_id", "event_index"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    shutil.copy2(OUT_CSV, MIRROR_CSV)
    print(f"\nSaved {len(df):,} official StatsBomb events across {df['match_id'].nunique()} matches ->")
    print(f"  1) {OUT_CSV} ({OUT_CSV.stat().st_size / 1e6:.1f} MB)")
    print(f"  2) {MIRROR_CSV}")
    print(df["event_type"].value_counts().head(12))


if __name__ == "__main__":
    main()
