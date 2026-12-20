"""Flatten StatsBomb open-data event files into analysis-ready tables.

Usage: python src/build_dataset.py <statsbomb_data_dir> <out_dir>

<statsbomb_data_dir> holds matches_7_27.json and events/<match_id>.json
(Ligue 1 2015/16 from https://github.com/statsbomb/open-data).

Outputs (parquet + one DuckDB file so everything can be queried with SQL):
  events        one row per on-ball event with the fields the analysis needs
  player_match  minutes played per player per match, with position
  team_match    pass share (possession proxy) per team per match
  dq_report     data-quality checks; the build fails if a hard check fails
"""
import json
import sys
from collections import Counter
from pathlib import Path

import duckdb
import pandas as pd

SET_PIECE_PASS = {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}
RED_CARDS = {"Red Card", "Second Yellow"}


def loc(e, key="location"):
    v = e.get(key)
    return (v[0], v[1]) if v else (None, None)


def t(e):
    return e["minute"] + e["second"] / 60


def parse_match(match_id, events):
    rows, starters, subs_off, subs_on, reds = [], {}, {}, {}, {}
    positions = {}  # player_id -> Counter(position -> events)
    end_time = max(t(e) for e in events if e["period"] <= 2)
    teams = {}
    for e in events:
        typ = e["type"]["name"]
        team = e["team"]["name"]
        teams.setdefault(team, e["team"]["id"])
        if typ == "Starting XI":
            for p in e["tactics"]["lineup"]:
                starters[p["player"]["id"]] = (p["player"]["name"], team, p["position"]["name"])
            continue
        if e["period"] > 2:  # ignore extra time / shoot-outs (none in league play)
            continue
        pid = e.get("player", {}).get("id")
        if typ == "Substitution":
            subs_off[pid] = t(e)
            r = e["substitution"]["replacement"]
            subs_on[r["id"]] = (r["name"], team, t(e), e.get("position", {}).get("name"))
        for k in ("foul_committed", "bad_behaviour"):
            card = e.get(k, {}).get("card", {}).get("name")
            if card in RED_CARDS:
                reds[pid] = t(e)
        if pid and "position" in e:
            positions.setdefault(pid, Counter())[e["position"]["name"]] += 1

        x, y = loc(e)
        ex = ey = None
        rec = {
            "match_id": match_id, "idx": e["index"], "period": e["period"], "t": t(e),
            "type": typ, "team": team, "possession_team": e["possession_team"]["name"],
            "possession": e["possession"], "play_pattern": e["play_pattern"]["name"],
            "player_id": pid, "player": e.get("player", {}).get("name"),
            "x": x, "y": y, "under_pressure": bool(e.get("under_pressure")),
            "complete": None, "open_play": None, "xg": None, "goal": None,
            "shot_assist": False, "assisted_shot_id": None, "id": e["id"],
            "duel_type": None, "won": None,
        }
        if typ == "Pass":
            p = e["pass"]
            ex, ey = p["end_location"]
            rec["complete"] = "outcome" not in p
            rec["open_play"] = p.get("type", {}).get("name") not in SET_PIECE_PASS
            rec["shot_assist"] = bool(p.get("shot_assist") or p.get("goal_assist"))
            rec["assisted_shot_id"] = p.get("assisted_shot_id")
        elif typ == "Carry":
            ex, ey = e["carry"]["end_location"]
            rec["complete"], rec["open_play"] = True, True
        elif typ == "Shot":
            s = e["shot"]
            rec["xg"] = s.get("statsbomb_xg", 0.0)
            rec["goal"] = s["outcome"]["name"] == "Goal"
            rec["open_play"] = s["type"]["name"] == "Open Play"
        elif typ == "Duel":
            rec["duel_type"] = e["duel"]["type"]["name"]
            out = e["duel"].get("outcome", {}).get("name", "")
            rec["won"] = out in {"Won", "Success", "Success In Play", "Success Out"}
        elif typ == "Interception":
            out = e["interception"]["outcome"]["name"]
            rec["won"] = out in {"Won", "Success", "Success In Play", "Success Out"}
        rec["end_x"], rec["end_y"] = ex, ey
        rows.append(rec)

    pm = []
    for pid, (name, team, pos) in starters.items():
        start, end = 0.0, min(subs_off.get(pid, end_time), reds.get(pid, end_time))
        pm.append((match_id, pid, name, team, start, end))
    for pid, (name, team, start, pos) in subs_on.items():
        end = min(subs_off.get(pid, end_time), reds.get(pid, end_time))
        pm.append((match_id, pid, name, team, start, end))
    pm = pd.DataFrame(pm, columns=["match_id", "player_id", "player", "team", "on", "off"])
    pm["minutes"] = (pm["off"] - pm["on"]).clip(lower=0)
    pm["position"] = pm["player_id"].map(
        lambda p: positions[p].most_common(1)[0][0] if p in positions else None)
    return rows, pm, list(teams.items())


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matches = json.load(open(data_dir / "matches_7_27.json"))
    all_rows, all_pm, dq = [], [], []
    for m in matches:
        f = data_dir / "events" / f"{m['match_id']}.json"
        ev = json.load(open(f))
        rows, pm, teams = parse_match(m["match_id"], ev)
        all_rows += rows
        all_pm.append(pm)
        # per-match checks
        # compare by team id: event files and the match list sometimes spell names differently
        name_to_id = dict(teams)
        goals_events = Counter(name_to_id[r["team"]] for r in rows if r["type"] == "Shot" and r["goal"])
        og = Counter(name_to_id[r["team"]] for r in rows if r["type"] == "Own Goal For")
        home, away = m["home_team"]["home_team_id"], m["away_team"]["away_team_id"]
        dq.append({
            "match_id": m["match_id"],
            "score_matches_events": goals_events[home] + og[home] == m["home_score"]
            and goals_events[away] + og[away] == m["away_score"],
            "starters_22": int((pm["on"] == 0).sum()) == 22,
        })

    events = pd.DataFrame(all_rows)
    pm = pd.concat(all_pm, ignore_index=True)
    passes = events[events["type"] == "Pass"].groupby(["match_id", "team"]).size()
    tm = passes.rename("passes").reset_index()
    tm["pass_share"] = tm["passes"] / tm.groupby("match_id")["passes"].transform("sum")
    dq = pd.DataFrame(dq)

    checks = {
        "matches loaded": len(matches),
        "events": len(events),
        "matches whose event goals equal the final score": int(dq["score_matches_events"].sum()),
        "matches with 22 starters": int(dq["starters_22"].sum()),
        "passes/carries missing end location": int(events.loc[events["type"].isin(["Pass", "Carry"]), "end_x"].isna().sum()),
        "player-matches with negative or >100 minutes": int(((pm["minutes"] < 0) | (pm["minutes"] > 100)).sum()),
        "duplicate event ids": int(events["id"].duplicated().sum()),
    }
    for k, v in checks.items():
        print(f"{k:55s} {v}")
    assert checks["duplicate event ids"] == 0
    assert checks["passes/carries missing end location"] == 0
    assert checks["matches with 22 starters"] == len(matches)
    assert checks["matches whose event goals equal the final score"] == len(matches)

    events.to_parquet(out_dir / "events.parquet", index=False)
    pm.to_parquet(out_dir / "player_match.parquet", index=False)
    tm.to_parquet(out_dir / "team_match.parquet", index=False)
    pd.Series(checks).to_csv(out_dir / "dq_report.csv", header=["value"])
    con = duckdb.connect(str(out_dir / "ligue1_2015_16.duckdb"))
    for name in ("events", "player_match", "team_match"):
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_parquet('{out_dir / (name + '.parquet')}')")
    con.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
