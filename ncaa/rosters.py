"""Current-season rosters -> data/lake/rosters.parquet.

Source per team (column `source`):
  "school 2027"   the school's athletics-site roster labelled for the current season
  "school (old)"  the site still shows last season's roster: graduating seniors / grad students removed
  "box scores"    no site roster: last season's box-score players minus anyone listed Sr./Gr. last year (unknown
                  class -> kept)
Roster names are matched to player keys by normalised name on the same team, then by unique name anywhere in the last
two seasons (transfer in). Unmatched players are new (freshmen / transfers from outside D1): pid "<team>:<name>".
"""
from __future__ import annotations

import json
import re

import pandas as pd

from .lake import norm
from .paths import CURRENT_SEASON, LAKE, RAW

POS = {"a": "A", "attack": "A", "m": "M", "midfield": "M", "mf": "M", "d": "D", "defense": "D", "lsm": "LSM",
       "ssdm": "SSDM", "dm": "SSDM", "fo": "FO", "fogo": "FO", "faceoff": "FO", "g": "G", "gk": "G", "goalie": "G",
       "goalkeeper": "G", "a/m": "A", "m/a": "M", "d/lsm": "D", "lsm/d": "LSM", "m/fo": "FO", "fo/m": "FO",
       "m/lsm": "LSM", "lsm/m": "LSM", "ssdm/m": "SSDM", "m/ssdm": "SSDM"}
SENIOR = re.compile(r"^(sr|senior|gr|grad|graduate|5th|fifth|r-sr|rs-sr|r-sr\.|sr\.)", re.I)


def yr_code(y: str) -> str:
    y = (y or "").lower().replace(".", "").replace("-", " ").strip()
    if not y:
        return ""
    if y.startswith(("gr", "5th", "fifth", "grad")):
        return "Gr"
    for k, v in [("fr", "Fr"), ("first", "Fr"), ("so", "So"), ("jr", "Jr"), ("jun", "Jr"), ("sr", "Sr"), ("sen", "Sr")]:
        if k in y.split()[-1] or y.split()[-1].startswith(k):
            return v
    return ""


def build(d1: list[str], season: int = CURRENT_SEASON) -> pd.DataFrame:
    pg = pd.read_parquet(LAKE / "player_games.parquet")
    players = pd.read_parquet(LAKE / "players.parquet").set_index("pid")
    recent = pg[pg.season >= season - 2]
    recent = recent.assign(nkey=recent.name.map(norm))
    by_team = recent.groupby(["team", "nkey"]).pid.last()
    by_name = recent.groupby("nkey").pid.unique()
    last_season = pg[pg.season == season - 1]
    rows = []
    for team in d1:
        f = RAW / "rosters" / str(season) / f"{team}.json"
        ro = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        label = ro[0].get("season_label", "") if ro else ""
        src = "school 2027" if ro and str(season) in label else ("school (old)" if ro else "box scores")
        if ro:
            for r in ro:
                yc = yr_code(r.get("year", ""))
                if src == "school (old)" and yc in ("Sr", "Gr"):
                    continue            # last year's seniors / grad students: gone (some return - user can add back)
                nk = norm(r["name"])
                pid = by_team.get((team, nk))
                how = "same team"
                if pid is None:
                    c = by_name.get(nk)
                    if c is not None and len(c) == 1:
                        pid, how = c[0], "transfer"
                if pid is None:
                    pid, how = f"{team}:{nk}", "new"
                p = str(r.get("pos", "")).strip().lower()
                pos = POS.get(p) or POS.get(p.split("/")[0], "")
                if src == "school (old)" and yc:
                    yc = {"Fr": "So", "So": "Jr", "Jr": "Sr"}.get(yc, yc)
                rows.append(dict(team=team, pid=pid, name=r["name"], num=str(r.get("num", "")), pos_listed=pos,
                                 year=yc, height=r.get("height", ""), hometown=r.get("hometown", ""),
                                 prev_school=r.get("school", ""), match=how, source=src))
        else:
            x = last_season[last_season.team == team]
            for pid in x.pid.unique():
                rows.append(dict(team=team, pid=pid, name=players.name.get(pid, pid), num="", pos_listed="",
                                 year="", height="", hometown="", prev_school="", match="same team", source=src))
    R = pd.DataFrame(rows).drop_duplicates(["team", "pid"])
    R["pos"] = R.pos_listed.where(R.pos_listed != "", players.pos.reindex(R.pid).fillna("M").to_numpy())
    # stats position beats listed for G / FO roles the player actually filled
    st = players.pos.reindex(R.pid).to_numpy()
    R.loc[pd.Series(st, index=R.index).isin(["G", "FO"]), "pos"] = pd.Series(st, index=R.index)
    R.to_parquet(LAKE / "rosters.parquet")
    return R
