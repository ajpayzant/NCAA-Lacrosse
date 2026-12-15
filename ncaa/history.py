"""Merge the school-site archive (archive/clean, built by archive/build.py) into the lake.

What it contributes
  * Player box scores before ncaa.com's (2012-2021): one box score per game (home school's preferred, else the one
    whose goals match the final score), in the lake's player_games schema, with exact goalie seconds.
  * Team stats for those games: faceoffs, clears, extra-man, saves (team_games schema columns).
  * Games ncaa.com does not list at all (mostly 2012-16): rows for the games table.
  * For every season (incl. 2022+ ncaa.com games): starter flag + starting position, merged by game/team/name.

Everything here is read-only on archive/clean and returns DataFrames; ncaa.lake decides what to keep.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import FIRST_BOX_SEASON

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "archive" / "clean"


def num_id(gid) -> int:
    """Numeric game id: ncaa.com ids as-is; school-only ids ('school-YYYYMMDD-a-b') -> a stable negative integer, so
    the lake's game_id stays an integer column."""
    s = str(gid)
    if s.lstrip("-").isdigit():
        return int(s)
    import hashlib
    return -int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def available() -> bool:
    return (CLEAN / "sb_games.parquet").exists()


def _load(name: str) -> pd.DataFrame:
    p = CLEAN / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _pair(x):
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", str(x))
    return (int(m.group(1)), int(m.group(2))) if m else (np.nan, np.nan)


def pick_boxes(games: pd.DataFrame) -> pd.DataFrame:
    """One school box score per game: goals agree with the score first, then the home school's own page."""
    g = games[games.game_id.ne("")].copy()
    g["own_home"] = g.owner.eq(g.home)
    g = g.sort_values(["goals_match", "own_home", "n_players"], ascending=False)
    return g.drop_duplicates("game_id")


def player_rows(first_season: int = 2012, last_season: int = FIRST_BOX_SEASON - 1) -> pd.DataFrame:
    """Lake-schema player_games rows for seasons without ncaa.com box scores."""
    G, P, GK = _load("sb_games"), _load("sb_player_games"), _load("sb_goalie_games")
    if G.empty:
        return pd.DataFrame()
    G = G[(G.season >= first_season) & (G.season <= last_season)]
    pick = pick_boxes(G)
    key = set(zip(pick.box_id, pick.owner))
    P = P[np.array([k in key for k in zip(P.box_id, P.owner)], dtype=bool) & P.team.ne("").to_numpy()].copy()
    GK = GK[np.array([k in key for k in zip(GK.box_id, GK.owner)], dtype=bool) & GK.team.ne("").to_numpy()].copy()
    dates = dict(zip(pick.game_id, pick.date))
    gk = GK.groupby(["game_id", "team", "nkey"]).agg(g_sec=("sec", "sum"), sv=("sv", "sum"), ga=("ga", "sum")).reset_index()
    out = P.merge(gk, on=["game_id", "team", "nkey"], how="left")
    # goalies listed only in the goalie table (no field line): add them
    miss = gk.merge(P[["game_id", "team", "nkey"]], on=["game_id", "team", "nkey"], how="left", indicator=True)
    miss = miss[miss._merge == "left_only"].drop(columns="_merge")
    if len(miss):
        nm = GK.drop_duplicates(["game_id", "team", "nkey"]).set_index(["game_id", "team", "nkey"]).name
        miss["name"] = [nm.get(k, "") for k in zip(miss.game_id, miss.team, miss.nkey)]
        out = pd.concat([out, miss], ignore_index=True)
    for c in ["g", "a", "sh", "sog", "gb", "to", "ct", "fow", "foa", "g_sec", "sv", "ga"]:
        out[c] = pd.to_numeric(out.get(c), errors="coerce").fillna(0).astype(int)
    out["starter"] = out.starter.fillna(False).astype(bool)
    out["start_pos"] = out.start_pos.fillna("")
    out["g_start"] = ((out.g_sec > 0) & out.starter).astype(int)
    out["season"] = out.game_id.map(dict(zip(pick.game_id, pick.season))).astype(int)
    out["date"] = out.game_id.map(dates)
    out["played"] = True
    out["pos_raw"] = out.start_pos.map({"G": "G", "D": "D", "A": "A", "M": "M", "LSM": "D", "SSDM": "M", "FO": "M"}).fillna("")
    out["src"] = "school"
    out["pen"] = 0
    out["emo_g"] = 0
    out["sv_box"] = out.sv
    out["game_key"] = out.game_id
    out["game_id"] = out.game_id.map(num_id)
    keep = ["game_id", "game_key", "season", "team", "name", "nkey", "num", "pos_raw", "starter", "start_pos", "played", "g", "a",
            "sh", "sog", "gb", "to", "ct", "pen", "emo_g", "g_sec", "sv", "ga", "g_start", "fow", "foa", "src", "date",
            "sv_box"]
    return out[keep]


def team_rows(first_season: int = 2012, last_season: int = FIRST_BOX_SEASON - 1) -> pd.DataFrame:
    """Per game x team: faceoffs, clears, extra-man, saves from the school box score's team table."""
    G, TP = _load("sb_games"), _load("sb_team_periods")
    if G.empty or TP.empty:
        return pd.DataFrame()
    G = G[(G.season >= first_season) & (G.season <= last_season)]
    pick = pick_boxes(G)
    key = set(zip(pick.box_id, pick.owner))
    TP = TP[np.array([k in key for k in zip(TP.box_id, TP.owner)], dtype=bool)].copy()
    P = _load("sb_player_games")
    P = P[np.array([k in key for k in zip(P.box_id, P.owner)], dtype=bool)]
    lab2team = P[P.team.ne("")].drop_duplicates(["game_id", "team_label"]).set_index(["game_id", "team_label"]).team
    TP["team"] = [lab2team.get(k, "") for k in zip(TP.game_id, TP.team_label)]
    # team-table labels can differ from player-table labels ("Army" vs "Army West Point"): fall back to order
    rows = {}
    for (gid, stat), x in TP.groupby(["game_id", "stat"]):
        teams = list(x.team)
        if "" in teams:
            known = [t for t in teams if t]
            gm = pick[pick.game_id == gid]
            both = [gm.home.iat[0], gm.away.iat[0]] if len(gm) else []
            if len(x) == 2 and len(known) == 1 and both:
                other = next((t for t in both if t != known[0]), "")
                teams = [t if t else other for t in teams]
        for t, tot in zip(teams, x.total):
            if t:
                rows.setdefault((gid, t), {})[stat] = tot
    out = []
    for (gid, t), d in rows.items():
        clr = _pair(d.get("Clears", ""))
        emo = _pair(d.get("Extra Man Opportunities", ""))
        out.append(dict(game_id=gid, team=t, clr=clr[0], clr_att=clr[1], emo_g=emo[0], emo_att=emo[1],
                        fow=pd.to_numeric(d.get("Face Offs"), errors="coerce"),
                        sv_team=pd.to_numeric(d.get("Saves"), errors="coerce")))
    T = pd.DataFrame(out)
    if len(T):    # faceoffs taken = both teams' wins
        tot = T.groupby("game_id").fow.transform("sum")
        T["foa"] = tot
        T["game_id"] = T.game_id.map(num_id)
    return T


def school_only_games() -> pd.DataFrame:
    """Games missing from ncaa.com (game_id 'school-...'), one row each, in the games schema."""
    G = _load("sb_games")
    if G.empty:
        return pd.DataFrame()
    x = pick_boxes(G[G.game_id.str.startswith("school-")])
    x = x[~x.home.str.startswith("nonD1") & ~x.away.str.startswith("nonD1")]
    return pd.DataFrame(dict(game_id=x.game_id.map(num_id), game_key=x.game_id, season=x.season, date=pd.to_datetime(x.date), home=x.home, away=x.away,
                             hg=x.hg, ag=x.ag, start_epoch=0, postseason=False, ncaa_round=0, home_seed="", away_seed="",
                             home_rank="", away_rank="", neutral=False, state="final"))


def starters() -> pd.DataFrame:
    """(game_id, team, nkey) -> starter, start_pos for every school box score (all seasons, deduped)."""
    P = _load("sb_player_games")
    if P.empty:
        return pd.DataFrame(columns=["game_id", "team", "nkey", "starter", "start_pos"])
    P = P[P.team.ne("") & P.game_id.ne("")]
    P = P.sort_values("starter", ascending=False).drop_duplicates(["game_id", "team", "nkey"])
    P = P.assign(game_id=P.game_id.map(num_id))
    return P[["game_id", "team", "nkey", "starter", "start_pos"]]


def goalie_seconds() -> pd.DataFrame:
    """(game_id, team, nkey) -> exact seconds in net from school box scores."""
    GK = _load("sb_goalie_games")
    if GK.empty:
        return pd.DataFrame(columns=["game_id", "team", "nkey", "sec"])
    GK = GK[GK.team.ne("") & GK.game_id.ne("")]
    GK = GK.assign(game_id=GK.game_id.map(num_id))
    return GK.groupby(["game_id", "team", "nkey"]).sec.max().reset_index()


def faceoffs_fill() -> pd.DataFrame:
    """(game_id, team, nkey) -> fow, foa from school box scores, all seasons (fills ncaa.com games whose play-by-play
    has no faceoff lines)."""
    P = _load("sb_player_games")
    if P.empty:
        return pd.DataFrame(columns=["game_id", "team", "nkey", "fow_sb", "foa_sb"])
    P = P[P.team.ne("") & P.game_id.ne("") & (P.foa > 0)]
    P = P.assign(game_id=P.game_id.map(num_id)).drop_duplicates(["game_id", "team", "nkey"])
    return P[["game_id", "team", "nkey", "fow", "foa"]].rename(columns={"fow": "fow_sb", "foa": "foa_sb"})


def team_fill() -> pd.DataFrame:
    """Team clears / extra-man / faceoffs from school box scores for every season (fills ncaa.com gaps)."""
    return team_rows(2012, 2100)


def rosters() -> pd.DataFrame:
    """Season rosters with listed positions (LSM / SSDM / FO included), class, size."""
    return _load("sb_rosters")
