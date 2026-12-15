"""Cached loaders and derived tables for the NCAA lacrosse Analytics app (everything from data/lake, built by ncaa.lake)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ncaa.brand import COLOR, LOGO, TEAM_NAME, abbr, conf_name, name as team_name  # noqa: E402,F401
from ncaa.paths import CURRENT_SEASON, FIRST_BOX_SEASON, FIRST_PLAYER_SEASON, LAKE  # noqa: E402

POS_NAME = {"A": "Attack", "M": "Midfield", "FO": "Faceoff", "SSDM": "Short-stick d-middie", "LSM": "Long-stick middie",
            "D": "Defence", "G": "Goalie"}
POS_ORDER = {"A": 0, "M": 1, "FO": 2, "SSDM": 3, "LSM": 4, "D": 5, "G": 6}


def season_label(s: int) -> str:
    return str(int(s))


def _ver() -> str:
    p = LAKE / "meta.parquet"
    h = str(p.stat().st_mtime) if p.exists() else "0"
    try:
        import hashlib
        h += hashlib.md5((ROOT / "analytics" / "ratings.py").read_bytes()).hexdigest()[:6]
    except OSError:
        pass
    return h


@st.cache_data(show_spinner="Loading data…")
def _load(name: str, v: str) -> pd.DataFrame:
    p = LAKE / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def lake(name: str) -> pd.DataFrame:
    return _load(name, _ver())


def meta() -> dict:
    m = lake("meta")
    return m.iloc[0].to_dict() if len(m) else {}


@st.cache_data(show_spinner=False)
def _d1_pairs(v: str) -> set:
    """(season, team) pairs that are Division I (flag set in ncaa.lake.d1_flags)."""
    t = _load("team_games", v)
    return set(zip(t[t.d1].season, t[t.d1].team))


@st.cache_data(show_spinner=False)
def _d1(v: str) -> list[str]:
    return sorted({t for _, t in _d1_pairs(v)})


def d1() -> list[str]:
    return _d1(_ver())


@st.cache_data(show_spinner=False)
def _games(v: str) -> pd.DataFrame:
    g = _load("games", v).copy()
    g["date"] = pd.to_datetime(g.date)
    D = _d1_pairs(v)
    keep = [(s_, h) in D and (s_, a) in D for s_, h, a in zip(g.season, g.home, g.away)]
    return g[keep]


def games() -> pd.DataFrame:
    """D1 vs D1 games (scores from 2015)."""
    return _games(_ver())


@st.cache_data(show_spinner=False)
def _players(v: str) -> pd.DataFrame:
    p = _load("players", v).set_index("pid")
    r = _load("rosters", v)
    if len(r):
        r = r.drop_duplicates("pid").set_index("pid")
        for c in ["year", "num", "height", "hometown", "prev_school"]:
            if c in r:
                p[c] = r[c].reindex(p.index)
        p["team_now"] = r.team.reindex(p.index)
    return p


def players() -> pd.DataFrame:
    return _players(_ver())


def name_of(pid) -> str:
    try:
        return str(players().at[pid, "name"])
    except KeyError:
        return str(pid)


@st.cache_data(show_spinner=False)
def _pg(v: str) -> pd.DataFrame:
    pg = _load("player_games", v)
    pg = pg[pg.played].copy()
    pg["pts"] = pg.g + pg.a
    pg["date"] = pd.to_datetime(pg.date)
    return pg


@st.cache_data(show_spinner=False)
def _classes(v: str) -> pd.Series:
    from ncaa import classes as K
    t = K.table(_load("player_games", v), _load("rosters", v))
    return t.set_index(["pid", "season"]).Class


def class_of(pids, seasons) -> list[str]:
    """Class year (Fr/So/Jr/Sr/Gr) for each (pid, season); '' where unknown (box-score counts start in 2017)."""
    c = _classes(_ver())
    return [c.get((p, int(s)), "") if pd.notna(s) else "" for p, s in zip(pids, seasons)]


def player_games() -> pd.DataFrame:
    """Every player-game 2022+ (field players and goalies; goalies have g_sec > 0)."""
    return _pg(_ver())


@st.cache_data(show_spinner=False)
def _tg(v: str) -> pd.DataFrame:
    t = _load("team_games", v).copy()
    t["date"] = pd.to_datetime(t.date)
    t = t[t.d1 & t.opp_d1]
    t["win"] = (t.gf > t.ga).astype(int)
    t["margin"] = t.gf - t.ga
    return t.sort_values(["date", "game_id"])


def team_games() -> pd.DataFrame:
    return _tg(_ver())


@st.cache_data(show_spinner=False)
def _team_seasons(v: str, post: bool | None) -> pd.DataFrame:
    t = _tg(v)
    if post is not None:
        t = t[t.postseason == post]
    a = t.groupby(["season", "team"]).agg(
        gp=("game_id", "nunique"), w=("win", "sum"), gf=("gf", "sum"), ga=("ga", "sum"), ot=("ot", "sum"),
        box_gp=("has_box", "sum"), sh=("sh", "sum"), sh_a=("o_sh", "sum"), sog=("sog", "sum"), sog_a=("o_sog", "sum"),
        gb=("gb", "sum"), gb_a=("o_gb", "sum"), to=("to", "sum"), to_a=("o_to", "sum"), ct=("ct", "sum"),
        fow=("fow", "sum"), foa=("foa", "sum"), clr=("clr", "sum"), clr_att=("clr_att", "sum"), o_clr=("o_clr", "sum"),
        o_clr_att=("o_clr_att", "sum"), emo=("emo_g", "sum"), emo_att=("emo_att", "sum"), o_emo=("o_emo_g", "sum"),
        o_emo_att=("o_emo_att", "sum"), ast=("a", "sum"), cw=("win", lambda s: s[t.loc[s.index, "conf_game"]].sum()),
        cgp=("conf_game", "sum")).reset_index()
    a["l"] = a.gp - a.w
    a["cl"] = a.cgp - a.cw
    a["win_pct"] = a.w / a.gp
    a["gf_g"], a["ga_g"] = a.gf / a.gp, a.ga / a.gp
    a["diff_g"] = a.gf_g - a.ga_g
    bg = a.box_gp.replace(0, np.nan)
    a["sh_g"], a["sh_a_g"] = a.sh / bg, a.sh_a / bg
    # shooting % on box-score games only (goals in those games ~ sum of box goals)
    tb = t[t.has_box]
    gfb = tb.groupby(["season", "team"]).agg(gfb=("gf", "sum"), gab=("ga", "sum")).reindex(pd.MultiIndex.from_frame(a[["season", "team"]]))
    a["sh_pct"] = gfb.gfb.to_numpy() / a.sh.replace(0, np.nan)
    a["sv_pct"] = 1 - gfb.gab.to_numpy() / a.sog_a.replace(0, np.nan)
    a["sog_pct"] = a.sog / a.sh.replace(0, np.nan)
    a["gb_share"] = a.gb / (a.gb + a.gb_a).replace(0, np.nan)
    a["to_g"], a["ct_g"] = a.to / bg, a.ct / bg
    a["fo_pct"] = a.fow / a.foa.replace(0, np.nan)
    a["clr_pct"] = a.clr / a.clr_att.replace(0, np.nan)
    a["ride_pct"] = 1 - a.o_clr / a.o_clr_att.replace(0, np.nan)
    a["emo_pct"] = a.emo / a.emo_att.replace(0, np.nan)
    a["mdd_pct"] = 1 - a.o_emo / a.o_emo_att.replace(0, np.nan)
    a["ast_rate"] = a.ast / gfb.gfb.to_numpy()
    a["shot_share"] = a.sh / (a.sh + a.sh_a).replace(0, np.nan)
    a["pyth"] = a.gf ** 2.2 / (a.gf ** 2.2 + a.ga ** 2.2)
    a["poss_g"] = (a.foa / 2 + a.clr_att) / bg     # rough possessions per game (faceoffs won + clears)
    a["name"] = a.team.map(team_name)
    meta = _load("team_seasons_meta", v)
    if len(meta):
        a = a.merge(meta[["team", "season", "conf_seo"]].drop_duplicates(["team", "season"]), on=["team", "season"], how="left")
    return a


def team_seasons(post: bool | None = None) -> pd.DataFrame:
    return _team_seasons(_ver(), post)


@st.cache_data(show_spinner=False)
def _player_seasons(v: str) -> pd.DataFrame:
    pg = _pg(v)
    fp = pg[pg.g_sec == 0]
    a = fp.groupby(["season", "pid"]).agg(
        name=("name", "last"), team=("team", lambda s: "/".join(dict.fromkeys(s))), pos=("pos", "last"),
        gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"), pts=("pts", "sum"), sh=("sh", "sum"), sog=("sog", "sum"),
        gb=("gb", "sum"), to=("to", "sum"), ct=("ct", "sum"), pen=("pen", "sum"), fow=("fow", "sum"), foa=("foa", "sum"),
        emo_g=("emo_g", "sum")).reset_index()
    for c in ["g", "a", "pts", "sh", "gb", "to", "ct"]:
        a[f"{c}_g"] = a[c] / a.gp
    a["sh_pct"] = a.g / a.sh.where(a.sh > 0)
    a["sog_pct"] = a.sog / a.sh.where(a.sh > 0)
    a["fo_pct"] = a.fow / a.foa.where(a.foa > 0)
    return a


def player_seasons() -> pd.DataFrame:
    return _player_seasons(_ver())


@st.cache_data(show_spinner=False)
def _goalie_seasons(v: str) -> pd.DataFrame:
    pg = _pg(v)
    gg = pg[pg.g_sec > 0]
    a = gg.groupby(["season", "pid"]).agg(name=("name", "last"), team=("team", lambda s: "/".join(dict.fromkeys(s))),
                                          gp=("game_id", "nunique"), starts=("g_start", "sum"),
                                          min=("g_sec", lambda s: s.sum() / 60), sv=("sv", "sum"), ga=("ga", "sum"),
                                          gb=("gb", "sum")).reset_index()
    a["sf"] = a.sv + a.ga
    lg = a.groupby("season").apply(lambda x: x.sv.sum() / x.sf.sum())
    a["sv_pct"] = a.sv / a.sf.where(a.sf > 0)
    a["gaa"] = a.ga / a["min"].where(a["min"] > 0) * 60
    a["lg_sv"] = a.season.map(lg)
    a["gsaa"] = a.sf * a.lg_sv - a.sv * 0 - (a.sf - a.sv) * 0 + (a.sv - a.sf * a.lg_sv)   # saves above average
    a["gsaa"] = a.sv - a.sf * a.lg_sv
    a["gsaa_g"] = a.gsaa / a.gp
    return a


def goalie_seasons() -> pd.DataFrame:
    return _goalie_seasons(_ver())


def seasons(box: bool = False) -> list[int]:
    s = sorted(games().season.unique(), reverse=True)
    return [x for x in s if x >= FIRST_PLAYER_SEASON] if box else s


def teams_in(season: int) -> list[str]:
    g = games()
    g = g[g.season == season]
    return sorted(set(g.home) | set(g.away), key=team_name)


def color(t: str) -> str:
    return COLOR.get(t, "#888888")


def logo_col(df: pd.DataFrame, team_col: str = "team", col: str = " ") -> pd.DataFrame:
    df = df.copy()
    df.insert(0, col, df[team_col].astype(str).str.split("/").str[-1].map(lambda t: LOGO[t]))
    return df


@st.cache_data(show_spinner="Rating players…")
def _ratings(v: str):
    from analytics import ratings as R
    P = R.game_values(_pg(v), _tg(v))
    board = R.season_board(P)
    return board, P


def ratings():
    """(season board, player game values)."""
    return _ratings(_ver())
