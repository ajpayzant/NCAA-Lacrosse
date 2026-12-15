"""Leaderboards: every count and rate stat by season and position."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Leaderboards", "D1 leaders by season, position and stat (box scores 2013+)", kicker="League")
c = st.columns([1, 1.5, 1.5, 1])
opts = D.seasons(box=True)
season = c[0].selectbox("Season", ["Career (2013+)"] + opts, index=1, key="lb_season")
pos = c[1].multiselect("Positions", list(D.POS_NAME)[:-1], format_func=D.POS_NAME.get, placeholder="All field players", key="lb_pos")
STAT = {"Points": "pts", "Goals": "g", "Assists": "a", "Shots": "sh", "Ground balls": "gb", "Caused turnovers": "ct", "Turnovers": "to",
        "Faceoff wins": "fow", "Points per game": "pts_g", "Goals per game": "g_g", "Ground balls per game": "gb_g", "Shot %": "sh_pct",
        "On-goal %": "sog_pct", "Faceoff %": "fo_pct", "Extra-man goals": "emo_g"}
stat = c[2].selectbox("Stat", list(STAT), key="lb_stat")
mgp = c[3].number_input("Min games", 1, 80, 8, key="lb_mgp")
ps = D.player_seasons()
board, _ = D.ratings()
if season == "Career (2013+)":
    num = ["gp", "g", "a", "pts", "sh", "sog", "gb", "to", "ct", "fow", "foa", "emo_g"]
    x = ps.groupby("pid").agg({**{k: "sum" for k in num}, "name": "last", "team": "last", "pos": "last", "season": "max"}).reset_index()
    for k in ["g", "a", "pts", "gb"]:
        x[f"{k}_g"] = x[k] / x.gp
    x["sh_pct"], x["sog_pct"] = x.g / x.sh.where(x.sh > 0), x.sog / x.sh.where(x.sh > 0)
    x["fo_pct"] = x.fow / x.foa.where(x.foa > 0)
    role = board.groupby("pid").role.agg(lambda s: s.mode().iat[0])
else:
    x = ps[ps.season == season].copy()
    role = board[board.season == season].set_index("pid").role
x["role"] = x.pid.map(role).fillna(x.pos)
x = x[x.gp >= mgp]
if pos:
    x = x[x.role.isin(pos)]
col = STAT[stat]
if col == "sh_pct":
    x = x[x.sh >= 3 * x.gp]
if col == "fo_pct":
    x = x[x.foa >= 5 * x.gp]
x = x.dropna(subset=[col]).sort_values(col, ascending=False).head(100)
x["tm"] = x.team.str.split("/").str[-1]
out = pd.DataFrame({"tm": x.tm, "#": range(1, len(x) + 1), "Player": x.name, "Class": D.class_of(x.pid, x.season), "Team": x.team.map(lambda t: "/".join(D.abbr(s) for s in t.split("/"))),
                    "Pos": x.role, "GP": x.gp, stat: x[col].round(3), "G": x.g, "A": x.a, "PTS": x.pts, "GB": x.gb})
out = out.loc[:, ~out.columns.duplicated()]
P.table(out, logo_team="tm", height=740)
st.caption("Class: year in that season (career board: his last season); from school rosters, else D1 seasons played, shown 2017+. "
           "Shot % needs 3+ shots per game; faceoff % needs 5+ faceoffs per game. Positions are inferred from stats where "
           "the box score leaves them blank.")
