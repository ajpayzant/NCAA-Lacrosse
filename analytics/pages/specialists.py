"""Goalies and faceoff specialists."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Goalies & faceoffs", "The two specialist jobs in college lacrosse", kicker="Players")
season = P.season_picker(container=st.columns([1, 4])[0], key="sp_season", options=D.seasons(box=True))
tabs = st.tabs(["Goalies", "Faceoff specialists"])
with tabs[0]:
    gs = D.goalie_seasons()
    g = gs[(gs.season == season) & (gs["min"] >= 300)].sort_values("gsaa", ascending=False)
    g["tm"] = g.team.str.split("/").str[-1]
    P.table(pd.DataFrame({"tm": g.tm, "Goalie": g.name, "Class": D.class_of(g.pid, g.season), "Team": g.tm.map(D.abbr), "GP": g.gp, "Starts": g.starts, "MIN": g["min"].round(0),
                          "SV": g.sv, "GA": g.ga, "SV%": g.sv_pct.round(3), "GAA": g.gaa.round(2), "Saves above avg": g.gsaa.round(1),
                          "per game": g.gsaa_g.round(2), "GB": g.gb}), logo_team="tm", height=640)
    st.caption(f"300+ minutes. Saves above average = saves minus what a {g.lg_sv.iat[0]:.3f} D1-average goalie would make on the "
               "same shots on goal." if len(g) else "")
with tabs[1]:
    ps = D.player_seasons()
    f = ps[(ps.season == season) & (ps.foa >= 75)].sort_values("fo_pct", ascending=False).copy()
    f["tm"] = f.team.str.split("/").str[-1]
    f["net"] = f.fow - (f.foa - f.fow)
    P.table(pd.DataFrame({"tm": f.tm, "Player": f.name, "Class": D.class_of(f.pid, f.season), "Team": f.tm.map(D.abbr), "GP": f.gp, "Won": f.fow, "Taken": f.foa,
                          "Win %": f.fo_pct.round(3), "Net wins": f.net, "GB": f.gb, "G": f.g, "A": f.a}), logo_team="tm", height=560)
    st.altair_chart(alt.Chart(f).mark_circle(size=70).encode(x=alt.X("foa:Q", title="Faceoffs taken"),
                    y=alt.Y("fo_pct:Q", title="Win %", scale=alt.Scale(zero=False)), tooltip=["name", "team", "fow", "foa"]).properties(height=320),
                    width="stretch")
    st.caption("75+ faceoffs. Faceoff results come from the play-by-play.")
