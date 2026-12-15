"""Assist network: who sets up whom, from the play-by-play goal log."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Assist network", "Who sets up whom: assisted goals from the play-by-play", kicker="Players")
c = st.columns([1, 2])
season = P.season_picker(container=c[0], key="an_season", options=D.seasons(box=True))
team = P.team_picker(season, container=c[1], key="an_team")
gl = D.lake("goals")
g = D.games()
gl = gl.merge(g[["game_id", "season"]], on="game_id")
x = gl[(gl.season == season) & (gl.team == team)]
if x.empty:
    st.info("No play-by-play goals for this team-season.")
    st.stop()
k = st.columns(3)
with k[0]:
    P.stat_card("Goals logged", str(len(x)))
with k[1]:
    P.stat_card("Assisted", f"{x.assist_name.notna().mean():.0%}")
with k[2]:
    P.stat_card("Extra-man goals", str(int(x.emo.sum())))
pairs = x.dropna(subset=["assist_name"]).groupby(["assist_name", "scorer_name"]).size().rename("Goals").reset_index()
pairs = pairs.sort_values("Goals", ascending=False)
P.section("Top connections")
st.dataframe(pairs.rename(columns={"assist_name": "Feeder", "scorer_name": "Scorer"}).head(40), hide_index=True, width="stretch")
P.section("Feeder × scorer grid", "Count of goals, feeders down the side, finishers across the top (top 10 each).")
top_s = x.scorer_name.value_counts().head(10).index
top_a = x.assist_name.value_counts().head(10).index
grid = pd.crosstab(x.assist_name, x.scorer_name).reindex(index=top_a, columns=top_s, fill_value=0)
st.dataframe(grid, width="stretch")
P.section("Scoring by quarter")
q = x.groupby("period").size()
q.index = [f"Q{i}" if i <= 4 else "OT" for i in q.index]
st.bar_chart(q.groupby(level=0).sum())
