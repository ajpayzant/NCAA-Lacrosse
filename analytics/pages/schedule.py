"""Schedule & results: every D1 game by season and team."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import LOGO, name as team_name

P.init_page("Schedule & results", "Every D1 game: pick a season, a team, a date range", kicker="League")
c = st.columns([1, 2, 1.4])
season = P.season_picker(container=c[0], key="sc_season")
teams = c[1].multiselect("Teams", D.teams_in(season), format_func=team_name, placeholder="All teams", key="sc_teams")
ph = c[2].segmented_control("Games", ["All", "Conference", "NCAA tournament"], default="All", key="sc_ph") or "All"
g = D.games()
x = g[g.season == season].copy()
if teams:
    x = x[x.home.isin(teams) | x.away.isin(teams)]
if ph == "Conference":
    x = x[x.conf_game]
elif ph == "NCAA tournament":
    x = x[x.postseason]
x = x.sort_values("date", ascending=False)
out = pd.DataFrame({"Date": x.date.dt.strftime("%a %b %d").to_numpy(), "A": x.away.map(lambda t: LOGO[t]).to_numpy(),
                    "Away": x.away.map(team_name).to_numpy(), "Score": (x.ag.astype(int).astype(str) + " – " + x.hg.astype(int).astype(str)).to_numpy()
                    + np.where(x.ot, " OT", ""), "H": x.home.map(lambda t: LOGO[t]).to_numpy(), "Home": x.home.map(team_name).to_numpy(),
                    "Site": np.where(x.neutral, "neutral", ""), "Type": np.where(x.postseason, "NCAA", np.where(x.conf_game, "Conf", ""))},
                   index=x.game_id.to_numpy())
ev = st.dataframe(out, hide_index=True, width="stretch", height=min(760, 35 * (len(out) + 1) + 3),
                  column_config={"A": st.column_config.ImageColumn("", width=30), "H": st.column_config.ImageColumn("", width=30)},
                  on_select="rerun", selection_mode="single-row", key=f"sc_tbl_{season}")
st.caption(f"{len(out)} games. Select a game to open it in Game Center (box scores from 2013).")
if ev and ev.selection and ev.selection.rows:
    P.link_to("game", "Open in Game Center", game=int(out.index[ev.selection.rows[0]]))
