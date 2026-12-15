"""Team styles: how each team plays: pace, shooting, faceoffs, clearing, rides, extra-man."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import name as team_name

P.init_page("Team styles", "Pace, shot volume and quality, possession and special situations", kicker="Teams")
c = st.columns([1, 2, 2])
season = P.season_picker(container=c[0], key="ts_season", options=D.seasons(box=True))
ts = D.team_seasons()
x = ts[(ts.season == season) & (ts.box_gp >= 5)].copy()
AX = {"Shots per game": "sh_g", "Shots allowed per game": "sh_a_g", "Shot %": "sh_pct", "Save %": "sv_pct", "Faceoff %": "fo_pct",
      "Clear %": "clr_pct", "Ride %": "ride_pct", "Extra-man %": "emo_pct", "Man-down %": "mdd_pct", "Ground-ball share": "gb_share",
      "Turnovers per game": "to_g", "Caused TO per game": "ct_g", "Possessions per game (approx)": "poss_g",
      "Assisted goal %": "ast_rate", "Goals per game": "gf_g", "Goals allowed per game": "ga_g"}
xa = c[1].selectbox("X axis", list(AX), index=0, key="ts_x")
ya = c[2].selectbox("Y axis", list(AX), index=2, key="ts_y")
x["name"] = x.team.map(team_name)
pt = alt.Chart(x).mark_circle(size=90).encode(x=alt.X(f"{AX[xa]}:Q", title=xa, scale=alt.Scale(zero=False)),
                                              y=alt.Y(f"{AX[ya]}:Q", title=ya, scale=alt.Scale(zero=False)),
                                              color=alt.Color("win_pct:Q", title="Win %", scale=alt.Scale(scheme="redblue")),
                                              tooltip=["name", alt.Tooltip(f"{AX[xa]}:Q", format=".3f"), alt.Tooltip(f"{AX[ya]}:Q", format=".3f"), "w", "l"])
st.altair_chart((pt + alt.Chart(x).mark_text(dy=-9, fontSize=10).encode(x=f"{AX[xa]}:Q", y=f"{AX[ya]}:Q", text="name:N")).properties(height=520),
                width="stretch")
P.section("Style table", "Percentile ranks within the season (100 = most). Box-score games only.")
cols = list(AX.values())
pct = x[cols].rank(pct=True).mul(100).round(0)
pct.columns = list(AX)
pct.insert(0, "Team", x.name)
pct.insert(0, "team", x.team)
P.table(pct.sort_values("Goals per game", ascending=False), logo_team="team", height=600,
        cfg={k: st.column_config.ProgressColumn(k, min_value=0, max_value=100, format="%d") for k in AX})
