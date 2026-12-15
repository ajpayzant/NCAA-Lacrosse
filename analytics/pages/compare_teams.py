"""Compare teams: two to four teams side by side for one season."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import name as team_name

P.init_page("Compare teams", "Side by side for one season", kicker="Teams")
c = st.columns([1, 4])
season = P.season_picker(container=c[0], key="ct_season")
opts = D.teams_in(season)
ts = D.team_seasons()
cur = ts[ts.season == season].sort_values("win_pct", ascending=False)
default = [t for t in cur.team.head(2) if t in opts]
sel = c[1].multiselect("Teams", opts, default=default, max_selections=4, format_func=team_name, key=f"ct_teams_{season}")
if not sel:
    st.stop()
STATS = [("Record", lambda r: f"{int(r.w)}-{int(r.l)}"), ("Goals for / game", lambda r: f"{r.gf_g:.2f}"),
         ("Goals against / game", lambda r: f"{r.ga_g:.2f}"), ("Margin / game", lambda r: f"{r.diff_g:+.2f}"),
         ("Shots / game", lambda r: f"{r.sh_g:.1f}"), ("Shots allowed / game", lambda r: f"{r.sh_a_g:.1f}"),
         ("Shot %", lambda r: f"{r.sh_pct:.1%}"), ("Save %", lambda r: f"{r.sv_pct:.3f}"), ("Faceoff %", lambda r: f"{r.fo_pct:.1%}"),
         ("Ground-ball share", lambda r: f"{r.gb_share:.1%}"), ("Clear %", lambda r: f"{r.clr_pct:.1%}"), ("Ride %", lambda r: f"{r.ride_pct:.1%}"),
         ("Extra-man %", lambda r: f"{r.emo_pct:.1%}"), ("Man-down %", lambda r: f"{r.mdd_pct:.1%}"),
         ("Turnovers / game", lambda r: f"{r.to_g:.1f}"), ("Caused TO / game", lambda r: f"{r.ct_g:.1f}")]
rows = cur.set_index("team")
def safe(f, r):
    try:
        return f(r)
    except (TypeError, ValueError):
        return "—"
out = pd.DataFrame({"Stat": [s for s, _ in STATS]} | {team_name(t): [safe(f, rows.loc[t]) for _, f in STATS] for t in sel if t in rows.index})
st.dataframe(out, hide_index=True, width="stretch", height=35 * (len(out) + 1) + 3)
g = D.games()
h = g[(g.home.isin(sel)) & (g.away.isin(sel)) & (g.season == season)]
if len(h):
    P.section("Meetings this season")
    st.dataframe(pd.DataFrame({"Date": h.date.dt.strftime("%b %d"), "Away": h.away.map(team_name), "": h.ag.astype(int).astype(str) + "-" + h.hg.astype(int).astype(str),
                               "Home": h.home.map(team_name)}), hide_index=True)
