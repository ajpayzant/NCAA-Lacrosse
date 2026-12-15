"""League overview: standings by conference, offence vs defence, and how the season compares."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import conf_name, name as team_name

P.init_page("League overview", "Standings, efficiency and how every D1 team compares", kicker="League")
c = st.columns([1, 2, 2])
season = P.season_picker(container=c[0], key="lo_season")
ts = D.team_seasons(False)
x = ts[(ts.season == season) & (ts.gp >= 5)].copy()
confs = ["All"] + sorted(x.conf_seo.dropna().unique(), key=conf_name)
cf = c[1].selectbox("Conference", confs, format_func=lambda v: v if v == "All" else conf_name(v), key="lo_conf")
if cf != "All":
    x = x[x.conf_seo == cf]
x = x.sort_values(["cw", "win_pct"] if cf != "All" else ["win_pct", "diff_g"], ascending=False)
t = pd.DataFrame({"team": x.team, "Team": x.team.map(team_name), "Conf": x.conf_seo.map(conf_name), "W-L": x.w.astype(int).astype(str) + "-" + x.l.astype(int).astype(str),
                  "Conf W-L": x.cw.astype(int).astype(str) + "-" + x.cl.astype(int).astype(str), "Win %": x.win_pct,
                  "GF/G": x.gf_g, "GA/G": x.ga_g, "Diff/G": x.diff_g, "Expected W%": x.pyth, "Shot %": x.sh_pct, "Save %": x.sv_pct,
                  "FO %": x.fo_pct, "Clear %": x.clr_pct})
P.table(t, {"Win %": P.PCT, "Expected W%": P.PCT, "Shot %": P.PCT, "FO %": P.PCT, "Clear %": P.PCT,
            "Save %": st.column_config.NumberColumn(format="%.3f"), "GF/G": st.column_config.NumberColumn(format="%.2f"),
            "GA/G": st.column_config.NumberColumn(format="%.2f"), "Diff/G": st.column_config.NumberColumn(format="%+.2f")},
        logo_team="team", height=min(900, 35 * (len(t) + 1) + 3))
st.caption("Regular season only. Expected W% = Pythagorean from goals (exponent 2.2). Shooting, save, faceoff and clear % "
           "use box-score games (2013+).")
P.section("Offence vs defence", "Up and to the right = scores a lot and allows little.")
d = x.assign(name=x.team.map(team_name))
pt = alt.Chart(d).mark_circle(size=90, opacity=.85).encode(
    x=alt.X("gf_g:Q", title="Goals for per game", scale=alt.Scale(zero=False)),
    y=alt.Y("ga_g:Q", title="Goals against per game (reversed)", scale=alt.Scale(zero=False, reverse=True)),
    color=alt.Color("conf_seo:N", title="Conference"), tooltip=["name", alt.Tooltip("gf_g:Q", format=".2f"), alt.Tooltip("ga_g:Q", format=".2f"), "w", "l"])
lab = alt.Chart(d).mark_text(dy=-9, fontSize=10).encode(x="gf_g:Q", y="ga_g:Q", text="name:N")
st.altair_chart((pt + lab).properties(height=520), width="stretch")
P.section("Season trends", "D1 averages per team-game by season.")
tg = D.team_games()
tr = tg.groupby("season").agg(Goals=("gf", "mean"), Shots=("sh", "mean"), GB=("gb", "mean"), TO=("to", "mean")).reset_index()
tr["Shot %"] = tg[tg.has_box].groupby("season").apply(lambda y: y.gf.sum() / y.sh.sum()).reindex(tr.season).to_numpy()
st.dataframe(tr.round(3), hide_index=True, width="stretch")
