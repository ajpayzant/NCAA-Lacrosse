"""Game Center: one game's score, team stats, box score, scoring by quarter and scoring flow."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import abbr, name as team_name

P.init_page("", "")
g = D.games()
g = g[g.season >= 2013]
c = st.columns([1, 2, 3])
season = P.season_picker(container=c[0], key="gc_season", options=D.seasons(box=True))
team = c[1].selectbox("Team", ["All"] + D.teams_in(season), format_func=lambda t: t if t == "All" else team_name(t), key="gc_team")
x = g[g.season == season].sort_values("date", ascending=False)
if team != "All":
    x = x[(x.home == team) | (x.away == team)]
lab = {r.game_id: f"{r.date:%b %d} · {team_name(r.away)} {int(r.ag)} {'vs' if r.neutral else '@'} {team_name(r.home)} {int(r.hg)}"
       for r in x.itertuples()}
sel = P.selected("game")
try:
    sel = int(sel)
except (TypeError, ValueError):
    sel = None
opts = list(lab)
if not opts:
    st.info("No games.")
    st.stop()
gid = c[2].selectbox("Game", opts, index=P.index_of(opts, sel), format_func=lab.get, key=f"gc_game_{season}_{team}")
P.select("game", gid)
gm = g.set_index("game_id").loc[gid]
ts = D.team_seasons()
def rec(t):
    r = ts[(ts.season == season) & (ts.team == t)]
    return f"{int(r.w.iat[0])}-{int(r.l.iat[0])}" if len(r) else ""
rnd = {1: "NCAA play-in", 2: "NCAA first round", 3: "NCAA quarterfinal", 4: "NCAA semifinal", 5: "NCAA final"}.get(gm.ncaa_round, "")
mid = f"{gm.date:%a %b %d, %Y}<br>{'Final' + (' (OT)' if gm.ot else '')}<br>{rnd or ('Conference' if gm.conf_game else '')}"
P.scoreboard(gm.away, gm.ag, gm.home, gm.hg, mid=mid, away_sub=rec(gm.away), home_sub=rec(gm.home))
pg = D.player_games()
box = pg[pg.game_id == gid]
tg = D.team_games()
t2 = tg[tg.game_id == gid].set_index("team")
if box.empty:
    st.info("No box score for this game.")
    st.stop()
tabs = st.tabs(["Team stats", "Box score", "Scoring", "Faceoffs"])
with tabs[0]:
    if len(t2) == 2:
        A, H = t2.loc[gm.away], t2.loc[gm.home]
        f = lambda v: "—" if pd.isna(v) else (f"{int(v)}" if float(v).is_integer() else f"{v:.1f}")
        rows = [("Goals", A.gf, H.gf), ("Shots", A.sh, H.sh), ("Shots on goal", A.sog, H.sog), ("Ground balls", A.gb, H.gb),
                ("Faceoffs won", A.fow, H.fow), ("Turnovers", A.to, H.to), ("Caused turnovers", A.ct, H.ct),
                ("Clears", f"{f(A.clr)}/{f(A.clr_att)}", f"{f(H.clr)}/{f(H.clr_att)}"),
                ("Extra-man goals", f"{f(A.emo_g)}/{f(A.emo_att)}", f"{f(H.emo_g)}/{f(H.emo_att)}"), ("Saves", A.sv, H.sv)]
        st.dataframe(pd.DataFrame([{"Stat": a, abbr(gm.away): b if isinstance(b, str) else f(b), abbr(gm.home): c_ if isinstance(c_, str) else f(c_)}
                                   for a, b, c_ in rows]), hide_index=True, width="stretch")
        src = t2.box_src.iloc[0] if "box_src" in t2 else "box"
        if src == "pbp":
            st.caption("This game's official box score had no stats; player and team stats were rebuilt from the play-by-play.")
with tabs[1]:
    for t in (gm.away, gm.home):
        st.markdown(f"##### {team_name(t)}")
        b = box[(box.team == t) & (box.g_sec == 0)].sort_values(["pts", "g", "gb"], ascending=False)
        b = b.assign(FO=np.where(b.foa > 0, b.fow.astype(int).astype(str) + "-" + b.foa.astype(int).astype(str), ""))
        st.dataframe(b[["name", "pos", "g", "a", "pts", "sh", "sog", "gb", "to", "ct", "FO", "pen"]].rename(
            columns={"name": "Player", "pos": "Pos", "g": "G", "a": "A", "pts": "PTS", "sh": "Sh", "sog": "SOG", "gb": "GB", "to": "TO",
                     "ct": "CT", "pen": "Pen"}), hide_index=True, width="stretch", height=min(600, 35 * (len(b) + 1) + 3))
        gk = box[(box.team == t) & (box.g_sec > 0)]
        st.dataframe(pd.DataFrame({"Goalie": gk.name, "MIN": (gk.g_sec / 60).round(0), "SV": gk.sv, "GA": gk.ga,
                                   "SV%": (gk.sv / (gk.sv + gk.ga).replace(0, np.nan)).round(3)}), hide_index=True, width="stretch")
with tabs[2]:
    gl = D.lake("goals")
    gl = gl[gl.game_id == gid].sort_values("seq") if len(gl) else gl
    if gl.empty:
        st.info("No play-by-play for this game.")
    else:
        q = gl.groupby(["period", "team"]).size().unstack(fill_value=0).reindex(columns=[gm.away, gm.home], fill_value=0)
        q.index = [f"Q{i}" if i <= 4 else f"OT{i - 4 if i > 5 else ''}" for i in q.index]
        qt = q.T
        qt["Total"] = qt.sum(axis=1)
        qt.index = qt.index.map(team_name)
        st.dataframe(qt.reset_index(names="Team"), hide_index=True)
        gl = gl.assign(sec=[(p - 1) * 900 + (900 - (int(str(c_).split(":")[0]) * 60 + int(str(c_).split(":")[1]))) if isinstance(c_, str) and ":" in str(c_) else np.nan
                            for p, c_ in zip(gl.period, gl.clock)])
        gl["home_g"] = (gl.team == gm.home).cumsum()
        gl["away_g"] = (gl.team == gm.away).cumsum()
        flow = pd.concat([pd.DataFrame({"min": gl.sec / 60, "Goals": gl.home_g, "Team": team_name(gm.home)}),
                          pd.DataFrame({"min": gl.sec / 60, "Goals": gl.away_g, "Team": team_name(gm.away)})])
        st.altair_chart(alt.Chart(flow).mark_line(interpolate="step-after", strokeWidth=2.5).encode(
            x=alt.X("min:Q", title="Minute"), y=alt.Y("Goals:Q"), color=alt.Color("Team:N", scale=alt.Scale(
                domain=[team_name(gm.away), team_name(gm.home)], range=[D.color(gm.away), D.color(gm.home)]))).properties(height=260), width="stretch")
        st.dataframe(pd.DataFrame({"Q": gl.period.map(lambda i: f"Q{i}" if i <= 4 else "OT"), "Clock": gl.clock, "Team": gl.team.map(abbr),
                                   "Scorer": gl.scorer_name, "Assist": gl.assist_name.fillna(""), "EMO": np.where(gl.emo, "✓", ""),
                                   "Score": gl.away_g.astype(str) + "-" + gl.home_g.astype(str)}), hide_index=True, width="stretch")
with tabs[3]:
    fo = box[box.foa > 0].sort_values("foa", ascending=False)
    st.dataframe(pd.DataFrame({"Team": fo.team.map(abbr), "Player": fo.name, "Won": fo.fow, "Taken": fo.foa,
                               "Win %": (fo.fow / fo.foa).round(3), "GB": fo.gb}), hide_index=True, width="stretch")
    st.caption("Faceoffs come from the play-by-play ('Faceoff X vs Y won by TEAM').")
