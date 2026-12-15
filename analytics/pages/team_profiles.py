"""Team profiles: one team's season: results, production, ranks, splits and history."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import abbr, conf_name, name as team_name

P.init_page("", "")
c = st.columns([1, 2, 3])
season = P.season_picker(container=c[0], key="tp_season")
team = P.team_picker(season, container=c[1], key="tp_team")
ts = D.team_seasons(False)
cur = ts[ts.season == season]
row = cur[cur.team == team]
if row.empty:
    st.info("No regular-season games for this team in this season.")
    st.stop()
r = row.iloc[0]
rank = lambda col, asc=False: int(cur[col].rank(ascending=asc, method="min")[row.index[0]]) if pd.notna(r[col]) else None
P.team_header(team, sub=f"{season} · {conf_name(r.conf_seo) if isinstance(r.get('conf_seo'), str) else ''} · "
                        f"{int(r.w)}-{int(r.l)} ({int(r.cw)}-{int(r.cl)} conference)")
n = len(cur)
k = st.columns(6)
cards = [("Goals for / game", f"{r.gf_g:.2f}", rank("gf_g")), ("Goals against / game", f"{r.ga_g:.2f}", rank("ga_g", True)),
         ("Shot %", f"{r.sh_pct:.1%}" if pd.notna(r.sh_pct) else "—", rank("sh_pct")),
         ("Save %", f"{r.sv_pct:.3f}" if pd.notna(r.sv_pct) else "—", rank("sv_pct")),
         ("Faceoff %", f"{r.fo_pct:.1%}" if pd.notna(r.fo_pct) else "—", rank("fo_pct")),
         ("Clear %", f"{r.clr_pct:.1%}" if pd.notna(r.clr_pct) else "—", rank("clr_pct"))]
for col, (lab, v, rk) in zip(k, cards):
    with col:
        P.stat_card(lab, v, sub=f"#{rk} of {n}" if rk else None)
tabs = st.tabs(["Results", "Players", "Goalies", "Splits", "History"])
tg = D.team_games()
gl = tg[(tg.season == season) & (tg.team == team)].sort_values("date")
with tabs[0]:
    out = pd.DataFrame({"Date": gl.date.dt.strftime("%b %d").to_numpy(), "": np.where(gl.neutral, "vs", np.where(gl.home, "vs", "@")),
                        "opp": gl.opp.to_numpy(), "Opponent": gl.opp.map(team_name).to_numpy(),
                        "Result": np.where(gl.win == 1, "W", "L"), "Score": (gl.gf.astype(int).astype(str) + "-" + gl.ga.astype(int).astype(str)).to_numpy()
                        + np.where(gl.ot, " OT", ""), "Shots": gl.sh.to_numpy(), "Opp shots": gl.o_sh.to_numpy(),
                        "FO": [f"{int(a)}-{int(b)}" if b > 0 else "" for a, b in zip(gl.fow.fillna(0), gl.foa.fillna(0))],
                        "GB": gl.gb.to_numpy(), "TO": gl.to.to_numpy(), "Type": np.where(gl.postseason, "NCAA", np.where(gl.conf_game, "Conf", ""))})
    P.table(out, logo_team="opp", height=min(720, 35 * (len(out) + 1) + 3))
    gl2 = gl.assign(n=range(1, len(gl) + 1), opp_name=gl.opp.map(team_name))
    st.altair_chart(alt.Chart(gl2).mark_bar().encode(x=alt.X("n:O", title="Game"), y=alt.Y("margin:Q", title="Goal margin"),
                    color=alt.condition("datum.margin > 0", alt.value("#2e7d32"), alt.value("#c62828")),
                    tooltip=["opp_name", "gf", "ga"]).properties(height=200), width="stretch")
ps = D.player_seasons()
board, _ = D.ratings()
with tabs[1]:
    p = ps[(ps.season == season) & ps.team.str.split("/").map(lambda s: team in s)]
    if p.empty:
        st.info("No box scores this season (box scores start in 2013).")
    else:
        b = board[board.season == season].set_index("pid")
        p = p.assign(par_g=p.pid.map(b.par_g), role=p.pid.map(b.role)).sort_values("pts", ascending=False)
        st.dataframe(pd.DataFrame({"Player": p.name, "Class": D.class_of(p.pid, p.season), "Pos": p.role.fillna(p.pos), "GP": p.gp, "G": p.g, "A": p.a, "PTS": p.pts,
                                   "Sh": p.sh, "Sh%": p.sh_pct.round(3), "GB": p.gb, "TO": p.to, "CT": p.ct,
                                   "FO": [f"{int(a)}-{int(b_)}" if b_ else "" for a, b_ in zip(p.fow, p.foa)], "PAR/g": p.par_g.round(2)}),
                     hide_index=True, width="stretch", height=min(800, 35 * (len(p) + 1) + 3))
        P.link_to("players", "Open a player profile")
with tabs[2]:
    gs = D.goalie_seasons()
    g = gs[(gs.season == season) & gs.team.str.split("/").map(lambda s: team in s)].sort_values("min", ascending=False)
    st.dataframe(pd.DataFrame({"Goalie": g.name, "Class": D.class_of(g.pid, g.season), "GP": g.gp, "Starts": g.starts, "MIN": g["min"].round(0), "SV": g.sv, "GA": g.ga,
                               "SV%": g.sv_pct.round(3), "GAA": g.gaa.round(2), "Saves above avg": g.gsaa.round(1)}), hide_index=True, width="stretch")
with tabs[3]:
    def split(lab, m):
        y = gl[m]
        return {"Split": lab, "GP": len(y), "W-L": f"{int(y.win.sum())}-{int(len(y) - y.win.sum())}",
                "GF/G": round(y.gf.mean(), 2) if len(y) else None, "GA/G": round(y.ga.mean(), 2) if len(y) else None}
    good = set(cur[cur.win_pct >= .6].team)
    rows = [split("Home", gl.home & ~gl.neutral), split("Away", ~gl.home & ~gl.neutral), split("Neutral", gl.neutral),
            split("Conference", gl.conf_game), split("Non-conference", ~gl.conf_game),
            split("vs .600+ teams", gl.opp.isin(good)), split("vs the rest", ~gl.opp.isin(good)),
            split("One-goal games", gl.margin.abs() == 1), split("Overtime", gl.ot.astype(bool))]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with tabs[4]:
    h = D.team_seasons()
    h = h[h.team == team].sort_values("season", ascending=False)
    st.dataframe(pd.DataFrame({"Season": h.season.astype(str), "W-L": h.w.astype(int).astype(str) + "-" + h.l.astype(int).astype(str),
                               "GF/G": h.gf_g.round(2), "GA/G": h.ga_g.round(2), "Diff/G": h.diff_g.round(2), "Shot %": h.sh_pct.round(3),
                               "Save %": h.sv_pct.round(3), "FO %": h.fo_pct.round(3), "Clear %": h.clr_pct.round(3)}),
                 hide_index=True, width="stretch")
    st.caption("All games including the NCAA tournament. Rate stats need box scores (2013+).")
