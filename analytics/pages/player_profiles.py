"""Player profiles: career, seasons, game log, PAR and rank at his position."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import name as team_name

P.init_page("", "")
pl = D.players().reset_index()
ps = D.player_seasons()
gs = D.goalie_seasons()
have = set(ps.pid) | set(gs.pid)
pl = pl[pl.pid.isin(have)].sort_values(["last_season", "name"], ascending=[False, True])
c = st.columns([2, 3])
teams = ["All"] + sorted(D.d1(), key=team_name)
cur_sel = P.selected("player")
t0 = cur_sel.split(":")[0] if isinstance(cur_sel, str) and ":" in cur_sel else P.selected("team")
team = c[0].selectbox("Team", teams, index=P.index_of(teams, t0), format_func=lambda t: t if t == "All" else team_name(t), key="pp_team")
opts = pl if team == "All" else pl[pl.team == team]
lab = {r.pid: f"{r.name} · {D.abbr(r.team)} · {r.pos} · {r.first_season}-{r.last_season}" for r in opts.itertuples()}
ids = list(lab)
if not ids:
    st.stop()
pid = c[1].selectbox("Player", ids, index=P.index_of(ids, cur_sel), format_func=lab.get, key=f"pp_player_{team}")
P.select("player", pid)
info = pl.set_index("pid").loc[pid]
board, PV = D.ratings()
mine = board[board.pid == pid].sort_values("season")
role = mine.role.iat[-1] if len(mine) else info.pos
P.team_header(info.team, sub=f"{D.POS_NAME.get(role, role)} · {team_name(info.team)} · seasons {info.first_season}-{info.last_season}",
              kicker="Player")
st.markdown(f"### {info['name']}")
if role == "G":
    g = gs[gs.pid == pid].sort_values("season")
    if len(g):
        last = g.iloc[-1]
        k = st.columns(4)
        for col, (lab_, v) in zip(k, [("Save %", f"{last.sv_pct:.3f}"), ("GAA", f"{last.gaa:.2f}"), ("Saves above avg", f"{last.gsaa:+.1f}"),
                                      ("Starts", f"{int(last.starts)}")]):
            with col:
                P.stat_card(f"{int(last.season)} {lab_}", v)
        st.dataframe(pd.DataFrame({"Season": g.season.astype(str), "Class": D.class_of(g.pid, g.season), "Team": g.team, "GP": g.gp, "Starts": g.starts, "MIN": g["min"].round(0),
                                   "SV": g.sv, "GA": g.ga, "SV%": g.sv_pct.round(3), "GAA": g.gaa.round(2), "Saves above avg": g.gsaa.round(1)}),
                     hide_index=True, width="stretch")
p = ps[ps.pid == pid].sort_values("season")
if len(p):
    if len(mine):
        last = mine.iloc[-1]
        n_role = (board[(board.season == last.season) & (board.role == last.role) & (board.gp >= 6)]).shape[0]
        k = st.columns(4)
        lp = p.iloc[-1]
        with k[0]:
            P.stat_card(f"{int(last.season)} PAR/game", f"{last.par_g:+.2f}", sub=f"#{int(last.role_rank)} of {n_role} at {last.role}")
        with k[1]:
            P.stat_card(f"{int(lp.season)} points", f"{int(lp.pts)}", sub=f"{int(lp.g)} G · {int(lp.a)} A in {int(lp.gp)} games")
        with k[2]:
            P.stat_card("Shot %", f"{lp.sh_pct:.1%}" if pd.notna(lp.sh_pct) else "—", sub=f"{int(lp.sh)} shots")
        with k[3]:
            P.stat_card("Ground balls / CT", f"{int(lp.gb)} / {int(lp.ct)}", sub=f"FO {int(lp.fow)}-{int(lp.foa)}" if lp.foa else None)
    m = mine.set_index("season")
    st.dataframe(pd.DataFrame({"Season": p.season.astype(str), "Class": D.class_of(p.pid, p.season), "Team": p.team, "GP": p.gp, "G": p.g, "A": p.a, "PTS": p.pts, "Sh": p.sh,
                               "Sh%": p.sh_pct.round(3), "GB": p.gb, "TO": p.to, "CT": p.ct,
                               "FO": [f"{int(a)}-{int(b)}" if b else "" for a, b in zip(p.fow, p.foa)],
                               "PAR/g": p.season.map(m.par_g).round(2).to_numpy()}), hide_index=True, width="stretch")
pgl = PV[PV.pid == pid].sort_values("date")
if len(pgl):
    P.section("Game log")
    s = st.selectbox("Season", sorted(pgl.season.unique(), reverse=True), key=f"pp_gl_{pid}")
    y = pgl[pgl.season == s]
    tg = D.team_games().set_index(["game_id", "team"])
    opp = [tg.opp.get((gid, t), "") for gid, t in zip(y.game_id, y.team)]
    st.dataframe(pd.DataFrame({"Date": y.date.dt.strftime("%b %d"), "Opp": [D.abbr(o) for o in opp], "G": y.g, "A": y.a, "Sh": y.sh,
                               "GB": y.gb, "TO": y.to, "CT": y.ct, "FO": [f"{int(a)}-{int(b)}" if b else "" for a, b in zip(y.fow, y.foa)],
                               "SV": y.sv, "GA": y.ga, "PAR": y.par.round(2)}), hide_index=True, width="stretch")
    y = y.assign(n=range(1, len(y) + 1), roll=y.par.rolling(4, min_periods=1).mean())
    st.altair_chart(alt.Chart(y).mark_bar(opacity=.45).encode(x=alt.X("n:O", title="Game"), y=alt.Y("par:Q", title="PAR")) +
                    alt.Chart(y).mark_line(color="#111").encode(x="n:O", y="roll:Q"), width="stretch")
    st.caption("Bars: PAR each game. Line: four-game average.")
