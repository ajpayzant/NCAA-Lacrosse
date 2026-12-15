"""Compare players: two to four players' seasons side by side."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Compare players", "Seasons side by side", kicker="Players")
c = st.columns([1, 4])
season = P.season_picker(container=c[0], key="cp_season", options=D.seasons(box=True))
ps = D.player_seasons()
board, _ = D.ratings()
x = ps[ps.season == season].merge(board[board.season == season][["pid", "par_g", "role", "role_rank"]], on="pid", how="left")
x = x.sort_values("pts", ascending=False)
lab = {r.pid: f"{r.name} · {D.abbr(r.team.split('/')[-1])} · {r.role}" for r in x.itertuples()}
sel = c[1].multiselect("Players", list(lab), default=list(lab)[:2], max_selections=4, format_func=lab.get, key=f"cp_sel_{season}")
if not sel:
    st.stop()
y = x.set_index("pid").loc[sel]
ROWS = [("Position", "role", "{}"), ("Games", "gp", "{:.0f}"), ("Goals", "g", "{:.0f}"), ("Assists", "a", "{:.0f}"), ("Points", "pts", "{:.0f}"),
        ("Points / game", "pts_g", "{:.2f}"), ("Shots", "sh", "{:.0f}"), ("Shot %", "sh_pct", "{:.1%}"), ("On-goal %", "sog_pct", "{:.1%}"),
        ("Ground balls", "gb", "{:.0f}"), ("Caused TO", "ct", "{:.0f}"), ("Turnovers", "to", "{:.0f}"), ("Faceoff %", "fo_pct", "{:.1%}"),
        ("PAR / game", "par_g", "{:+.2f}"), ("Rank at position", "role_rank", "{:.0f}")]
f = lambda fmt, v: "—" if pd.isna(v) else fmt.format(v)
st.dataframe(pd.DataFrame({"Stat": [r[0] for r in ROWS]} | {lab[p].split(" · ")[0] + f" ({D.abbr(y.loc[p].team.split('/')[-1])})": [f(fmt, y.loc[p][col]) for _, col, fmt in ROWS] for p in sel}),
             hide_index=True, width="stretch", height=35 * (len(ROWS) + 1) + 3)
