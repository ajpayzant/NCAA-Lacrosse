"""Matchup history: every meeting between two programs since 2014."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import name as team_name

P.init_page("Matchup history", "Every D1 meeting between two programs since 2014", kicker="Teams")
allt = sorted(D.d1(), key=team_name)
c = st.columns(2)
a = c[0].selectbox("Team", allt, index=P.index_of(allt, P.selected("team")), format_func=team_name, key="mu_a")
g = D.games()
opps = g[(g.home == a) | (g.away == a)]
opps = sorted(set(opps.home) | set(opps.away) - {a}, key=team_name)
b = c[1].selectbox("Opponent", opps, format_func=team_name, key=f"mu_b_{a}")
h = g[((g.home == a) & (g.away == b)) | ((g.home == b) & (g.away == a))].sort_values("date", ascending=False)
af = np.where(h.home == a, h.hg, h.ag)
bf = np.where(h.home == a, h.ag, h.hg)
wa = int((af > bf).sum())
k = st.columns(4)
with k[0]:
    P.stat_card(f"{team_name(a)} wins", str(wa), team=a)
with k[1]:
    P.stat_card(f"{team_name(b)} wins", str(len(h) - wa), team=b)
with k[2]:
    P.stat_card("Average score", f"{af.mean():.1f} – {bf.mean():.1f}" if len(h) else "—")
with k[3]:
    P.stat_card("One-goal games", str(int((abs(af - bf) == 1).sum())))
st.dataframe(pd.DataFrame({"Date": h.date.dt.strftime("%Y-%m-%d"), "Winner": np.where(af > bf, team_name(a), team_name(b)),
                           "Score": [f"{max(x, y)}-{min(x, y)}" for x, y in zip(af.astype(int), bf.astype(int))],
                           "Site": np.where(h.neutral, "neutral", h.home.map(team_name) + " home"), "OT": np.where(h.ot, "OT", ""),
                           "Game": np.where(h.postseason, "NCAA tournament", np.where(h.conf_game, "Conference", ""))}),
             hide_index=True, width="stretch")
tg = D.team_games()
m = tg[tg.game_id.isin(h.game_id) & tg.has_box]
if len(m):
    P.section("Box-score edges (2013+ meetings)")
    s = m.groupby("team")[["gf", "sh", "sog", "gb", "to", "ct", "fow", "clr"]].mean().round(1)
    s.index = s.index.map(team_name)
    st.dataframe(s.T.rename(index={"gf": "Goals", "sh": "Shots", "sog": "On goal", "gb": "Ground balls", "to": "Turnovers",
                                   "ct": "Caused TO", "fow": "Faceoffs won", "clr": "Clears"}), width="stretch")
