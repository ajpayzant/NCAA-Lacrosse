"""Player ratings: PAR, goals added above a replacement player at the same position."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Player ratings (PAR)", "Goals added per game above a replacement-level player at the same position", kicker="Players")
c = st.columns([1, 2, 1])
season = P.season_picker(container=c[0], key="pr_season", options=D.seasons(box=True))
pos = c[1].multiselect("Positions", list(D.POS_NAME), format_func=D.POS_NAME.get, placeholder="All positions", key="pr_pos")
mgp = c[2].number_input("Min games", 1, 25, 6, key="pr_mgp")
board, _ = D.ratings()
b = board[(board.season == season) & (board.gp >= mgp)]
if pos:
    b = b[b.role.isin(pos)]
b = b.sort_values("par_g", ascending=False).head(250)
b["tm"] = b.team.str.split("/").str[-1]
out = pd.DataFrame({"tm": b.tm, "#": b["rank"].astype(int), "Player": b.name, "Class": D.class_of(b.pid, b.season), "Team": b.tm.map(D.abbr), "Pos": b.role, "GP": b.gp,
                    "PAR/g": b.par_g.round(2), "PAR season": b.par_season.round(1), "Scoring": b.score.round(2), "Possession": b.poss.round(2),
                    "Faceoffs": b.fo.round(2), "Saves": b.save.round(2), "Pos rank": b.role_rank.astype(int)})
P.table(out, logo_team="tm", height=760)
with st.expander("How PAR works"):
    st.markdown("""
Each game a player earns value from what the box score and play-by-play record:

* **Scoring**: goals minus shots × a replacement shooting % (85% of the D1 average), plus 0.5 per assist.
* **Possession**: 0.15 per ground ball, 0.35 per caused turnover, −0.35 per turnover.
* **Faceoffs**: 0.10 per faceoff won above 50%.
* **Saves** (goalies): saves above what an average D1 goalie would make on the same shots on goal.

**PAR** = value minus the replacement level for the role (the 20th percentile of regulars, 6+ games, in that season).
PAR per game is shrunk toward 0 by 4 games (14 for goalies, whose numbers repeat far less year to year).
The weights come from a regression of game margin on net faceoffs, ground balls and turnovers; team PAR tracks goal
margin with a correlation of 0.84.
""")
