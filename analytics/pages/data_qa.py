"""Data checks: how complete and consistent the lake is, season by season."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P

P.init_page("Data checks", "Coverage and consistency of the data, season by season", kicker="Reference")
g = D.games()
tg = D.lake("team_games")
pg = D.player_games()
gl = D.lake("goals")
gpg = gl.groupby(["game_id", "team"]).size()
tgi = tg.set_index(["game_id", "team"])
match = (gpg.reindex(tgi.index) == tgi.gf)
tg = tg.assign(goal_log_match=match.to_numpy(), has_pbp=tgi.index.isin(gpg.index))
fp = pg[pg.g_sec == 0]
boxg = fp.groupby(["game_id", "team"]).g.sum()
tg["box_goals_match"] = (boxg.reindex(tgi.index) == tgi.gf).to_numpy()
gk = pg[pg.g_sec > 0].groupby(["game_id", "team"]).size()
tg["goalie_found"] = tgi.index.isin(gk.index)
s = tg.groupby("season").agg(games=("game_id", "nunique"), box=("has_box", "mean"), pbp=("has_pbp", "mean"),
                             box_goals=("box_goals_match", "mean"), goal_log=("goal_log_match", "mean"),
                             goalie=("goalie_found", "mean"), faceoffs=("foa", lambda x: (x.fillna(0) > 0).mean())).reset_index()
s.loc[s.season < 2022, ["pbp", "goal_log"]] = None
st.dataframe(s.rename(columns={"season": "Season", "games": "Games", "box": "Box score", "pbp": "Play-by-play",
                               "box_goals": "Box goals = score", "goal_log": "Goal log = score", "goalie": "Goalie found",
                               "faceoffs": "Faceoffs parsed"}),
             hide_index=True, width="stretch", column_config={c: P.PCT for c in ["Box score", "Play-by-play", "Box goals = score",
                                                                                   "Goal log = score", "Goalie found", "Faceoffs parsed"]})
st.caption("Share of team-games. Box scores 2013-2021 come from school sites (no play-by-play goal log); 2022+ from "
           "ncaa.com, with 2022 player stats rebuilt from the play-by-play.")
src = tg[tg.season >= 2013].groupby(["season", "box_src"]).size().unstack(fill_value=0)
P.section("Where player stats came from", "box = ncaa.com box score; pbp = rebuilt from the ncaa.com play-by-play; "
                                           "school = school athletics-site box score.")
st.dataframe(src, width="stretch")
