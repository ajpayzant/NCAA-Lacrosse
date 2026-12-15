"""NCAA Lacrosse Analytics: D1 men's league, team and player history from the data lake. No projections, no odds.

    streamlit run analytics_app.py

The stats companion to the Projections app (projections_app.py), laid out like the PLL and NLL Analytics apps. Pages live in
analytics/pages/; shared loaders in analytics/data.py, the player rating in analytics/ratings.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
st.set_page_config(page_title="NCAA Lacrosse Analytics", page_icon="data:image/png;base64," + __import__("base64").b64encode((Path(__file__).resolve().parent / "assets" / "ncaa_icon.png").read_bytes()).decode(), layout="wide", initial_sidebar_state="expanded")
from analytics import page as P  # noqa: E402
from ncaa.brand import LEAGUE_LOGO  # noqa: E402

st.logo(LEAGUE_LOGO, size="large", link="https://www.ncaa.com/sports/lacrosse-men/d1")

PAGE_DIR = ROOT / "analytics" / "pages"
_start = os.environ.get("APP_PAGE", "home")   # headless tests pick the page to open
SECTIONS = {
    "League": [("home", "home.py", "Home", ":material/home:"),
               ("league", "league_overview.py", "League overview", ":material/leaderboard:"),
               ("schedule", "schedule.py", "Schedule & results", ":material/calendar_month:"),
               ("game", "game_centre.py", "Game Center", ":material/scoreboard:"),
               ("leaderboards", "leaderboards.py", "Leaderboards", ":material/emoji_events:")],
    "Teams": [("teams", "team_profiles.py", "Team profiles", ":material/groups:"),
              ("styles", "team_styles.py", "Team styles", ":material/insights:"),
              ("compare_teams", "compare_teams.py", "Compare teams", ":material/compare_arrows:"),
              ("matchup", "matchup.py", "Matchup history", ":material/sports:")],
    "Players": [("ratings", "player_ratings.py", "Player ratings (PAR)", ":material/format_list_numbered:"),
                ("players", "player_profiles.py", "Player profiles", ":material/person:"),
                ("tewaaraton", "tewaaraton.py", "Tewaaraton Award", ":material/military_tech:"),
                ("assists", "assist_network.py", "Assist network", ":material/hub:"),
                ("specialists", "specialists.py", "Goalies & faceoffs", ":material/shield:"),
                ("compare_players", "compare_players.py", "Compare players", ":material/people:")],
    "Reference": [("guide", "data_guide.py", "Stat definitions", ":material/menu_book:"),
                  ("qa", "data_qa.py", "Data checks", ":material/fact_check:")],
}
P.PAGES.update({k: st.Page(PAGE_DIR / f, title=t, icon=ic, url_path=k, default=_start == k)
                for items in SECTIONS.values() for k, f, t, ic in items})
st.navigation({sec: [P.PAGES[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
