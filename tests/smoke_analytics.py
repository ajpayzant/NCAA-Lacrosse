"""Open every Analytics page headless (APP_PAGE=<key>) with AppTest and report exceptions."""
import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["home", "league", "schedule", "game", "leaderboards", "teams", "styles", "compare_teams", "matchup", "ratings", "tewaaraton",
         "players", "assists", "specialists", "compare_players", "guide", "qa"]
bad = 0
for p in (sys.argv[1:] or PAGES):
    os.environ["APP_PAGE"] = p
    at = AppTest.from_file(str(ROOT / "analytics_app.py"), default_timeout=600)
    at.run()
    errs = [str(e.value)[:600] for e in at.exception]
    bad += bool(errs)
    print(f"{p:16s}", "OK" if not errs else errs, flush=True)
sys.exit(1 if bad else 0)
