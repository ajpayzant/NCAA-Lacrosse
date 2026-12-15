"""Open every Projections page headless (APP_PAGE=<key>) with AppTest and report exceptions."""
import os, sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT = Path(__file__).resolve().parents[1]
PAGES = ["slate", "game", "props", "lineups", "player", "standings", "tournament", "tewaaraton", "season_players", "teams", "results",
         "leaders", "team_ratings", "history", "model"]
bad = 0
for p in (sys.argv[1:] or PAGES):
    os.environ["APP_PAGE"] = p
    at = AppTest.from_file(str(ROOT / "projections_app.py"), default_timeout=900)
    at.run()
    errs = [str(e.value)[:600] for e in at.exception]
    bad += bool(errs)
    print(f"{p:15s}", "OK" if not errs else errs, flush=True)
sys.exit(1 if bad else 0)
