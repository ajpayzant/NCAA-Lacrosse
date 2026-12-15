from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LAKE = DATA / "lake"            # committed parquet tables the apps read
RAW = DATA / "raw"              # not committed: raw json (scoreboards, box scores, pbp)
CACHE = DATA / "cache"          # not committed: misc downloads
PREMATCH = DATA / "prematch"    # committed frozen pre-game projections (grading)
OVERRIDES = DATA / "overrides"
for p in (LAKE, RAW, CACHE, PREMATCH, OVERRIDES):
    p.mkdir(parents=True, exist_ok=True)

SPORT = "lacrosse-men"          # ncaa.com sport slug
DIVISION = "d1"
CURRENT_SEASON = 2027           # season label = spring year
FIRST_SCORE_SEASON = 2013       # scoreboard results available from here
FIRST_BOX_SEASON = 2022         # ncaa.com player box scores + play-by-play available from here
FIRST_PLAYER_SEASON = 2013      # player box scores from the school-site archive (archive/) from here (thin 2012-13)
