# NCAA men's lacrosse historic archive

One dataset that every model and app reads. **Raw pages are write-once**: each page is downloaded once, stored compressed, and logged. Cleaning, matching and new features are rebuilt from the raw pages and never touch the network.

```
archive/
  raw/school/{team}/{season}/      school athletics-site pages (gzip)
        stats.html.gz              season cumulative stats (games played / games started, every stat)
        roster.html.gz             season roster (listed position, class, height, weight, hometown, high school)
        box/{box_id}.html.gz       every game's box score (starters + positions, goalie minutes, team stats by quarter,
                                   scoring summary, play-by-play)
  raw/ncaa/...                     ncaa.com JSON (scoreboards, box scores, play-by-play, rosters, schedules), one gzip per
                                   file, mirroring data/raw; built by pack_ncaa.py (idempotent)
  manifest_ncaa.jsonl              pack log: path (relative to raw/ncaa, without .gz), sha1 of the raw JSON, bytes, packed_at
  manifest_school.jsonl            append-only fetch log: url, path, status, bytes, sha1, fetched_at, kind, team, season
  clean/*.parquet                  parsed + validated tables (below), rebuilt by `python archive/build.py`
  fetch_school.py                  downloader (resumable, polite, skips anything already stored)
  parse_school.py                  page parsers (standard library only)
  build.py                         raw -> clean
data/raw/                          ncaa.com JSON (scoreboards 2013+, box scores + play-by-play 2022+), same rule
data/lake/                         ncaa.com-derived tables used by the apps (ncaa/lake.py)
```

## Sources and coverage

| Source | What | Seasons |
|---|---|---|
| ncaa.com, through the ncaa-api.henrygd.me relay | scores, schedule, NCAA bracket, box scores, play-by-play | scores 2014+ (partial 2014–16); box and play-by-play 2022+ |
| School sites (Sidearm platform), 73 of 77 D1 programmes | box scores with starters, goalie minutes, team stats by quarter; rosters; season stats | 2012–2026, varies by school (most from about 2015–2017) |
| ESPN | upcoming schedule only | current |

The 4 schools without a usable school site are Harvard (bot protection), Notre Dame, Penn State and Virginia (non-Sidearm platforms). Their games against covered schools are still captured from the opponent's box score: 98.8% of D1 games 2016–26 have at least one covered side.

## Clean tables (`archive/clean/`)

| Table | Grain | Key columns |
|---|---|---|
| `sb_games` | school box score | box_id, owner (school whose site), season, date, game_id (ncaa.com id, or `school-YYYYMMDD-a-b` when ncaa.com lacks the game), home, away, hg, ag, goals_match, source |
| `sb_player_games` | player × box score | game_id, team (slug), name, nkey (normalised name), num, rid (school roster id), **starter**, **start_pos** (A/M/D/G/LSM/SSDM/FO), g, a, sh, sog, gb, to, ct, fow, foa, pen |
| `sb_goalie_games` | goalie × box score | game_id, team, name, **sec** (exact time in net), ga, sv, dec |
| `sb_team_periods` | stat × team × box score | game_id, stat (Shots, Shots on Goal, Saves, Ground Balls, Turnovers, Clears, Face Offs, Extra Man Opportunities, Penalties ...), team_label, periods (`a|b|c|d`), total |
| `sb_rosters` | player × team × season | name, num, pos (as listed), pos_norm, cls, height, weight, hometown, school |
| `sb_season_stats` | player × team × season | name, gp, **gs** (games started), rid, raw (every column as JSON) |
| `manifest` | url | status, bytes, sha1, fetched_at |
| `parse_log` | raw file | error |

A D1-vs-D1 game covered by both schools appears **twice** in the `sb_*` tables (once per owner). Treat that as a cross-check, and dedupe on (game_id, team, nkey) when aggregating.

## Rules
- **Never edit raw pages.** Fix parsers and rebuild.
- **Download politely:** one request per site every 1.5 s, at most 8 sites in parallel, backoff on 429/5xx. Each site's robots.txt allows `/sports/` and `/boxscore.aspx`.
- **Incremental updates:** re-running `fetch_school.py` fetches only new seasons and games.
- **Never store secrets here.**
