# NCAA Lacrosse Projections & Analytics

Division I men's lacrosse, built like the PLL and NLL tools. It has two Streamlit apps on one data lake. There are no odds anywhere: projections come from game data only.

| App | Run | Port |
|---|---|---|
| Projections: games, props, lineups, season sims, NCAA tournament odds | `streamlit run projections_app.py --server.port 8720` | 8720 |
| Analytics: league, team and player stats and history, PAR ratings | `streamlit run analytics_app.py --server.port 8730` | 8730 |

`run_apps.bat` starts both.

## Data

| What | Source | Seasons |
|---|---|---|
| Scores, schedule, NCAA tournament rounds and seeds | ncaa.com scoreboards (via the open `ncaa-api.henrygd.me` proxy) | 2014+ (2014-16 partial) |
| Box scores, play-by-play | ncaa.com game centre | 2022+ |
| Upcoming schedule | ncaa.com + ESPN scoreboard + school Sidearm schedule pages | current |
| Rosters (class, position, number) | school athletics sites (Sidearm / WMT) | current |
| Logos | ncaa.com school logo CDN | – |

Notes:

- **Faceoffs, clears and extra-man** are parsed from the play-by-play, because the box score has none.
- **Goalies** are identified from the play-by-play. Their saves are opponent shots on goal minus goals allowed while in net.
- **Positions** are inferred from stats, because box scores leave them blank. A G/FO stats position overrides the roster.
- **Player keys** are `team:normalised name`, with transfers linked across seasons; ncaa.com has no player IDs.
- **2022 box scores** have zeroed stats, so they are rebuilt from the play-by-play.
- **stats.ncaa.org is not used:** it blocks automated access.

## Pipeline

```
python research/pull_history.py        # one-off: every scoreboard 2013+ and every box score / play-by-play 2022+
python -m ncaa.backtest 2016 2026      # walk-forward features (data/cache)
python -m ncaa.fit                     # model coefficients + backtest summary -> data/lake
python -m ncaa.refresh [--no-fetch]    # lake -> rosters -> schedule -> projections -> pre-game freeze
python -m ncaa.retro 2025 2026         # retro projections for the History page
```

Modules:

- `ncaa/lake.py`: the raw JSON → parquet tables.
- `ncaa/ratings.py`: team ratings (Poisson ridge) and shrunk player rates.
- `ncaa/model.py`: expected goals, score matrix and markets.
- `ncaa/project.py`: game context and season sim (conference auto bids, the 18-team NCAA bracket, 5,000 sims).
- `ncaa/lineups.py`: lineup slots and active/inactive overrides.
- `ncaa/awards.py`: Tewaaraton Award prices (refit with `python -m ncaa.awards fit`; research in `research/tewaaraton.py`).

Research / backtests:

- `research/season_backtest.py` + `research/season_eval.py`: the season sim and NCAA tournament run from opening day and
  mid-season for 2014-2026, scored against what happened.
- `research/tewaaraton.py`: Tewaaraton model, scored leave-one-season-out (each season priced by a model that never saw it).

### Schedule placeholders

The schedule is often unpublished for part of the season. For those teams, last season's matchups stand in, flagged as `placeholder`. They count in the season sim, but never appear as games on the slate.

## Overrides

Overrides change the model's input ratings in real units, such as shots per game, shooting %, save % or team strength. They never edit the final projections.

- Locally they're stored in `data/overrides/ncaa_overrides.json`.
- On Streamlit Cloud they're stored in a gist (set `GIST_ID` and `GIST_TOKEN` in secrets).

## Refresh

`.github/workflows/refresh.yml` runs `python -m ncaa.refresh` every 3 hours February–May (daily otherwise) and commits `data/lake` + `data/prematch`.

The raw JSON cache lives in the Actions cache. Its first run seeds from a `raw-archive` release asset:

```
tar czf raw.tar.gz data/raw
gh release create raw-archive raw.tar.gz
```

## Tests

```
python tests/smoke_app.py          # every Projections page, headless
python tests/smoke_analytics.py    # every Analytics page, headless
```
