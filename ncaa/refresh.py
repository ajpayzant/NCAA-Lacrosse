"""One full refresh: new scoreboards / box scores -> lake -> rosters + schedule -> projections -> pre-game freeze.

    python -m ncaa.refresh            # what the GitHub Action runs
    python -m ncaa.refresh --no-fetch # rebuild from cached raw data only
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import lake, project as PJ, rosters as RO, schedule as SC, sources as S
from .paths import CURRENT_SEASON, FIRST_BOX_SEASON, LAKE, PREMATCH


def d1_teams(season: int = CURRENT_SEASON) -> list[str]:
    """D1 programmes = teams with 8+ games against each other last season, plus any new ones on this season's
    published D1 schedule (two D1 opponents)."""
    G = pd.read_parquet(LAKE / "games.parquet")
    prev = G[G.season == season - 1]
    c = pd.concat([prev.home, prev.away]).value_counts()
    core = set(c[c >= 8].index)
    return sorted(core)


def conferences(season: int = CURRENT_SEASON) -> dict:
    T = pd.read_parquet(LAKE / "team_seasons_meta.parquet")
    T = T[T.conf_seo != ""].sort_values("season")
    return T.groupby("team").conf_seo.last().to_dict()


def fetch_recent(days_back: int = 6):
    """Re-pull the last few days of scoreboards (+ box scores of new finals) and the next few weeks."""
    today = dt.date.today()
    days = [today - dt.timedelta(days=i) for i in range(days_back, -1, -1)]
    for d in days:
        if d.month < 2 or d.month > 6:
            continue
        for g in S.scoreboard(d, refresh=True):
            gg = g["game"]
            if gg.get("gameState") == "final" and d.year >= FIRST_BOX_SEASON:
                gid = gg["url"].split("/")[-1]
                S.game_json(gid, "boxscore", refresh=True)
                S.game_json(gid, "play-by-play", refresh=True)


def run(fetch: bool = True):
    t0 = time.time()
    if fetch:
        fetch_recent()
    lake.build()
    d1 = d1_teams()
    if fetch:
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(lambda t: S.roster(t, CURRENT_SEASON, refresh=dt.date.today().weekday() == 0), d1))
            list(ex.map(lambda t: S.school_schedule(t, CURRENT_SEASON, refresh=dt.date.today().weekday() in (0, 3)), d1))
    RO.build(d1)
    sch = SC.build(fetch=fetch)
    sch.to_parquet(LAKE / "schedule_known.parquet")
    full = SC.with_placeholders(sch, d1)
    full.to_parquet(LAKE / "schedule.parquet")
    precompute(full, d1)
    meta = dict(built_at=pd.Timestamp.now(tz="UTC").isoformat(), season=CURRENT_SEASON, d1=len(d1),
                known_games=int(len(sch[sch.home.isin(d1) & sch.away.isin(d1)])), placeholder_games=int(full.placeholder.sum()))
    pd.DataFrame([meta]).to_parquet(LAKE / "meta.parquet")
    print(f"refresh done in {time.time() - t0:.0f}s", meta)


def precompute(sched: pd.DataFrame, d1: list[str]):
    T = PJ.load()
    T["schedule"] = sched
    asof = pd.Timestamp(dt.date.today())
    ctx = PJ.Context(T, asof)
    ov = PJ.load_overrides()
    up = sched[(sched.hg.isna()) & (sched.date >= asof) & ~sched.placeholder & sched.home.isin(d1) & sched.away.isin(d1)]
    nxt = up[up.date <= up.date.min() + pd.Timedelta(days=8)] if len(up) else up
    G, Pp = [], []
    for r in nxt.itertuples():
        g = ctx.game(r.home, r.away, ov, neutral=bool(r.neutral))
        mk = g["markets"]
        key = f"{r.date:%Y%m%d}-{r.away}-{r.home}"
        G.append(dict(key=key, game_id=r.game_id, date=r.date, start_epoch=r.start_epoch, home=r.home, away=r.away,
                      neutral=bool(r.neutral), xg_home=g["mu_h"], xg_away=g["mu_a"], p_home=mk["p_home"],
                      p_ot=mk["p_ot"], exp_total=mk["exp_total"], exp_margin=mk["exp_margin"], total_line=mk["total"],
                      p_over=mk["p_over"], spread=mk["spread"], fav_home=mk["fav_home"], p_fav_cover=mk["p_fav_cover"],
                      home_goalie=g["lineups"][r.home]["goalie_name"], away_goalie=g["lineups"][r.away]["goalie_name"]))
        P = g["players"].copy()
        for c in [c for c in P.columns if c.endswith("_lad")]:
            P[c] = P[c].map(lambda x: json.dumps(x) if isinstance(x, list) else None)
        Pp.append(P.assign(key=key, date=r.date))
    sim = PJ.season_sim(ctx, sched, d1, conferences(), ov)
    ps, gs = PJ.player_season(ctx, sim, ov)
    pd.DataFrame(G).to_parquet(LAKE / "proj_games.parquet")
    (pd.concat(Pp, ignore_index=True) if Pp else pd.DataFrame()).to_parquet(LAKE / "proj_props.parquet")
    sim["table"].to_parquet(LAKE / "proj_standings.parquet")
    sim["schedule"].to_parquet(LAKE / "proj_schedule.parquet")
    ps.to_parquet(LAKE / "proj_player_season.parquet")
    gs.to_parquet(LAKE / "proj_goalie_season.parquet")
    ctx.RR.assign(name=ctx.names.reindex(ctx.RR.index).to_numpy()).to_parquet(LAKE / "ratings_players.parquet")
    ctx.GR.assign(name=ctx.names.reindex(ctx.GR.index).to_numpy()).to_parquet(LAKE / "ratings_goalies.parquet")
    tr = pd.DataFrame(dict(team=ctx.TR["att"].index, att=ctx.TR["att"].to_numpy(), dfn=ctx.TR["dfn"].reindex(ctx.TR["att"].index).to_numpy()))
    tr["margin"] = [ctx.team_rating(t) for t in tr.team]
    tr["fo"] = tr.team.map(ctx.TR["fo"]); tr["clr"] = tr.team.map(ctx.TR["clr"])
    tr.to_parquet(LAKE / "ratings_teams.parquet")
    # freeze pre-game projections for games today (graded later)
    today = pd.DataFrame(G)
    if len(today):
        today = today[today.date == asof]
        for r in today.itertuples():
            f = PREMATCH / f"{r.key}.json"
            if not f.exists():
                f.write_text(json.dumps({k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in r._asdict().items()
                                         if k != "Index"}, default=str))


if __name__ == "__main__":
    run(fetch="--no-fetch" not in sys.argv)
