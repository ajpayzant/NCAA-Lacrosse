"""Season + NCAA tournament backtest: the app's season_sim run as of opening day (and at points in the season)
for every past season, compared with what happened.

Ratings and rosters as of the date only (Context handles past seasons: players seen before the date, last season's
players before a team's first game). Schedule = that season's real regular-season + conference-tournament games;
games before the date count as played. Field size: 16 before 2022, 18 since (the sim always plays 18; teams 17-18
only matter for the play-ins).

    python research/season_backtest.py [frac ...]        # default 0 (preseason) and 0.5
Writes research/results/season_backtest.parquet (one row per team-season-frac).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ncaa import project as PJ  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SEASONS = [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]


def season_inputs(T, season):
    g = T["games"]
    gs = g[(g.season == season) & g.hg.notna()]
    reg = gs[~gs.postseason.fillna(False).astype(bool)]
    c = pd.concat([reg.home, reg.away]).value_counts()
    # D1 = teams with 8+ games against other D1 teams (iterate once: games among the 8+ set)
    d1 = set(c[c >= 8].index)
    r2 = reg[reg.home.isin(d1) & reg.away.isin(d1)]
    c2 = pd.concat([r2.home, r2.away]).value_counts()
    d1 = sorted(c2[c2 >= 6].index)
    meta = pd.read_parquet(PJ.LAKE / "team_seasons_meta.parquet")
    m = meta[(meta.season == season) & (meta.conf_seo != "")]
    conf = m.set_index("team").conf_seo.to_dict()
    post = gs[gs.postseason.fillna(False).astype(bool)]
    return reg.sort_values("date"), d1, conf, post


def actuals(reg, post, d1):
    tg = pd.concat([reg.assign(team=reg.home, w=reg.hg > reg.ag), reg.assign(team=reg.away, w=reg.ag > reg.hg)])
    tg = tg[tg.team.isin(d1)]
    a = tg.groupby("team").agg(gp=("w", "size"), wins=("w", "sum"))
    field = set(post.home) | set(post.away)
    rnd = lambda k: set(post[post.ncaa_round == k].home) | set(post[post.ncaa_round == k].away)
    fin = post[post.ncaa_round == 5]
    champ = (fin.home.iat[0] if fin.hg.iat[0] > fin.ag.iat[0] else fin.away.iat[0]) if len(fin) else None
    return a, field, rnd(3), rnd(4), champ


def run(T, season, frac, n=5000, **kw):
    reg, d1, conf, post = season_inputs(T, season)
    asof = reg.date.iloc[int(len(reg) * frac)].normalize() if frac > 0 else reg.date.min().normalize()
    ctx = PJ.Context(T, asof)
    sched = reg[["date", "home", "away", "neutral", "game_id", "hg", "ag"]].copy()
    done = sched.date < asof
    sched["state"] = np.where(done, "final", "pre")
    sched.loc[~done, ["hg", "ag"]] = np.nan
    sched["source"] = "ncaa"; sched["placeholder"] = False; sched["postseason"] = False
    sim = PJ.season_sim(ctx, sched, d1, conf, {}, n=n, seed=season, field_size=len(set(post.home) | set(post.away)), **kw)
    tb = sim["table"].set_index("team")
    a, field, qf, ff, champ = actuals(reg, post, d1)
    return pd.DataFrame({"season": season, "frac": frac, "team": tb.index, "gp": a.gp.reindex(tb.index).to_numpy(),
                         "actual_w": a.wins.reindex(tb.index).to_numpy(), "proj_w": tb.proj_w.to_numpy(),
                         "w_p10": tb.w_p10.to_numpy(), "w_p90": tb.w_p90.to_numpy(), "p_ncaa": tb.ncaa.to_numpy(),
                         "p_qf": tb.qf.to_numpy(), "p_ff": tb.semi.to_numpy(), "p_champ": tb.champion.to_numpy(),
                         "rating": tb.rating.to_numpy(), "made": [t in field for t in tb.index],
                         "made_qf": [t in qf for t in tb.index], "made_ff": [t in ff for t in tb.index],
                         "champion": [t == champ for t in tb.index], "field_size": len(field),
                         "strength_sd": sim["strength_sd"]})


def main(fracs=(0.0, 0.5)):
    T = PJ.load()
    rows = []
    for f in fracs:
        for s in SEASONS:
            r = run(T, s, f)
            rows.append(r)
            ch = r[r.champion]
            rk = int((r.p_champ > ch.p_champ.iat[0]).sum()) + 1 if len(ch) else -1
            print(f"{s} @{f:.2f}: wins MAE {np.abs(r.proj_w - r.actual_w).mean():.2f} | champ "
                  f"{ch.team.iat[0] if len(ch) else '-'} {ch.p_champ.iat[0] if len(ch) else 0:.1%} rank {rk} | "
                  f"fav {r.loc[r.p_champ.idxmax(), 'team']} {r.p_champ.max():.0%}", flush=True)
    D = pd.concat(rows, ignore_index=True)
    D.to_parquet(OUT / "season_backtest.parquet")
    return D


if __name__ == "__main__":
    main(tuple(float(x) for x in sys.argv[1:]) or (0.0, 0.5))
