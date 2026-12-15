"""Player season-total backtest: player_season run as of opening day (and mid-season) for past seasons vs actual totals.

    python research/season_totals_backtest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import season_backtest as SB  # noqa: E402
from ncaa import project as PJ  # noqa: E402

T = PJ.load()
pg = T["player_games"]
for frac in (0.0, 0.5):
    for s in (2023, 2024, 2025, 2026):
        reg, d1, conf, post = SB.season_inputs(T, s)
        asof = reg.date.iloc[int(len(reg) * frac)].normalize() if frac else reg.date.min().normalize()
        ctx = PJ.Context(T, asof)
        sched = reg[["date", "home", "away", "neutral", "game_id", "hg", "ag"]].copy()
        done = sched.date < asof
        sched["state"] = np.where(done, "final", "pre"); sched.loc[~done, ["hg", "ag"]] = np.nan
        sched["source"] = "ncaa"; sched["placeholder"] = False; sched["postseason"] = False
        sim = PJ.season_sim(ctx, sched, d1, conf, {}, n=2000, seed=s, field_size=len(set(post.home) | set(post.away)))
        ps, _ = PJ.player_season(ctx, sim, {})
        x = pg[(pg.season == s) & pg.played & (pg.g_sec == 0)]
        a = x.groupby("pid").agg(gp_act=("game_id", "nunique"), g_=("g", "sum"), a_=("a", "sum"))
        a["pts_act"] = a.g_ + a.a_
        m = ps.set_index("player").join(a, how="inner")
        top = m.nlargest(25, "proj_pts")
        ta = m.nlargest(25, "pts_act")
        full = m[m.gp_act >= 12]
        print(f"@{frac:.1f} {s}: proj #1 {m.proj_pts.max():.0f} / actual #1 {a.pts_act.max():.0f} | top-25 by projection: proj "
              f"{top.proj_pts.mean():.1f} actual {top.pts_act.mean():.1f} | actual top-25: proj {ta.proj_pts.mean():.1f} actual "
              f"{ta.pts_act.mean():.1f} | 12+gp MAE {np.abs(full.proj_pts - full.pts_act).mean():.1f} bias "
              f"{(full.proj_pts - full.pts_act).mean():+.1f} | games proj {full.proj_gp.mean():.1f} actual {full.gp_act.mean():.1f}",
              flush=True)
