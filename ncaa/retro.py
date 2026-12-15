"""Retro projections for finished D1 games: each projected with only data before its date, with the players who
actually played ("actual") and with the lineup the model would have projected that morning ("projected").
Saved to data/lake/retro_games.parquet + retro_players.parquet (Results + History pages). Incremental.

    python -m ncaa.retro 2025 2026
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import model as M
from . import project as PJ
from .paths import LAKE

RUNGS = {"pts": (1, 2, 3, 4, 5), "g": (1, 2, 3), "a": (1, 2), "sog": (1, 2, 3, 4), "gb": (1, 2, 3, 4), "fow": (8, 10, 12, 14)}


def build(seasons, n_sims=3000, modes=("actual", "projected")):
    T = PJ.load()
    g = T["games"]
    D = set(T["rosters"].team) | set(pd.concat([g.home, g.away]).value_counts().loc[lambda s: s >= 20].index)
    g = g[g.season.isin(seasons) & g.home.isin(D) & g.away.isin(D)].sort_values("date")
    have_ids = set(T["player_games"].game_id)
    g = g[g.game_id.isin(have_ids)]
    old_g = pd.read_parquet(LAKE / "retro_games.parquet") if (LAKE / "retro_games.parquet").exists() else pd.DataFrame()
    old_p = pd.read_parquet(LAKE / "retro_players.parquet") if (LAKE / "retro_players.parquet").exists() else pd.DataFrame()
    have = set(old_g.game_id) if len(old_g) else set()
    G, P = [], []
    for d, day in g[~g.game_id.isin(have)].groupby("date"):
        ctx = PJ.Context(T, d)
        if ctx.RR.empty:
            continue
        for r in day.itertuples():
            for mode in modes:
                try:
                    pr = ctx.game(r.home, r.away, {}, n_sims=n_sims, game_id=r.game_id, use_actual=mode == "actual",
                                  neutral=bool(r.neutral))
                except Exception as e:  # noqa: BLE001
                    print("skip", r.game_id, mode, e)
                    continue
                mk = pr["markets"]
                G.append(dict(game_id=r.game_id, season=r.season, date=d, postseason=r.postseason, neutral=r.neutral,
                              home=r.home, away=r.away, hg=r.hg, ag=r.ag, ot=r.ot, mode=mode, xg_home=pr["mu_h"],
                              xg_away=pr["mu_a"], p_home=mk["p_home"], p_ot=mk["p_ot"], exp_total=mk["exp_total"],
                              exp_margin=mk["exp_margin"], total_line=mk["total"], p_over=mk["p_over"], spread=mk["spread"],
                              fav_home=mk["fav_home"], p_fav_cover=mk["p_fav_cover"],
                              home_goalie=pr["lineups"][r.home]["goalie_name"], away_goalie=pr["lineups"][r.away]["goalie_name"]))
                pp = pr["players"]
                keep = ["player", "Player", "Team", "Opp", "Pos", "pts", "g", "a", "sh", "sog", "gb", "ct", "fow", "sv", "ga"]
                p = pp[[c for c in keep if c in pp]].copy()
                for s, ks in RUNGS.items():
                    if f"{s}_lad" in pp:
                        for k in ks:
                            p[f"{s}_{k}"] = [lad[k - 1] if isinstance(lad, list) and k <= len(lad) else np.nan for lad in pp[f"{s}_lad"]]
                for s in ("pts", "g", "a", "sog", "gb", "fow", "sv"):
                    if f"{s}_lad" in pp:
                        bl = [(M.balanced_line(l), l[int(M.balanced_line(l) - .5)]) if isinstance(l, list) and l else (np.nan, np.nan)
                              for l in pp[f"{s}_lad"]]
                        p[f"{s}_line"] = [b[0] for b in bl]
                        p[f"{s}_pline"] = [b[1] for b in bl]
                P.append(p.assign(game_id=r.game_id, mode=mode, date=d))
        print(d.date(), len(day), flush=True)
    if G:
        G = pd.concat([old_g, pd.DataFrame(G)], ignore_index=True)
        P = pd.concat([old_p, pd.concat(P, ignore_index=True)], ignore_index=True)
        G.to_parquet(LAKE / "retro_games.parquet")
        P.to_parquet(LAKE / "retro_players.parquet")
    return G


if __name__ == "__main__":
    build([int(x) for x in sys.argv[1:]] or [2026])
