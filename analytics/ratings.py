"""PAR: points (goals) added per game above a replacement player at the same position.

One goal-scale for every role, in the spirit of the PLL tool's PAR and the NLL tool's GAR. Per player-game:
    scoring   = goals - shots * replacement shooting %   (finishing above replacement on his own shot volume)
                + 0.5 * assists
    possession= 0.15 * ground balls + 0.35 * caused turnovers - 0.35 * turnovers
    faceoffs  = 0.10 * (faceoff wins - 0.5 * faceoffs taken)            (net win worth ~0.14 goals of margin, halved)
    goalie    = saves - shots on goal faced * league save %             (goals saved above average)
Weights come from a team-game regression of margin on net faceoffs, ground balls and turnovers (2022-26):
faceoff +0.14, ground ball +0.29 (shares credit with turnovers), turnover -0.44 per net unit; assists get half a goal.
Replacement level = the 20th percentile per-game value among regulars (6+ games) at the position, by season;
PAR = value - replacement. Season PAR is shrunk toward 0 by k = 4 games (14 for goalies, whose value barely repeats).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

W = dict(a=0.5, gb=0.15, ct=0.35, to=-0.35, fo=0.10)
K_SHRINK = 4.0
K_SHRINK_G = 14.0        # goalie value repeats far less (year-to-year r 0.21 vs 0.4-0.6 for skaters): shrink harder
REPL_Q = 0.20


def game_values(pg: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    p = pg.copy()
    fp = p.g_sec == 0
    lg_shp = p[fp].groupby("season").apply(lambda x: x.g.sum() / max(x.sh.sum(), 1))
    repl_shp = lg_shp * 0.85                         # replacement finishes 15% worse than average
    p["v_score"] = np.where(fp, p.g - p.sh * p.season.map(repl_shp) + W["a"] * p.a, 0.0)
    p["v_poss"] = np.where(fp, W["gb"] * p.gb + W["ct"] * p.ct + W["to"] * p.to, W["gb"] * p.gb)
    p["v_fo"] = np.where(fp, W["fo"] * (p.fow - 0.5 * p.foa), 0.0)
    gk = ~fp
    sf = p.sv + p.ga
    lg_sv = p[gk].groupby("season").apply(lambda x: x.sv.sum() / max((x.sv + x.ga).sum(), 1))
    p["v_save"] = np.where(gk, p.sv - sf * p.season.map(lg_sv), 0.0)
    p["value"] = p.v_score + p.v_poss + p.v_fo + p.v_save
    p["role"] = np.where(gk, "G", p.pos)
    # replacement per season x role
    reg = p.groupby(["season", "pid"]).game_id.transform("nunique") >= 6
    pgv = p[reg].groupby(["season", "role", "pid"]).value.mean().reset_index()
    repl = pgv.groupby(["season", "role"]).value.quantile(REPL_Q)
    p["repl"] = [repl.get((s, r), 0.0) for s, r in zip(p.season, p.role)]
    p["par"] = p.value - p.repl
    return p


def season_board(P: pd.DataFrame) -> pd.DataFrame:
    b = P.groupby(["season", "pid"]).agg(name=("name", "last"), team=("team", lambda s: "/".join(dict.fromkeys(s))),
                                         role=("role", lambda s: s.mode().iat[0]), gp=("game_id", "nunique"),
                                         par_tot=("par", "sum"), score=("v_score", "mean"), poss=("v_poss", "mean"),
                                         fo=("v_fo", "mean"), save=("v_save", "mean"), repl=("repl", "mean"),
                                         g=("g", "sum"), a=("a", "sum"), gb=("gb", "sum"), ct=("ct", "sum"),
                                         fow=("fow", "sum"), foa=("foa", "sum"), sv=("sv", "sum"), ga=("ga", "sum")).reset_index()
    b["par_g_raw"] = b.par_tot / b.gp
    k = np.where(b.role == "G", K_SHRINK_G, K_SHRINK)
    b["par_g"] = b.par_tot / (b.gp + k)              # shrunk per-game PAR (ranking)
    b["par_season"] = b.par_g * b.gp                 # shrunk season total
    b["rank"] = b.groupby("season").par_g.rank(ascending=False, method="min")
    b["role_rank"] = b.groupby(["season", "role"]).par_g.rank(ascending=False, method="min")
    return b.sort_values(["season", "par_g"], ascending=[False, False])
