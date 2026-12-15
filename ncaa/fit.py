"""Fit the game model on walk-forward features -> data/lake/model_coef.json + backtest_summary.parquet.

    python -m ncaa.fit
Team-only rows (all seasons) fit b0, b1, b5 and the FO term; lineup + goalie terms are fitted on box-score games (2013+).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import skellam

from .paths import CACHE, LAKE


def design(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, o in [("h", "a"), ("a", "h")]:
        d = pd.DataFrame(dict(game_id=f.game_id, season=f.season, date=f.date, postseason=f.postseason,
                              home=((s == "h") & ~f.neutral) * 1.0, y=(f.hg if s == "h" else f.ag),
                              xg=f[f"s_{s}"], fo_edge=f[f"{s}_fo"] - f[f"{o}_fo"]))
        for c, src in [("lg", f"{s}_g"), ("usual", f"{s}_usual"), ("osv", f"{o}_sv"), ("fo_man", f"{s}_fo_man"),
                       ("ofo_man", f"{o}_fo_man")]:
            d[c] = f[src] if src in f else np.nan
        d["lgsv"] = f["lg_sv"] if "lg_sv" in f else np.nan
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    # matchup FO edge: use the FO men's ratings when known, else team rates
    fm = d.fo_man.notna() & d.ofo_man.notna()
    d.loc[fm, "fo_edge"] = d.loc[fm, "fo_man"] - d.loc[fm, "ofo_man"]
    d["has_box"] = d.lg.notna() & d.usual.notna() & d.osv.notna()
    return d


def X(d):
    lin = np.where(d.has_box, np.log(d.lg.clip(1) / d.usual.clip(1)), 0.0)
    gk = np.where(d.has_box, np.log((1 - d.osv) / (1 - d.lgsv)), 0.0)
    return np.column_stack([np.ones(len(d)), np.log(d.xg.clip(2)), lin, gk, d.fo_edge.fillna(0), d.home])


GK_COEF = 1.0   # goalie term is fixed, not fitted: see main()


def pois(Xm, y, ridge=1e-4, fixed=None):
    """Poisson IRLS. fixed={col: value} holds columns at a set coefficient (offset)."""
    fixed = fixed or {}
    if fixed:
        free = [i for i in range(Xm.shape[1]) if i not in fixed]
        off = sum(Xm[:, i] * v for i, v in fixed.items())
        bf = _pois(Xm[:, free], y, ridge, off)
        b = np.zeros(Xm.shape[1])
        b[free] = bf
        for i, v in fixed.items():
            b[i] = v
        return b
    return _pois(Xm, y, ridge, 0.0)


def _pois(Xm, y, ridge, off):
    b = np.zeros(Xm.shape[1]); b[0] = np.log(y.mean())
    for _ in range(60):
        eta = Xm @ b + off
        mu = np.exp(np.clip(eta, -5, 5)); z = Xm @ b + (y - mu) / mu
        b = np.linalg.solve(Xm.T @ (Xm * mu[:, None]) + ridge * np.eye(len(b)), Xm.T @ (mu * z))
    return b


def pwin(ph, pa, tie_share=0.5):
    return 1 - skellam.cdf(0, ph, pa) + tie_share * skellam.pmf(0, ph, pa)


def summary(g: pd.DataFrame, label: str) -> dict:
    g = g.dropna(subset=["ph", "pa", "yh", "ya"])
    ph, pa, yh, ya = g.ph, g.pa, g.yh, g.ya
    hw = (yh > ya).astype(float)
    m, t = ph - pa, ph + pa
    return {"Model": label, "Games": len(g), "Margin corr": round(np.corrcoef(m, yh - ya)[0, 1], 3),
            "Margin MAE": round(np.abs((yh - ya) - m).mean(), 2), "Total corr": round(np.corrcoef(t, yh + ya)[0, 1], 3),
            "Total MAE": round(np.abs((yh + ya) - t).mean(), 2), "Winner %": round(100 * ((m > 0) == (yh > ya)).mean(), 1),
            "Brier": round(((pwin(ph, pa) - hw) ** 2).mean(), 4)}


def main(first_eval=2017):
    f = pd.read_parquet(CACHE / "bt_features.parquet")
    f = f[f.h_seen & f.a_seen]
    d = design(f)
    d = d[d.season >= first_eval - 1]
    pred = pd.Series(index=d.index, dtype=float)
    wf = {}
    for s in sorted(d.season.unique()):
        tr, te = d[d.season < s], d[d.season == s]
        if s < first_eval or len(tr) < 500:
            continue
        # Goalie term: the team ratings already include each team's usual goalie, so a league-relative save %
        # double counts (the fitted sign comes out negative). Fit with it off; the game model applies it only
        # for a goalie different from the usual one, at GK_COEF (goals ~ (1 - sv) at fixed shots on goal).
        b = pois(X(tr), tr.y.to_numpy(float), fixed={3: 0.0})
        if tr.has_box.sum() < 300:          # no box-era training data yet: lineup term off
            b[2] = 0
        pred[te.index] = np.exp(X(te) @ b)
        wf[int(s)] = [round(float(v), 4) for v in b]
    d["p"] = pred
    b = pois(X(d), d.y.to_numpy(float), fixed={3: 0.0})
    b[3] = GK_COEF
    rows = []
    def pairs(x, col):
        h, a = x[x.home.eq(1) | (x.groupby("game_id").cumcount() == 0)], None
        w = x.pivot_table(index=["game_id", "season"], columns=x.groupby("game_id").cumcount(), values=[col, "y"])
        return pd.DataFrame(dict(ph=w[col][0], pa=w[col][1], yh=w["y"][0], ya=w["y"][1])).reset_index()
    dd = d.dropna(subset=["p"])
    allg = pairs(dd, "p")
    raw = pairs(dd, "xg")
    rows.append(summary(raw, "Team ratings only"))
    rows.append(summary(allg, "Full model"))
    boxg = pairs(dd[dd.has_box], "p")
    new = dd[dd.season >= 2022]
    if len(new) > 100:      # fixed window, comparable with earlier runs
        rows.append(summary(pairs(new, "xg"), "Team ratings only (2022+)"))
        rows.append(summary(pairs(new, "p"), "Full model (2022+)"))
    if len(boxg) > 100:
        rows.append(summary(pairs(dd[dd.has_box], "xg"), "Team ratings only (box-score games)"))
        rows.append(summary(boxg, "Full model (box-score games)"))
    for s, x in allg.groupby("season"):
        rows.append(summary(x, f"Full model {s}"))
    # tie boost: match regulation-tie (OT) rate
    G = pd.read_parquet(LAKE / "games.parquet")
    known = G[G.periods.fillna(0) >= 4]                  # ncaa.com reports periods reliably from 2024
    rate = known.groupby("season").ot.mean()
    known = known[known.season.isin(rate[rate > 0.02].index)]   # 2022-23 barely flag OT
    ot_rate = float(known.ot.mean())
    tb = 0.0
    for cand in np.arange(0, 1.01, 0.05):
        from .model import score_matrix
        sim = np.mean([np.trace(score_matrix(r.ph, r.pa, {"tie_boost": cand})) for r in allg.sample(min(600, len(allg)), random_state=0).itertuples()])
        if sim >= ot_rate:
            tb = float(cand)
            break
    hot = known[known.ot & ~known.neutral]
    # home OT win rate, shrunk to 0.5 by 200 games (111 OT games is far too few to trust 0.43 over 0.5)
    ot_home = float(((hot.hg > hot.ag).sum() + 100) / (len(hot) + 200))
    pdf = pd.DataFrame(rows)
    pdf.to_parquet(LAKE / "backtest_summary.parquet")
    # assists per goal and SOG share from the box era
    tg = pd.read_parquet(LAKE / "team_games.parquet")
    tb_ = tg[tg.has_box]
    C = {"b": [round(float(v), 4) for v in b], "tie_boost": round(tb, 2), "ot_home": round(ot_home, 3),
         "apg": round(float(tb_.a.sum() / tb_.gf.sum()), 3), "ot_rate": round(ot_rate, 4),
         "b_walk": {str(k): v[:3] + [GK_COEF] + v[4:] for k, v in wf.items()}}   # coefs fitted on seasons < key
    (LAKE / "model_coef.json").write_text(json.dumps(C, indent=1))
    print(pdf.to_string(index=False))
    print("coef", C)


if __name__ == "__main__":
    main()
