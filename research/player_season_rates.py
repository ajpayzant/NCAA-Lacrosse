"""Season points-per-game model for player season totals (ncaa.project.player_season).

Ratings (ncaa/ratings.py) are tuned for single games and shrink hard; season totals need the player's established
level plus class-year growth. Target: next-season points per game (8+ gp). Features per player-season: last season's
ppg (and games), the season before, the opening-day rating, all by class-year group (seasons already played:
1 = sophomore ... 4+ = grad). Scored leave-one-season-out, 2017-2026.

    python research/player_season_rates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ncaa import ratings as R  # noqa: E402

CACHE = ROOT / "data/cache/season_rate_rows.parquet"


def rows():
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    pg = pd.read_parquet(ROOT / "data/lake/player_games.parquet")
    g = pd.read_parquet(ROOT / "data/lake/games.parquet")
    sk = pg[pg.played & (pg.g_sec == 0)]
    s = sk.groupby(["pid", "season"]).agg(gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"),
                                          pos=("pos", "last")).reset_index().sort_values(["pid", "season"])
    s["ppg"] = (s.g + s.a) / s.gp
    s["exp"] = s.groupby("pid").cumcount()
    for c in ("ppg", "gp", "season"):
        s[f"p1_{c}"] = s.groupby("pid")[c].shift(1)
        s[f"p2_{c}"] = s.groupby("pid")[c].shift(2)
    out = []
    P = R.Params()
    for season in range(2017, 2027):
        if season == 2020:
            continue
        opener = g[g.season == season].date.min().normalize()
        hist = pg[pg.date < opener]
        RR = R.players(hist, opener, P, R.position_priors(hist))
        x = s[(s.season == season) & (s.gp >= 8) & (s.exp >= 1)].copy()
        x["rating"] = x.pid.map(RR.pts)
        out.append(x)
        print(season, len(x), flush=True)
    D = pd.concat(out, ignore_index=True)
    D.to_parquet(CACHE)
    return D


def feats(D):
    gap_ok = (D.season - D.p1_season) <= 2          # 2020 gap counts as consecutive
    p1 = D.p1_ppg.where(gap_ok, np.nan)
    w1 = (D.p1_gp.clip(upper=15) / 15).where(gap_ok, 0)
    p2 = D.p2_ppg.fillna(p1).fillna(0)
    X = pd.DataFrame({"one": 1.0, "p1": p1.fillna(0) * w1, "w1": w1, "p2": p2 * w1, "rating": D.rating.fillna(0)})
    return X


def cls(D):
    return D.exp.clip(upper=4)


def fit_predict(train, test):
    pred = pd.Series(np.nan, index=test.index)
    coefs = {}
    for k in sorted(cls(test).unique()):
        tr, te = train[cls(train) == k], test[cls(test) == k]
        Xtr = feats(tr).to_numpy()
        b = np.linalg.lstsq(Xtr.T @ Xtr + 0.5 * np.eye(Xtr.shape[1]), Xtr.T @ tr.ppg.to_numpy(), rcond=None)[0]
        coefs[int(k)] = b
        pred[te.index] = feats(te).to_numpy() @ b
    return pred, coefs


if __name__ == "__main__" and not sys.argv[1:]:
    D = rows().dropna(subset=["rating"])
    p = pd.Series(np.nan, index=D.index)
    for s in D.season.unique():
        tr, te = D[D.season != s], D[D.season == s]
        p[te.index], _ = fit_predict(tr, te)
    D["pred"] = p
    def rep(lab, f):
        top = D[f.groupby(D.season).rank(ascending=False) <= 50]
        print(f"{lab:28s} MAE {np.abs(f - D.ppg).mean():.3f} bias {(f - D.ppg).mean():+.3f} r {np.corrcoef(f, D.ppg)[0,1]:.3f} "
              f"| top-50 predicted: pred {f[top.index].mean():.2f} actual {top.ppg.mean():.2f} | top-10 actual scorers: "
              f"pred {f[D.ppg.groupby(D.season).rank(ascending=False) <= 10].mean():.2f} actual {D.ppg[D.ppg.groupby(D.season).rank(ascending=False) <= 10].mean():.2f}")
    rep("rating", D.rating)
    rep("last season ppg", D.p1_ppg.fillna(D.rating))
    rep("class model (LOSO)", D.pred)
    for k, z in D.groupby(cls(D)):
        print(f"  class {k}: n {len(z)} MAE {np.abs(z.pred - z.ppg).mean():.3f} bias {(z.pred - z.ppg).mean():+.3f}")
    _, C = fit_predict(D, D)
    for k, b in C.items():
        print("coef", k, dict(zip(feats(D).columns, np.round(b, 3))))


def save():
    """Fit on every season and write data/lake/season_rate_coef.json (used by ncaa.project.player_season)."""
    import json
    D = rows().dropna(subset=["rating"])
    _, C = fit_predict(D, D)
    out = {"features": list(feats(D).columns), "coef": {str(k): [round(float(v), 4) for v in b] for k, b in C.items()}}
    (ROOT / "data/lake/season_rate_coef.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__" and sys.argv[1:] == ["save"]:
    save()
