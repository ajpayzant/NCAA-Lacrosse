"""Tewaaraton Award (men's): can we price it, and does PAR help?

Each season is a choice among that season's D1 players (6+ games). Conditional logit: P(player wins) =
softmax over the season of b . features, features standardised within the season. Fitted leave-one-season-out
(each season scored by a model that never saw it), 12 seasons 2014-2026 (no award in 2020).

Two settings:
  end   - features from the finished regular season + conference play (what voters see): points per game, PAR per
          game, team win %, attack flag. This is the "who should win" read and the in-season price once the
          projected season totals are plugged in.
  pre   - features available on opening day: the model's player rating (points per game rate as of opening day),
          last season's PAR per game, the team's rating. This is the preseason price.

    python research/tewaaraton.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WINNERS = {2014: ["Lyle Thompson", "Miles Thompson"], 2015: ["Lyle Thompson"], 2016: ["Dylan Molloy"],
           2017: ["Matt Rambo"], 2018: ["Ben Reeves"], 2019: ["Pat Spencer"], 2021: ["Jared Bernhardt"],
           2022: ["Logan Wisnauskas"], 2023: ["Brennan O'Neill"], 2024: ["Pat Kavanagh"], 2025: ["CJ Kirst"],
           2026: ["Shawn Lyght"]}


def board() -> pd.DataFrame:
    f = ROOT / "data/cache/par_board_all.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from analytics import ratings as R
    pg = pd.read_parquet(ROOT / "data/lake/player_games.parquet")
    pg = pg[pg.played].copy()
    B = R.season_board(R.game_values(pg, None))
    B.to_parquet(f)
    return B


def team_win_pct(season: int) -> pd.Series:
    g = pd.read_parquet(ROOT / "data/lake/games.parquet")
    g = g[(g.season == season) & g.hg.notna() & ~g.postseason.fillna(False).astype(bool)]
    t = pd.concat([g.assign(team=g.home, w=g.hg > g.ag), g.assign(team=g.away, w=g.ag > g.hg)])
    return t.groupby("team").w.mean()


def find(b: pd.DataFrame, name: str):
    first, last = name.split()[0].lower(), name.split()[-1].lower().replace("'", "")
    nm = b.name.str.lower().str.replace("'", "")
    m = b[nm.str.contains(last, regex=False) & nm.str.startswith(first[0])]
    return m.sort_values("par_g", ascending=False).index[0] if len(m) else None


def end_features(B: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in WINNERS:
        b = B[(B.season == s) & (B.gp >= 6)].copy()
        wp = team_win_pct(s)
        b["team1"] = b.team.str.split("/").str[-1]
        b["ppg"] = (b.g + b.a) / b.gp
        b["win_pct"] = b.team1.map(wp).fillna(0.5)
        b["attack"] = (b.role == "A").astype(float)
        b["won"] = 0.0
        for n in WINNERS[s]:
            i = find(b, n)
            if i is not None:
                b.loc[i, "won"] = 1.0 / len(WINNERS[s])
        rows.append(b)
    return pd.concat(rows)


def pre_features(B: pd.DataFrame) -> pd.DataFrame:
    """Opening-day features: model ratings as of the opener (ncaa.project Context), last season's PAR/g."""
    from ncaa import project as PJ
    T = PJ.load()
    g = T["games"]
    rows = []
    for s in WINNERS:
        opener = g[(g.season == s)].date.min()
        ctx = PJ.Context(T, opener)
        RR = ctx.RR
        ro = ctx.rosters
        b = pd.DataFrame({"pid": ro.pid, "team1": ro.team, "name": ro.name}).drop_duplicates("pid")
        b = b[b.pid.isin(RR.index)]
        b["rate_pts"] = b.pid.map(RR.pts)
        b["gp_hist"] = b.pid.map(RR.gp).fillna(0)
        prev = B[B.season == s - 1 - (s == 2021)].set_index("pid")
        b["prev_par"] = b.pid.map(prev.par_g).fillna(0.0)
        b["team_rating"] = b.team1.map(lambda t: ctx.team_rating(t)).astype(float)
        b["attack"] = (b.pid.map(RR.pos) == "A").astype(float)
        b["season"] = s
        b["won"] = 0.0
        cur = B[B.season == s]
        for n in WINNERS[s]:
            i = find(cur, n)
            if i is not None:
                b.loc[b.pid == cur.loc[i, "pid"], "won"] = 1.0 / len(WINNERS[s])
        b = b[b.gp_hist >= 4]
        rows.append(b)
    return pd.concat(rows, ignore_index=True)


def zs(df: pd.DataFrame, cols) -> np.ndarray:
    return df.groupby("season")[cols].transform(lambda x: (x - x.mean()) / (x.std() or 1)).to_numpy()


def fit(X, y, s, l2=0.1):
    seasons = np.unique(s)

    def nll(b):
        tot = 0.0
        for k in seasons:
            m = s == k
            u = X[m] @ b
            tot -= (y[m] * (u - np.log(np.exp(u - u.max()).sum()) - u.max())).sum()
        return tot + l2 * (b ** 2).sum()
    return minimize(nll, np.zeros(X.shape[1]), method="BFGS").x


def probs(X, s, b):
    out = np.zeros(len(X))
    for k in np.unique(s):
        m = s == k
        u = X[m] @ b
        e = np.exp(u - u.max())
        out[m] = e / e.sum()
    return out


def loso(D: pd.DataFrame, cols, label):
    X, y, s = zs(D, cols), D.won.to_numpy(), D.season.to_numpy()
    p = np.zeros(len(D))
    for k in np.unique(s):
        b = fit(X[s != k], y[s != k], s[s != k])
        p[s == k] = probs(X[s == k], s[s == k], b)
    D = D.assign(p=p)
    W = D[D.won > 0]
    rk = [int((D[D.season == r.season].p > r.p).sum()) + 1 for r in W.itertuples()]
    ll = -(W.won * np.log(W.p)).groupby(W.season).sum()
    print(f"\n{label}: features {cols}")
    print(f"  avg prob on winner {W.groupby('season').p.sum().mean():.1%} | log loss {ll.mean():.2f} "
          f"(uniform {np.log(D.groupby('season').size()).mean():.2f}) | winner ranked top-1 {sum(r == 1 for r in rk)}, "
          f"top-3 {sum(r <= 3 for r in rk)}, top-10 {sum(r <= 10 for r in rk)} of {len(rk)}")
    for r, k in zip(W.itertuples(), rk):
        fav = D[D.season == r.season].nlargest(1, "p").iloc[0]
        print(f"   {r.season} {r.name:18s} p={r.p:6.1%} rank {k:4d} | fav {fav['name']} {fav.p:.0%}")
    b = fit(X, y, s)
    print("  coefficients (all seasons, per within-season sd):", dict(zip(cols, np.round(b, 2))))
    return D, b


if __name__ == "__main__":
    B = board()
    E = end_features(B)
    loso(E, ["ppg"], "END points per game only")
    loso(E, ["par_g"], "END PAR only")
    loso(E, ["ppg", "win_pct"], "END ppg + team win %")
    loso(E, ["ppg", "par_g", "win_pct"], "END ppg + PAR + team win %")
    loso(E, ["ppg", "par_g", "win_pct", "attack"], "END ppg + PAR + win % + attack")
    Pf = pre_features(B)
    Pf.to_parquet(ROOT / "data/cache/tew_pre.parquet")
    loso(Pf, ["rate_pts"], "PRE rating pts only")
    loso(Pf, ["rate_pts", "team_rating"], "PRE rating pts + team rating")
    loso(Pf, ["rate_pts", "prev_par", "team_rating"], "PRE rating pts + last PAR + team rating")


def mid_features(B: pd.DataFrame, frac: float = 0.5) -> pd.DataFrame:
    """Features at a point in the season: season-to-date points per game (6+ games ... here 3+), opening-day rating,
    team win % to date and team rating as of the date."""
    from ncaa import project as PJ
    T = PJ.load()
    g, pg = T["games"], T["player_games"]
    rows = []
    for s in WINNERS:
        gs = g[(g.season == s) & g.hg.notna() & ~g.postseason.fillna(False).astype(bool)].sort_values("date")
        # frac 0 = opening day, 1 = the day after the last regular-season / conference-tournament game
        asof = gs.date.min().normalize() if frac <= 0 else (gs.date.max().normalize() + pd.Timedelta(days=1) if frac >= 1
                                                           else gs.date.iloc[int(len(gs) * frac)].normalize())
        ctx = PJ.Context(T, asof)
        x = pg[(pg.season == s) & pg.played & (pg.date < asof) & (pg.g_sec == 0)]
        a = x.groupby("pid").agg(team1=("team", "last"), name=("name", "last"), gp=("game_id", "nunique"),
                                 pts=("g", "sum"), a_=("a", "sum")).reset_index()
        a["pts"] = a.pts + a.a_
        if frac <= 0:      # opening day: everyone with a rating on a roster; to-date stats = the rating, .500
            ro = ctx.rosters.drop_duplicates("pid")
            a = pd.DataFrame({"pid": ro.pid, "team1": ro.team, "name": ro.name})
            a = a[a.pid.isin(ctx.RR.index) & (a.pid.map(ctx.RR.gp).fillna(0) >= 4)]
            a["gp"] = 0
            a["ppg"] = a.pid.map(ctx.RR.pts)
        else:
            a = a[a.gp >= 3]
            a["ppg"] = a.pts / a.gp
        a["rate_pts"] = a.pid.map(ctx.RR.pts).fillna(a.ppg)
        r = gs[gs.date < asof]
        t = pd.concat([r.assign(team=r.home, w=r.hg > r.ag), r.assign(team=r.away, w=r.ag > r.hg)]).groupby("team").w.mean()
        a["win_pct"] = a.team1.map(t).fillna(0.5)
        a["team_rating"] = a.team1.map(lambda q: ctx.team_rating(q)).astype(float)
        a["season"] = s
        a["won"] = 0.0
        cur = B[B.season == s]
        for n in WINNERS[s]:
            i = find(cur, n)
            if i is not None:
                a.loc[a.pid == cur.loc[i, "pid"], "won"] = 1.0 / len(WINNERS[s])
        rows.append(a)
    return pd.concat(rows, ignore_index=True)
