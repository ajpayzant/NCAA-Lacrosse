"""Player, goalie and team ratings as of a date (only games before it count).

Field players: recency-weighted per-game rates (season-to-season decay, since college rosters turn over), shrunk toward
a position prior. Shots/game shrunk lightly, shooting % heavily, the rest in between. Faceoff specialists: win % shrunk
toward 50% (k draws) and draws/game.
Goalies: save % shrunk toward the league average.
Teams: Poisson ridge on goals (log mu = base + attack - defence + home), recency weighted with a between-season
decay so last season counts but regresses; plus team faceoff % and clear %.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

STATS = ["g", "a", "sh", "sog", "gb", "ct", "to", "pen", "fow", "foa"]
FIELD_POS = ["A", "M", "D", "LSM", "SSDM", "FO"]


@dataclass
class Params:
    half_life: float = 120.0        # days within a season
    season_decay: float = 0.55      # weight multiplier per season boundary crossed
    k_sh: float = 3.0               # games of prior, shots / game
    k_shp: float = 40.0             # shots of prior, shooting %
    k_a: float = 4.0
    k_misc: float = 4.0
    k_fo: float = 60.0              # draws of prior toward 50%
    k_sv: float = 250.0             # shots on goal of prior, save %
    prior_scale: float = 0.55       # unknown players start at this share of the position-regular rate
    team_half_life: float = 90.0
    team_season_decay: float = 0.45
    team_lambda: float = 6.0        # ridge (in weighted games)
    extra: dict = field(default_factory=dict)


def _w(dates: pd.Series, seasons: pd.Series, asof: pd.Timestamp, half: float, decay: float, cur_season: int) -> np.ndarray:
    days = (asof - dates).dt.days.to_numpy()
    w = 0.5 ** (np.minimum(days, 160) / half)       # within-season recency, capped so old seasons aren't double-hit
    return w * decay ** (cur_season - seasons.to_numpy())


def season_of(asof: pd.Timestamp) -> int:
    return asof.year if asof.month <= 7 else asof.year + 1


def position_priors(pg: pd.DataFrame) -> pd.DataFrame:
    x = pg[(pg.pos != "G") & pg.played]
    gp = x.groupby(["pid", "season"]).game_id.transform("size")
    x = x[gp >= 6]
    pri = x.groupby("pos")[STATS].mean()
    pri["shp"] = x.groupby("pos").g.sum() / x.groupby("pos").sh.sum().clip(lower=1)
    pri["sogp"] = x.groupby("pos").sog.sum() / x.groupby("pos").sh.sum().clip(lower=1)
    for p in FIELD_POS:
        if p not in pri.index:
            pri.loc[p] = pri.loc["M"] if "M" in pri.index else 0
    return pri


def players(pg: pd.DataFrame, asof, P: Params, pri: pd.DataFrame | None = None) -> pd.DataFrame:
    asof = pd.Timestamp(asof)
    cur = season_of(asof)
    h = pg[(pg.date < asof) & (pg.season >= cur - 3) & (pg.pos != "G") & pg.played]
    if pri is None:
        pri = position_priors(pg[pg.date < asof])
    w = _w(h.date, h.season, asof, P.half_life, P.season_decay, cur)
    X = h[STATS].fillna(0).to_numpy() * w[:, None]
    agg = pd.DataFrame(X, columns=STATS, index=h.index).assign(w=w, pid=h.pid.to_numpy()).groupby("pid").sum()
    last = h.sort_values("date").drop_duplicates("pid", keep="last").set_index("pid")
    agg["pos"] = last.pos.reindex(agg.index)
    agg["team_last"] = last.team.reindex(agg.index)
    agg["last_date"] = last.date.reindex(agg.index)
    agg["last_season"] = last.season.reindex(agg.index)
    agg["gp"] = h.groupby("pid").size().reindex(agg.index)
    agg["gp_season"] = h[h.season == cur].groupby("pid").size().reindex(agg.index).fillna(0)
    return finalize(agg, pri, P)


def finalize(agg: pd.DataFrame, pri: pd.DataFrame, P: Params) -> pd.DataFrame:
    pos = agg.pos.fillna("M").where(agg.pos.fillna("M").isin(pri.index), "M")
    pr = pri.reindex(pos).set_index(agg.index) * P.prior_scale
    r = pd.DataFrame(index=agg.index)
    r["pos"] = pos
    for c in ["team_last", "last_date", "last_season", "gp", "gp_season"]:
        if c in agg:
            r[c] = agg[c]
    r["n_w"] = agg.w
    r["sh"] = (agg.sh + P.k_sh * pr.sh) / (agg.w + P.k_sh)
    r["shp"] = (agg.g + P.k_shp * pri.shp.reindex(pos).to_numpy()) / (agg.sh + P.k_shp)
    r["sogp"] = (agg.sog + P.k_shp * pri.sogp.reindex(pos).to_numpy()) / (agg.sh + P.k_shp)
    r["g"] = r.sh * r.shp
    r["sog"] = r.sh * r.sogp
    r["a"] = (agg.a + P.k_a * pr.a) / (agg.w + P.k_a)
    for c in ["gb", "ct", "to", "pen"]:
        r[c] = (agg[c] + P.k_misc * pr[c]) / (agg.w + P.k_misc)
    r["fo_pct"] = (agg.fow + P.k_fo * 0.5) / (agg.foa + P.k_fo)
    r["foa"] = (agg.foa + P.k_misc * pr.foa) / (agg.w + P.k_misc)
    r["pts"] = r.g + r.a
    return r


def new_player(pos: str, pri: pd.DataFrame, P: Params) -> pd.Series:
    agg = pd.DataFrame({c: [0.0] for c in STATS} | {"w": [0.0], "pos": [pos]})
    return finalize(agg, pri, P).iloc[0]


def goalies(pg: pd.DataFrame, asof, P: Params) -> tuple[pd.DataFrame, float]:
    asof = pd.Timestamp(asof)
    cur = season_of(asof)
    g = pg[(pg.date < asof) & (pg.g_sec > 0) & (pg.season >= cur - 3)]
    g = g.assign(sf=g.sv + g.ga)
    rec = g[g.season >= cur - 2]
    lg = rec.sv.sum() / max(rec.sf.sum(), 1)
    w = _w(g.date, g.season, asof, P.half_life, P.season_decay, cur)
    a = pd.DataFrame(dict(pid=g.pid, wsv=g.sv * w, wsf=g.sf * w, wsec=g.g_sec * w, w=w)).groupby("pid").sum()
    a["sv"] = (a.wsv + P.k_sv * (lg - 0.01)) / (a.wsf + P.k_sv)
    last = g.sort_values("date").drop_duplicates("pid", keep="last").set_index("pid")
    a["team_last"] = last.team.reindex(a.index)
    a["last_date"] = last.date.reindex(a.index)
    a["last_season"] = last.season.reindex(a.index)
    a["gp"] = g.groupby("pid").size().reindex(a.index)
    a["starts_season"] = g[(g.season == cur) & (g.g_start > 0)].groupby("pid").size().reindex(a.index).fillna(0)
    return a[["sv", "team_last", "last_date", "last_season", "gp", "starts_season", "wsf"]], lg


def teams(tg: pd.DataFrame, asof, P: Params) -> dict:
    """Poisson ridge team ratings + faceoff / clear / shot-volume factors."""
    asof = pd.Timestamp(asof)
    cur = season_of(asof)
    if "d1" in tg:                       # D1 vs D1 only: non-D1 opponents would be shrunk to an average D1 team
        tg = tg[tg.d1 & tg.opp_d1]
    h = tg[(tg.date < asof) & (tg.season >= cur - 2)]
    if len(h) < 50:
        h = tg[(tg.date < asof)].tail(2000)
    names = sorted(set(h.team) | set(h.opp))
    ix = {t: i for i, t in enumerate(names)}
    T = len(names)
    w = _w(h.date, h.season, asof, P.team_half_life, P.team_season_decay, cur)
    ti = np.array([ix[t] for t in h.team])
    oi = np.array([ix[t] for t in h.opp])
    home = h.home.to_numpy().astype(float)
    y = h.gf.to_numpy().astype(float)
    lam = P.team_lambda

    def f(b):
        att, dfn, hb, base = b[:T], b[T:2 * T], b[-2], b[-1]
        eta = base + att[ti] - dfn[oi] + hb * home
        mu = np.exp(eta)
        ll = np.sum(w * (y * eta - mu))
        pen = lam * (np.sum(att ** 2) + np.sum(dfn ** 2)) / 2
        r = w * (y - mu)
        g = np.zeros_like(b)
        np.add.at(g, ti, r)
        np.add.at(g, T + oi, -r)
        g[:T] -= lam * att
        g[T:2 * T] -= lam * dfn
        g[-2] = np.sum(r * home)
        g[-1] = np.sum(r)
        return -(ll - pen), -g

    b0 = np.zeros(2 * T + 2)
    b0[-1] = np.log(max(np.average(y, weights=w), 1))
    res = minimize(f, b0, jac=True, method="L-BFGS-B")
    b = res.x
    att = pd.Series(b[:T], index=names)
    dfn = pd.Series(b[T:2 * T], index=names)
    # faceoff %, clear %, shots-for and shots-against factors (box-score era), shrunk
    hb = h[h.foa.fillna(0) > 0]
    if not len(hb):
        hb = tg[(tg.date < asof) & (tg.foa.fillna(0) > 0)]
    if not len(hb):           # before the box-score era: neutral factors
        z = pd.Series(dtype=float)
        rec = h[h.season == h.season.max()]
        return dict(att=att, dfn=dfn, home=float(b[-2]), base=float(b[-1]), fo=z, clr=z, lg_clr=0.82, sh_f=z, sa_f=z,
                    lg_sh=38.0, vol={}, lg_vol={}, env=float(rec.gf.mean()) if len(rec) > 50 else float(h.gf.mean()))
    wb = _w(hb.date, hb.season, asof, P.team_half_life, P.team_season_decay, cur)
    a = pd.DataFrame(dict(team=hb.team, fw=hb.fow * wb, fa=hb.foa * wb, cw=hb.clr.fillna(0) * wb,
                          ca=hb.clr_att.fillna(0) * wb, sf=hb.sh * wb, sa=hb.o_sh * wb, gb=hb.gb.fillna(0) * wb,
                          ct=hb.ct.fillna(0) * wb, to=hb.to.fillna(0) * wb, w=wb)).groupby("team").sum()
    # team per-game volume (shrunk to the league by 4 weighted games): anchors the lineup's summed player rates,
    # which are individually shrunk and so add up ~10-20% short of what teams actually record
    vol = {c: (a[c] + 4 * a[c].sum() / max(a.w.sum(), 1e-9)) / (a.w + 4) for c in ["sf", "gb", "ct", "to"]}
    lg_vol = {c: float(a[c].sum() / max(a.w.sum(), 1e-9)) for c in ["sf", "gb", "ct", "to"]}
    fo = (a.fw + 40 * 0.5) / (a.fa + 40)
    lg_clr = a.cw.sum() / max(a.ca.sum(), 1)
    clr = (a.cw + 60 * lg_clr) / (a.ca + 60)
    lg_sh = a.sf.sum() / max(a.w.sum(), 1e-9)
    sh_f = ((a.sf + 4 * lg_sh) / (a.w + 4)) / lg_sh
    sa_f = ((a.sa + 4 * lg_sh) / (a.w + 4)) / lg_sh
    rec = h[h.season == h.season.max()]
    env = float(rec.gf.mean()) if len(rec) > 50 else float(h.gf.mean())
    return dict(att=att, dfn=dfn, home=float(b[-2]), base=float(b[-1]), fo=fo, clr=clr, lg_clr=lg_clr,
                sh_f=sh_f, sa_f=sa_f, lg_sh=lg_sh, env=env, vol=vol, lg_vol=lg_vol)


def team_xg(TR: dict, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
    a, d = TR["att"], TR["dfn"]
    hb = 0.0 if neutral else TR["home"]
    # unseen teams (new programmes) start well below average
    eh = np.exp(TR["base"] + a.get(home, -0.25) - d.get(away, -0.25) + hb)
    ea = np.exp(TR["base"] + a.get(away, -0.25) - d.get(home, -0.25))
    return float(eh), float(ea)


def team_margin(TR: dict, t: str) -> float:
    """Expected margin vs an average team on a neutral field (goals)."""
    e = np.exp(TR["base"])
    return float(e * np.exp(TR["att"].get(t, -0.25)) - e * np.exp(-TR["dfn"].get(t, -0.25)))
