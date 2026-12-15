"""Game model + simulation (college field lacrosse, 4 x 15 min, sudden-death OT).

Expected goals per team, log-linear Poisson fitted walk-forward (ncaa/fit.py):
    log mu = b0 + b1 log(team-rating xG) + b2 log(lineup goal rate / team's usual rate)
             + b3 log((1 - opp goalie sv%) / (1 - league sv%)) + b4 (team FO% - opp FO%) + b5 home
Team overrides (attack / defence, in goals vs an average team) shift mu on top.
Scores: independent Poisson with extra weight on regulation ties (to match the historical tie rate); a tie goes to
sudden-death OT, won by home with prob ot_home, adding one goal to the winner.
Players: team goals split over the active field players by share = goal-rating^GAMMA; assists = binomial on goals
(assists per goal) split by assist rating; shots = goals + misses split by shot rating, team shot volume from the
lineup and opponent's shots-allowed factor; GB, CT, TO Poisson around the rating; faceoff wins from the FO man's
draws x matchup win %. Goalie saves = opponent shots on goal - goals allowed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .paths import LAKE

GAMMA = 1.1
COEF_FILE = LAKE / "model_coef.json"
DEFAULT_COEF = dict(b=[0.0, 1.0, 0.25, 0.6, 1.0, 0.0], tie_boost=0.25, ot_home=0.53, apg=0.58, sogp=0.60)
SIM_STATS = ["g", "a", "pts", "sh", "sog", "gb", "ct", "to", "fow"]


def coef() -> dict:
    if COEF_FILE.exists():
        return {**DEFAULT_COEF, **json.loads(COEF_FILE.read_text())}
    return DEFAULT_COEF


@dataclass
class TeamSide:
    team: str
    players: pd.DataFrame        # index pid; name,pos,sh,shp,g,sog,a,gb,ct,to,fo_pct,foa (override-adjusted)
    goalie: str | None
    goalie_sv: float
    fo: float                    # team faceoff win % (rating)
    sa_f: float                  # shots-allowed factor (defence, 1 = average)
    usual_g: float               # the team's usual lineup goal rate (sum of top players' g)
    att_adj: float = 0.0
    def_adj: float = 0.0
    source: str = "last game"
    info: dict = field(default_factory=dict)


def expected_goals(team_xg, lineup_g, usual_g, opp_sv, usual_opp_sv, fo_edge, home, C=None) -> float:
    C = C or coef()
    x = np.array([1, np.log(max(team_xg, 2)), np.log(max(lineup_g, 1) / max(usual_g, 1)),
                  np.log((1 - opp_sv) / (1 - usual_opp_sv)), fo_edge, float(home)])
    return float(np.exp(x @ np.array(C["b"])))


def score_matrix(mh, ma, C=None, max_g=40):
    from scipy.stats import poisson
    C = C or coef()
    M = np.outer(poisson.pmf(np.arange(max_g + 1), mh), poisson.pmf(np.arange(max_g + 1), ma))
    M[np.diag_indices_from(M)] *= 1 + C["tie_boost"]
    return M / M.sum()


def sim_scores(mh, ma, n, rng, C=None, home_ot=None):
    C = C or coef()
    M = score_matrix(mh, ma, C)
    k = rng.choice(M.size, size=n, p=M.ravel())
    h, a = np.divmod(k, M.shape[1])
    ot = h == a
    p_ot = C["ot_home"] if home_ot is None else home_ot
    hw = rng.random(n) < p_ot
    return h + (ot & hw), a + (ot & ~hw), h, a, ot


def ot_home_prob(mh, ma, C=None) -> float:
    """Sudden death: next goal wins; P(home) = share of scoring rate, tilted by the fitted home OT edge."""
    C = C or coef()
    base = mh / (mh + ma)
    v = np.clip(base + (C["ot_home"] - 0.5) * 0.5, 0.05, 0.95)
    return float(v) if np.ndim(v) == 0 else v


def markets(sh, sa, ot=None) -> dict:
    tot, mar = sh + sa, sh - sa
    p_home = float((mar > 0).mean())
    total_line = float(np.floor(np.median(tot)) + 0.5)
    fav_home = mar.mean() >= 0
    fm = mar if fav_home else -mar
    spread = max(1.5, float(np.floor(np.median(fm)) + 0.5)) if np.median(fm) > 1 else 1.5
    out = dict(p_home=p_home, total=total_line, p_over=float((tot > total_line).mean()), fav_home=bool(fav_home),
               spread=spread, p_fav_cover=float((fm > spread).mean()),
               alt_tot={float(t): float((tot > t).mean()) for t in np.arange(total_line - 5, total_line + 6)},
               alt_spr={float(k): float((fm > k).mean()) for k in np.arange(0.5, 9.0)},
               exp_total=float(tot.mean()), exp_margin=float(mar.mean()))
    if ot is not None:
        out["p_ot"] = float(ot.mean())
    return out


def simulate_game(H: TeamSide, A: TeamSide, mh: float, ma: float, n: int = 10000, seed: int = 0, C=None) -> dict:
    C = C or coef()
    rng = np.random.default_rng(seed)
    hf, af, hr, ar, ot = sim_scores(mh, ma, n, rng, C, ot_home_prob(mh, ma, C))
    players, goalies, team_tot = {}, {}, {}
    # faceoffs: one to open each quarter and one after every goal except a game-ending one. Data 2022-26: draws =
    # 4 + goals (+1 for OT) less ~0.6 (last goal of regulation / OT winner), so 3.4 + goals + OT.
    draws = np.maximum(3 + hr + ar + ot.astype(np.int64) + rng.binomial(1, 0.4, n), 1)
    def fo_group(S):
        """Faceoff men (3+ draws a game) with their share of the team's draws and their win %. The top man takes
        ~78% of draws historically, so wins are split by draw share, not all given to one player."""
        p = S.players
        f = p[p.foa > 3].sort_values("foa", ascending=False).head(3)
        if not len(f):
            return [], np.array([]), S.fo
        # the established man takes most draws (top man ~78-90% historically); unproven FO men (no college draws,
        # default rate) only take what is left. Share by proven draw rate; prior-only men count a quarter.
        proven = f.get("n_w", pd.Series(0, index=f.index)).fillna(0).to_numpy() > 0.5
        w = f.foa.to_numpy() * np.where(proven, 1.0, 0.25)
        share = w / w.sum()
        return list(f.index), share, float((share * f.fo_pct.to_numpy()).sum())
    hm, hs, hp = fo_group(H)
    am, as_, ap = fo_group(A)
    p_h = hp * (1 - ap) / (hp * (1 - ap) + ap * (1 - hp))
    fow_h = rng.binomial(draws, p_h)
    fo_tot = {H.team: fow_h, A.team: draws - fow_h}
    fo_split = {}
    for S, men, sh_ in [(H, hm, hs), (A, am, as_)]:
        if men:
            fo_split[S.team] = dict(zip(men, rng.multinomial(fo_tot[S.team], sh_).T)) if len(men) > 1 else {men[0]: fo_tot[S.team]}
        else:
            fo_split[S.team] = {}
    for S, O, G in [(H, A, hf), (A, H, af)]:
        r = S.players
        G = np.asarray(G, dtype=np.int64)
        wg = r.g.clip(1e-4).to_numpy() ** GAMMA
        wa = r.a.clip(1e-4).to_numpy() ** GAMMA
        ws = r.sh.clip(1e-4).to_numpy() ** GAMMA
        goals = rng.multinomial(G, wg / wg.sum())
        A_ = rng.binomial(G, C["apg"])
        assists = rng.multinomial(A_, wa / wa.sum())
        sh_tot = np.maximum(G, rng.poisson(max(r.sh.sum() * O.sa_f, 1.0), n))
        shots = goals + rng.multinomial(sh_tot - G, ws / ws.sum())
        # SOG: goals are on goal; misses on goal at the player's SOG rate among non-goals
        miss = shots - goals
        sogp_miss = np.clip((r.sogp.to_numpy() - r.shp.to_numpy()) / np.clip(1 - r.shp.to_numpy(), 0.05, 1), 0.05, 0.95)
        sog = goals + rng.binomial(miss, sogp_miss)
        misc = {c: rng.poisson(np.clip(r[c].fillna(0).to_numpy(), 0, None), (n, len(r))) for c in ["gb", "ct", "to"]}
        for k, pid in enumerate(r.index):
            fw = fo_split[S.team].get(pid, np.zeros(n, dtype=np.int64))
            players[pid] = dict(g=goals[:, k], a=assists[:, k], pts=goals[:, k] + assists[:, k], sh=shots[:, k],
                                sog=sog[:, k], fow=fw, **{c: misc[c][:, k] for c in misc})
        team_tot[S.team] = dict(g=G, sh=sh_tot, sog=sog.sum(1), fow=fo_tot[S.team])
    for S, O in [(H, A), (A, H)]:
        sog_ag = team_tot[O.team]["sog"]
        ga = team_tot[O.team]["g"]
        goalies[S.goalie if S.goalie is not None else f"{S.team}:no goalie"] = dict(sv=sog_ag - ga, ga=ga, sf=sog_ag)
    return dict(sh=hf.astype(np.int16), sa=af.astype(np.int16), ot=ot, players=players, goalies=goalies,
                team_tot=team_tot, mu_h=mh, mu_a=ma, draws=draws, fo_men={H.team: hm, A.team: am})


def ladder(x: np.ndarray, kmax: int | None = None) -> list[float]:
    kmax = kmax or int(min(max(np.percentile(x, 99.9), 1), 60))
    c = np.bincount(np.asarray(x, dtype=np.int64), minlength=kmax + 2)
    sf = 1 - np.cumsum(c) / len(x)
    return [float(sf[k - 1]) for k in range(1, kmax + 1)]


def balanced_line(lad: list[float]) -> float:
    if not lad:
        return 0.5
    best = min(range(len(lad)), key=lambda i: abs(lad[i] - 0.5))
    return best + 0.5
