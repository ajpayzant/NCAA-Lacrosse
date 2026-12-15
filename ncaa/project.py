"""Projection engine: ratings as of a date, lineups, game simulation, season + NCAA tournament simulation.

    python -m ncaa.project          # precompute upcoming games + season (the refresh job runs this)

Overrides (JSON; edit model INPUT ratings in real units):
    players:   {pid: {"sh": 5.5, "shp": 0.30, "a": 1.2, "gb": 3.0, "ct": 1.0, "to": 1.5, "fo_pct": 0.58, "foa": 20}}
    goalie_sv: {pid: 0.54}
    teams:     {TEAM: {"inactive": [pid], "active": [pid], "goalie": pid, "att": +0.5, "def": -0.3}}   per game day
    season:    {"team": {TEAM: {"att": .., "def": ..}}, "moves": {pid: TEAM or ""}, "games": {pid: n_missed},
                "pos": {pid: pos}}
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import lineups as LU
from . import model as M
from . import ratings as R
from .paths import CURRENT_SEASON, LAKE, OVERRIDES

N_SIMS = 10000
PROP_K = dict(g=8, a=8, pts=12, sh=16, sog=12, gb=12, ct=6, to=6, fow=30)


def load():
    T = {k: pd.read_parquet(LAKE / f"{k}.parquet") for k in
         ["games", "team_games", "player_games", "players", "teams", "rosters", "schedule"]}
    T["player_games"] = T["player_games"][T["player_games"].played]
    return T


def load_overrides() -> dict:
    try:
        from . import store
        if store.backend() == "gist":
            return store.load() or {}
    except Exception as e:  # noqa: BLE001
        print("overrides: gist unavailable, using file:", e)
    p = OVERRIDES / "overrides.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _tuned() -> dict:
    p = LAKE / "params.json"
    return json.loads(p.read_text()) if p.exists() else {}


def newcomer_id(team: str, pos: str, name: str) -> str:
    return f"{team}:newcomer-{pos}-{name.strip()}"


def newcomer_name(pid) -> str:
    s = str(pid)
    if ":newcomer-" in s:
        rest = s.split(":newcomer-", 1)[1].split("-", 1)
        if len(rest) == 2 and not rest[1].isdigit():
            return rest[1]
        return f"Newcomer ({rest[0]})"
    return "?"


def apply_player_overrides(r: pd.DataFrame, ov: dict) -> pd.DataFrame:
    if not ov:
        return r
    r = r.copy()
    for pid, d in ov.items():
        if pid not in r.index:
            continue
        for k, v in d.items():
            if k in r.columns and v is not None:
                r.loc[pid, k] = float(v)
        r.loc[pid, "g"] = r.loc[pid, "sh"] * r.loc[pid, "shp"]
        r.loc[pid, "sog"] = r.loc[pid, "sh"] * max(r.loc[pid, "sogp"], r.loc[pid, "shp"])
        r.loc[pid, "pts"] = r.loc[pid, "g"] + r.loc[pid, "a"]
    return r


class Context:
    """Ratings as of the morning of `asof`, plus everything needed to project games from it."""

    def __init__(self, T, asof, P: R.Params | None = None):
        self.T = T
        self.asof = pd.Timestamp(asof).normalize()
        self.season = R.season_of(self.asof)
        self.P = P or R.Params(**_tuned())
        pg = T["player_games"]
        self.pri = R.position_priors(pg[pg.date < self.asof])
        self.RR = R.players(pg, self.asof, self.P, self.pri)
        self.GR, self.lg = R.goalies(pg, self.asof, self.P)
        self.TR = R.teams(T["team_games"], self.asof, self.P)
        pl = T["players"].set_index("pid")
        from .paths import CURRENT_SEASON
        if self.season < CURRENT_SEASON:
            # past date (History / retro): roster = that season's players for each team, never today's roster
            # players seen this season before the date; before a team's first game, last season's players
            # (no peeking at who appears later)
            x = pg[(pg.season == self.season) & pg.played & (pg.date < self.asof)]
            prev = pg[(pg.season == self.season - 1) & pg.played & ~pg.team.isin(set(x.team))]
            x = pd.concat([x, prev]).sort_values("date").drop_duplicates(["team", "pid"], keep="last")
            self.rosters = pd.DataFrame(dict(team=x.team, pid=x.pid, name=x.name, pos=x.pos, source="season box scores"))
        else:
            self.rosters = T["rosters"]
        ro = self.rosters
        self.names = pd.concat([pl.name, ro.drop_duplicates("pid").set_index("pid").name]).groupby(level=0).first()
        self.pos = pd.concat([ro.drop_duplicates("pid").set_index("pid").pos, pl.pos]).groupby(level=0).first()
        self.C = M.coef()
        wb = (self.C.get("b_walk") or {}).get(str(self.season))
        if wb:                         # past season: coefficients fitted only on earlier seasons (honest History)
            self.C = {**self.C, "b": wb}
        self._pri_cache = {}
        self.team_names = T["teams"].set_index("team").short

    def pri_player(self, pos):
        if pos not in self._pri_cache:
            self._pri_cache[pos] = R.new_player(pos if pos in self.pri.index else "M", self.pri, self.P)
        return self._pri_cache[pos]

    def tname(self, t) -> str:
        return str(self.team_names.get(t, t))

    # ------------------------------------------------------------ tables
    def player_table(self, ids, pos_override: dict | None = None) -> pd.DataFrame:
        po = pos_override or {}
        rows = []
        for p in ids:
            ps = po.get(p) or (self.pos.get(p) if isinstance(self.pos.get(p), str) else
                               (str(p).split(":newcomer-")[1].split("-")[0] if ":newcomer-" in str(p) else "M"))
            ps = ps if ps != "G" else "M"
            if p in self.RR.index:
                r = self.RR.loc[p].copy()
                if po.get(p):
                    r["pos"] = po[p]
            else:
                r = self.pri_player(ps).copy()
                r["pos"] = ps
            rows.append(r.rename(p))
        r = pd.DataFrame(rows)
        r.index = list(ids)
        r["name"] = [self.names.get(p) if isinstance(self.names.get(p), str) else newcomer_name(p) for p in r.index]
        for c in ["gp", "gp_season", "n_w"]:
            if c not in r:
                r[c] = 0.0
            r[c] = r[c].fillna(0.0)
        return r

    def volume_factors(self, team) -> dict:
        """Per-team scale for shots / GB / CT / TO: team per-game volume / the usual lineup's summed rates.
        Player rates are individually shrunk, so they sum ~10-20% short of what teams record. The factor is fixed
        per team (from the usual lineup), so a weaker lineup still totals less: missing players still count."""
        if not hasattr(self, "_vf"):
            self._vf = {}
        if team not in self._vf:
            vol, lg = self.TR.get("vol") or {}, self.TR.get("lg_vol") or {}
            lu = LU.project_lineup(team, self.asof, self.T["player_games"], self.rosters, self.RR, self.GR,
                                   self.pri_player)
            r = self.player_table(lu["players"]) if lu["players"] else None
            f = {}
            for col, key in [("sh", "sf"), ("gb", "gb"), ("ct", "ct"), ("to", "to")]:
                s_ = vol.get(key)
                tgt = s_.get(team, lg.get(key)) if s_ is not None else lg.get(key)
                tot = float(r[col].sum()) if r is not None else 0.0
                f[col] = float(np.clip(tgt / tot, 0.7, 1.6)) if tgt and tot > 0 and np.isfinite(tgt) else 1.0
            self._vf[team] = f
        return self._vf[team]

    def anchor_volume(self, team, r: pd.DataFrame) -> pd.DataFrame:
        r = r.copy()
        for col, f in self.volume_factors(team).items():
            r[col] = r[col] * f
        r["g"] = r.sh * r.shp
        r["sog"] = r.sh * r.sogp.clip(lower=r.shp)
        r["pts"] = r.g + r.a
        return r

    def goalie_sv(self, g, ov: dict | None = None) -> float:
        v = (ov or {}).get("goalie_sv", {}).get(str(g))
        return float(v) if v is not None else float(self.GR.sv.get(g, self.lg - 0.015))

    def usual_sv(self, team) -> float:
        """Save % of the goalie the team would start with no overrides."""
        if not hasattr(self, "_usual_sv"):
            self._usual_sv = {}
        if team not in self._usual_sv:
            lu = LU.project_lineup(team, self.asof, self.T["player_games"], self.rosters, self.RR, self.GR,
                                   self.pri_player)
            self._usual_sv[team] = self.goalie_sv(lu.get("goalie"))
        return self._usual_sv[team]

    def team_rating(self, t: str) -> float:
        return R.team_margin(self.TR, t)

    def usual_g(self, team) -> float:
        """The team's usual lineup goal rate under current ratings (default lineup, no overrides)."""
        if not hasattr(self, "_usual"):
            self._usual = {}
        if team not in self._usual:
            lu = LU.project_lineup(team, self.asof, self.T["player_games"], self.rosters, self.RR, self.GR,
                                   self.pri_player)
            self._usual[team] = float(self.anchor_volume(team, self.player_table(lu["players"])).g.sum()) if lu["players"] else 1.0
        return self._usual[team]

    # ------------------------------------------------------------ lineups
    def roster(self, ov=None) -> pd.DataFrame:
        ro = self.rosters
        new = (ov or {}).get("season", {}).get("new", {})
        if new:          # incoming players the scrape missed: pid "team:newcomer-POS-name" (rated at the position prior)
            ro = pd.concat([ro, pd.DataFrame([dict(team=d["team"], pid=p, name=d.get("name", p), pos=d.get("pos", "M"),
                                                   year=d.get("year", ""), source="added")
                                              for p, d in new.items() if d.get("team")])], ignore_index=True)
        moves = (ov or {}).get("season", {}).get("moves", {})
        if moves:
            ro = ro.copy()
            for pid, to in moves.items():
                ro = ro[ro.pid != pid]
                if to:
                    ro = pd.concat([ro, pd.DataFrame([dict(team=to, pid=pid, name=self.names.get(pid, pid),
                                                           pos=self.pos.get(pid, "M"), source="override")])],
                                   ignore_index=True)
        return ro

    def actual_lineup(self, game_id, team) -> dict | None:
        pg = self.T["player_games"]
        x = pg[(pg.game_id == game_id) & (pg.team == team)]
        sk = x[(x.g_sec == 0) & (x.pos != "G")]
        if len(sk) < 8:
            return None
        gk = x[x.g_sec > 0].sort_values("g_sec", ascending=False)
        ids = LU.core(list(sk.pid), self.RR, lambda p: self.pos.get(p) if isinstance(self.pos.get(p), str) else "M",
                      self.pri_player, starters=list(sk[sk.starter].pid) if "starter" in sk else ())
        return dict(team=team, players=ids, goalie=gk.pid.iat[0] if len(gk) else None, source="actual",
                    n_roster=0, inactive=[])

    def lineup(self, team, ov: dict | None = None, game_id=None, use_actual=False) -> dict:
        tov = (ov or {}).get("teams", {}).get(team, {})
        if use_actual and game_id is not None:
            lu = self.actual_lineup(game_id, team)
            if lu is not None:
                return lu
        return LU.project_lineup(team, self.asof, self.T["player_games"], self.roster(ov), self.RR, self.GR,
                                 self.pri_player, tov)

    def side(self, lu: dict, ov: dict | None) -> M.TeamSide:
        ov = ov or {}
        t = lu["team"]
        r = apply_player_overrides(self.player_table(lu["players"], ov.get("season", {}).get("pos")),
                                   ov.get("players", {}))
        s_adj = ov.get("season", {}).get("team", {}).get(t, {})
        g_adj = ov.get("teams", {}).get(t, {})
        r = self.anchor_volume(t, r)
        g = lu["goalie"]
        fo_men = r[r.foa > 3]
        fo = float(fo_men.sort_values("foa").fo_pct.iat[-1]) if len(fo_men) else float(self.TR["fo"].get(t, 0.45))
        return M.TeamSide(team=t, players=r, goalie=g, goalie_sv=self.goalie_sv(g, ov), fo=fo,
                          sa_f=float(self.TR["sa_f"].get(t, 1.0)), usual_g=self.usual_g(t),
                          att_adj=float(s_adj.get("att", 0) or 0) + float(g_adj.get("att", 0) or 0),
                          def_adj=float(s_adj.get("def", 0) or 0) + float(g_adj.get("def", 0) or 0),
                          source=lu.get("source", ""), info=lu)

    # ------------------------------------------------------------ game
    def xg(self, H: M.TeamSide, A: M.TeamSide, neutral: bool = False) -> tuple[float, float]:
        sh, sa = R.team_xg(self.TR, H.team, A.team, neutral)
        # goalie effect relative to the team's usual goalie (the team rating already includes him)
        mh = M.expected_goals(sh, H.players.g.sum(), H.usual_g, A.goalie_sv, self.usual_sv(A.team), H.fo - A.fo, not neutral, self.C)
        ma = M.expected_goals(sa, A.players.g.sum(), A.usual_g, H.goalie_sv, self.usual_sv(H.team), A.fo - H.fo, False, self.C)
        mh = max(mh + H.att_adj + A.def_adj, 1.5)
        ma = max(ma + A.att_adj + H.def_adj, 1.5)
        return mh, ma

    def game(self, home, away, overrides: dict | None = None, n_sims: int = N_SIMS, seed: int = 0, game_id=None,
             use_actual: bool = False, neutral: bool = False) -> dict:
        ov = overrides or {}
        H = self.side(self.lineup(home, ov, game_id, use_actual), ov)
        A = self.side(self.lineup(away, ov, game_id, use_actual), ov)
        mh, ma = self.xg(H, A, neutral)
        sim = M.simulate_game(H, A, mh, ma, n=n_sims, seed=seed, C=self.C)
        return summarize(self, H, A, sim, neutral)


def summarize(ctx: Context, H: M.TeamSide, A: M.TeamSide, sim: dict, neutral=False) -> dict:
    rows = []
    for S, O in [(H, A), (A, H)]:
        r = S.players
        for pid in r.index:
            s = sim["players"][pid]
            row = dict(player=pid, Player=r.name.get(pid), Team=S.team, Opp=O.team, Pos=r.pos.get(pid),
                       r_sh=float(r.sh.get(pid)), r_shp=float(r.shp.get(pid)), r_a=float(r.a.get(pid)),
                       r_g=float(r.g.get(pid)), r_fo=float(r.fo_pct.get(pid)), gp=float(r.gp.get(pid) or 0))
            for st in M.SIM_STATS:
                row[st] = float(s[st].mean())
                row[f"{st}_lad"] = M.ladder(s[st], PROP_K[st])
            rows.append(row)
        gs = sim["goalies"][S.goalie if S.goalie is not None else f"{S.team}:no goalie"]
        rows.append(dict(player=S.goalie if S.goalie is not None else "", Player=ctx.names.get(S.goalie, "Unknown goalie"),
                         Team=S.team, Opp=O.team, Pos="G", sv_pct=S.goalie_sv, sv=float(gs["sv"].mean()),
                         ga=float(gs["ga"].mean()), sf=float(gs["sf"].mean()),
                         sv_lad=M.ladder(gs["sv"], 30), ga_lad=M.ladder(gs["ga"], 25)))
    mk = M.markets(sim["sh"].astype(int), sim["sa"].astype(int), sim["ot"])
    tt = sim["team_tot"]
    return dict(home=H.team, away=A.team, neutral=neutral, mu_h=sim["mu_h"], mu_a=sim["mu_a"], markets=mk,
                sh=sim["sh"], sa=sim["sa"], players=pd.DataFrame(rows),
                team={k: dict(sh=float(tt[S.team]["sh"].mean()), sog=float(tt[S.team]["sog"].mean()),
                              fow=float(tt[S.team]["fow"].mean()), fo=S.fo)
                      for k, S in [("home", H), ("away", A)]},
                lineups={H.team: _lu_info(ctx, H), A.team: _lu_info(ctx, A)})


def _lu_info(ctx, S: M.TeamSide) -> dict:
    return dict(source=S.source, goalie=S.goalie, goalie_name=ctx.names.get(S.goalie, "Unknown"), goalie_sv=S.goalie_sv,
                n=len(S.players), att_adj=S.att_adj, def_adj=S.def_adj, fo=S.fo,
                inactive=[ctx.names.get(p, p) for p in S.info.get("inactive", [])])


# ------------------------------------------------------------------------------------------------ season
def season_overrides(ov: dict | None) -> dict:
    """Overrides that apply to a whole season: season edits, player ratings, goalie save %. Game-day `teams`
    overrides (inactive players, starting goalie, game att/def) belong to one game and must not spread to the rest
    of the season."""
    ov = ov or {}
    return {k: v for k, v in ov.items() if k != "teams"}


def season_sim(ctx: Context, sched: pd.DataFrame, d1: list[str], conf: dict, ov: dict | None = None, n: int = 5000,
               seed: int = 0, strength_sd: float | None = None, field_size: int = 18, tourney_sd: float = 0.0):
    """Rest of the regular season, then the NCAA tournament (18 teams: conference champions get automatic bids,
    the rest at-large; seeds 1-8 host first-round games, quarterfinals on at neutral sites).
    Conference tournaments are not simulated as brackets: the auto bid goes to the team with the best simulated
    conference record (tiebreak: overall), a reasonable stand-in for a short single-elimination event.
    Each simulated season draws a team-strength shock, larger before the season starts (forecasts are rougher)."""
    ov = season_overrides(ov)
    s = sched[sched.home.isin(d1) & sched.away.isin(d1)].copy()
    if "postseason" in s:                       # NCAA tournament games are simulated by the bracket below
        s = s[~s.postseason.fillna(False).astype(bool)]
    played = s[s.hg.notna() & (s.state == "final")]
    left = s[~s.index.isin(played.index)].sort_values("date")
    teams = sorted(d1)
    idx = {t: i for i, t in enumerate(teams)}
    nT = len(teams)
    frac_played = len(played) / max(len(s), 1)
    if strength_sd is None:
        strength_sd = 2.6 - 1.2 * min(frac_played / 0.8, 1.0)     # goals of margin; preseason ~2.6, late ~1.4
    W0, L0, CW0, CL0, GD0 = (np.zeros(nT) for _ in range(5))
    cof = {t: conf.get(t, "") for t in teams}
    for r in played.itertuples():
        h, a = idx[r.home], idx[r.away]
        hw = r.hg > r.ag
        W0[h if hw else a] += 1
        L0[a if hw else h] += 1
        GD0[h] += r.hg - r.ag
        GD0[a] -= r.hg - r.ag
        if cof[r.home] and cof[r.home] == cof[r.away]:
            CW0[h if hw else a] += 1
            CL0[a if hw else h] += 1
    sides = {t: ctx.side(ctx.lineup(t, ov), ov) for t in teams}
    XG = np.zeros((nT, nT, 3))       # home xg, away xg (home site), [.,.,2] unused
    XN = np.zeros((nT, nT, 2))       # neutral
    for h in teams:
        for a in teams:
            if h != a:
                XG[idx[h], idx[a], :2] = ctx.xg(sides[h], sides[a])
                XN[idx[h], idx[a]] = ctx.xg(sides[h], sides[a], neutral=True)
    rng = np.random.default_rng(seed)
    shock = rng.normal(0, strength_sd / 2 / 2, (n, nT))     # per side, in goals of xg (att +, def -)
    wins, losses = np.tile(W0, (n, 1)), np.tile(L0, (n, 1))
    cw, cl = np.tile(CW0, (n, 1)), np.tile(CL0, (n, 1))
    gd = np.tile(GD0, (n, 1))
    rows = np.arange(n)

    def play(hi, ai, neutral):
        X = XN if neutral else XG
        mh = np.clip(X[hi, ai, 0] + shock[rows, hi] - shock[rows, ai], 1.5, None)
        ma = np.clip(X[hi, ai, 1] + shock[rows, ai] - shock[rows, hi], 1.5, None)
        gh, ga = rng.poisson(mh), rng.poisson(ma)
        # same regulation-tie rate as the game model (tie_boost on the score-matrix diagonal): re-draw a share of
        # non-tied games as ties at the rate implied by the boost; OT is sudden death, coin weighted by strength
        tb = float(ctx.C.get("tie_boost", 0.0))
        tie = gh == ga
        if tb > 0:
            p_tie = np.exp(-(mh + ma)) * np.i0(2 * np.sqrt(mh * ma))
            extra = p_tie * tb / max(1 - p_tie.mean(), 1e-6)
            force = ~tie & (rng.random(n) < extra)
            tie = tie | force
            low = np.minimum(gh, ga)
            gh, ga = np.where(force, low, gh), np.where(force, low, ga)
        p_ot = M.ot_home_prob(mh, ma, ctx.C) if not neutral else mh / (mh + ma)
        hw = np.where(tie, rng.random(n) < p_ot, gh > ga)
        return hw, gh - ga + np.where(tie, np.where(hw, 1, -1), 0)

    for r in left.itertuples():
        h, a = idx[r.home], idx[r.away]
        hw, m = play(np.full(n, h), np.full(n, a), bool(r.neutral))
        wins[:, h] += hw; losses[:, h] += ~hw
        wins[:, a] += ~hw; losses[:, a] += hw
        gd[:, h] += m; gd[:, a] -= m
        if cof[r.home] and cof[r.home] == cof[r.away]:
            cw[:, h] += hw; cl[:, h] += ~hw
            cw[:, a] += ~hw; cl[:, a] += hw
    # selection score, RPI-style (what the committee leans on): 25% own win %, 50% opponents' win %, 25% opponents'
    # opponents' win %, all from each simulated season. Strength of schedule is what keeps a 12-2 team from a weak
    # league out of the at-large pool.
    rating = np.array([ctx.team_rating(t) + sides[t].att_adj - sides[t].def_adj for t in teams])
    gp = wins + losses
    wpct = wins / np.maximum(gp, 1)
    opp = np.zeros((nT, nT))                       # games played (or scheduled) between each pair
    for r in s.itertuples():
        opp[idx[r.home], idx[r.away]] += 1
        opp[idx[r.away], idx[r.home]] += 1
    n_opp = np.maximum(opp.sum(1), 1)
    owp = wpct @ opp.T / n_opp                       # n x nT
    oowp = owp @ opp.T / n_opp
    sel = 0.25 * wpct + 0.50 * owp + 0.25 * oowp + rng.random((n, nT)) * 1e-6
    # automatic bids: each conference with 4+ D1 teams plays a 4-team single-elimination tournament (seeded by
    # conference record; semis and final at the higher seed). Most leagues play 4-6 teams; four is the core of it.
    confs = sorted({c for c in cof.values() if c and sum(v == c for v in cof.values()) >= 4})
    auto = np.zeros((n, nT), bool)

    def ko(hi, lo):
        hw, _ = play(hi, lo, False)
        return np.where(hw, hi, lo)
    for c in confs:
        mem = np.array([idx[t] for t in teams if cof[t] == c])
        key = (cw[:, mem] - cl[:, mem]) + wpct[:, mem] * 0.5 + rng.random((n, len(mem))) * 0.01
        top4 = mem[np.argsort(-key, axis=1)[:, :4]]
        w1, w2 = ko(top4[:, 0], top4[:, 3]), ko(top4[:, 1], top4[:, 2])
        # final at the better remaining seed: semi 1 winner is seed 1 or 4, semi 2 winner seed 2 or 3
        w1_top = w1 == top4[:, 0]
        host_1 = w1_top                              # seed 1 hosts; otherwise the 2/3 seed out-ranks seed 4
        champ_c = ko(np.where(host_1, w1, w2), np.where(host_1, w2, w1))
        auto[rows, champ_c] = True
    n_field = field_size if field_size else 18
    n_at = n_field - auto.sum(1)
    key = np.where(auto, -np.inf, sel)
    order = np.argsort(-key, axis=1)
    field_ = auto.copy()
    for k in range(int(n_at.max())):
        m = k < n_at
        field_[rows[m], order[m, k]] = True
    # optional extra strength draw for the bracket (weeks later). Backtest 2014-26: no gain at 1.5 goals, so off by default
    shock = shock + rng.normal(0, tourney_sd / 2 / 2, (n, nT))
    # seeding: field ranked by selection score; top 8 seeded and host round one. A field above 16 opens with
    # play-ins among the lowest seeds (18-team field: 15 v 18, 16 v 17; 17-team: 16 v 17), at the better seed.
    fsel = np.where(field_, sel, -np.inf)
    rank_in = np.argsort(-fsel, axis=1)[:, :n_field]          # n x field team indices by seed order
    made = field_.mean(0)
    seeded = np.zeros(nT); qf = np.zeros(nT); semi = np.zeros(nT); final = np.zeros(nT); champ = np.zeros(nT)
    np.add.at(seeded, rank_in[:, :8].ravel(), 1)
    ncaa_g = np.zeros(nT)                          # expected NCAA tournament games (player season totals)

    def g(hi, ai, neutral):
        hw, _ = play(hi, ai, neutral)
        return np.where(hw, hi, ai)
    extra = n_field - 16
    pins = [g(rank_in[:, 16 - extra + i], rank_in[:, n_field - 1 - i], False) for i in range(extra)]
    for i in range(extra):
        np.add.at(ncaa_g, rank_in[:, 16 - extra + i], 1); np.add.at(ncaa_g, rank_in[:, n_field - 1 - i], 1)
    sixteen = np.column_stack([rank_in[:, :16 - extra]] + pins) if extra else rank_in[:, :16]
    r1 = [g(sixteen[:, i], sixteen[:, 15 - i], False) for i in range(8)]   # 1v16, 2v15, ... 8v9, at higher seed
    np.add.at(ncaa_g, sixteen.ravel(), 1)
    for x in r1:
        np.add.at(qf, x, 1); np.add.at(ncaa_g, x, 1)
    # bracket: (1/16 v 8/9), (4/13 v 5/12), (2/15 v 7/10), (3/14 v 6/11) -> neutral QF
    q = [g(r1[0], r1[7], True), g(r1[3], r1[4], True), g(r1[1], r1[6], True), g(r1[2], r1[5], True)]
    for x in q:
        np.add.at(semi, x, 1); np.add.at(ncaa_g, x, 1)
    f1, f2 = g(q[0], q[1], True), g(q[2], q[3], True)
    np.add.at(final, f1, 1); np.add.at(final, f2, 1)
    np.add.at(ncaa_g, f1, 1); np.add.at(ncaa_g, f2, 1)
    c = g(f1, f2, True)
    np.add.at(champ, c, 1)
    total_g = {t: int(((s.home == t) | (s.away == t)).sum()) for t in teams}
    out = pd.DataFrame(dict(team=teams, conf=[cof[t] for t in teams], w=W0.astype(int), l=L0.astype(int),
                            cw=CW0.astype(int), cl=CL0.astype(int), gp_total=[total_g[t] for t in teams],
                            proj_w=wins.mean(0), proj_l=losses.mean(0), proj_cw=cw.mean(0), proj_cl=cl.mean(0),
                            proj_gd=gd.mean(0), w_p10=np.percentile(wins, 10, axis=0), w_p90=np.percentile(wins, 90, axis=0),
                            auto_bid=auto.mean(0), ncaa=made, seeded=seeded / n, qf=qf / n, semi=semi / n,
                            final=final / n, champion=champ / n, rating=rating, ncaa_gp=ncaa_g / n))
    out["xg_for"] = [np.mean([XN[idx[t], j, 0] for j in range(nT) if j != idx[t]]) for t in teams]
    out["xg_against"] = [np.mean([XN[idx[t], j, 1] for j in range(nT) if j != idx[t]]) for t in teams]
    out["sel_score"] = sel.mean(0)
    sched_out = left[["date", "home", "away", "neutral", "game_id", "source", "placeholder"]].copy()
    from scipy.stats import skellam
    ph = []
    for r in sched_out.itertuples():
        X = XN if r.neutral else XG
        mh, ma = X[idx[r.home], idx[r.away], 0], X[idx[r.home], idx[r.away], 1]
        ph.append(float(1 - skellam.cdf(0, mh, ma) + skellam.pmf(0, mh, ma) * mh / (mh + ma)))
    sched_out["p_home"] = ph
    sched_out["xg_home"] = [(XN if r.neutral else XG)[idx[r.home], idx[r.away], 0] for r in sched_out.itertuples()]
    sched_out["xg_away"] = [(XN if r.neutral else XG)[idx[r.home], idx[r.away], 1] for r in sched_out.itertuples()]
    wd = pd.DataFrame({t: np.bincount(wins[:, idx[t]].astype(int), minlength=25)[:25] / n for t in teams})
    return dict(table=out.sort_values(["champion", "ncaa", "proj_w"], ascending=False).reset_index(drop=True),
                schedule=sched_out, sides=sides, XG=XG, XN=XN, teams=teams, n=n, wins_dist=wd,
                strength_sd=strength_sd, frac_played=frac_played)


CLASS_NUM = {"Fr": 0, "So": 1, "Jr": 2, "Sr": 3, "Gr": 4}
CLASS_LABEL = {0: "Fr", 1: "So", 2: "Jr", 3: "Sr", 4: "Gr"}
IN_SEASON_K = 3.0          # games of weight on the preseason rate once the player has games this season (backtest 2-15)


def season_rates(ctx: Context, ov: dict | None = None) -> pd.DataFrame:
    """Preseason points-per-game for season totals, by class year (research/player_season_rates.py).
    Game ratings shrink hard toward position averages, which suits single games but leaves stars ~1.2 pts/g short over a
    season. This fit on 12,000 returning player-seasons (2017-26, leave-one-season-out MAE 0.397 vs 0.446 for the
    rating, bias 0) uses last season's ppg (weighted by games), the season before, and the rating, separately for
    sophomores, juniors, seniors and grad/5th-years: younger players grow (sophomores score ~1.3x their freshman
    rate), grad students regress. Class = the 2027 roster's year, else seasons seen in the box scores."""
    try:
        C = json.loads((LAKE / "season_rate_coef.json").read_text())["coef"]
    except (OSError, ValueError, KeyError):
        return pd.DataFrame(columns=["cls", "pts_pre"])
    pg = ctx.T["player_games"]
    x = pg[pg.played & (pg.g_sec == 0) & (pg.season < ctx.season) & (pg.date < ctx.asof)]
    s = x.groupby(["pid", "season"]).agg(gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum")).reset_index()
    s["ppg"] = (s.g + s.a) / s.gp
    s = s.sort_values(["pid", "season"])
    last = s.groupby("pid").tail(2)
    p1 = last.groupby("pid").tail(1).set_index("pid")
    p2 = last.groupby("pid").head(1).set_index("pid")
    n_seen = s.groupby("pid").size()
    out = pd.DataFrame(index=p1.index)
    gap = ctx.season - p1.season - ((p1.season < 2020) & (ctx.season > 2020)).astype(int)   # 2020 doesn't count
    ok = gap <= 2
    w1 = (p1.gp.clip(upper=15) / 15).where(ok, 0.0)
    pp1 = p1.ppg.where(ok, 0.0)
    pp2 = p2.ppg.where(p2.season != p1.season, p1.ppg).where(ok, 0.0)
    ro = ctx.rosters.drop_duplicates("pid").set_index("pid")
    yr = ro.get("year", pd.Series(dtype=str)).reindex(out.index).map(CLASS_NUM) if "year" in ro else pd.Series(np.nan, index=out.index)
    yov = (ov or {}).get("season", {}).get("year", {})
    if yov:
        yr = yr.copy()
        for p, v in yov.items():
            if p in yr.index and v in CLASS_NUM:
                yr[p] = CLASS_NUM[v]
    out["cls"] = yr.fillna(n_seen.reindex(out.index)).clip(1, 4).astype(int)
    rating = ctx.RR.pts.reindex(out.index)
    X = np.column_stack([np.ones(len(out)), pp1 * w1, w1, pp2 * w1, rating.fillna(0)])
    b = np.array([C.get(str(k), C["4"]) for k in out.cls])
    out["pts_pre"] = np.where(rating.notna(), np.clip((X * b).sum(1), 0, None), np.nan)
    return out


def player_season(ctx: Context, sim: dict, ov: dict | None = None):
    """Season totals = actual so far + rate x remaining games x active probability.
    Points rate: the class-year season rate (season_rates) blended with this season's points per game, adjusted for the
    strength of the opponents left (team xG in those games vs its xG against an average D1 team). Games: the
    schedule plus the team's expected NCAA tournament games from the season sim."""
    ov = ov or {}
    pg = ctx.T["player_games"]
    SR = season_rates(ctx, ov)
    tbl = sim["table"].set_index("team")
    ro_all = ctx.roster(ov).drop_duplicates("pid").set_index("pid")
    yr_all = (ro_all["year"] if "year" in ro_all else pd.Series(dtype=str)).copy()
    for p, v in ov.get("season", {}).get("year", {}).items():
        yr_all[p] = v
    exp_gp = {k: float(v) for k, v in ov.get("season", {}).get("gp", {}).items()}   # expected games played (season)
    rated = ov.get("players", {})
    cur = pg[(pg.season == ctx.season) & (pg.date < ctx.asof)]
    act = cur[cur.g_sec == 0].groupby("pid").agg(gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"),
                                                  sh=("sh", "sum"), sog=("sog", "sum"), gb=("gb", "sum"),
                                                  ct=("ct", "sum"), fow=("fow", "sum"), foa=("foa", "sum"))
    act["pts"] = act.g + act.a
    gact = cur[cur.g_sec > 0].groupby("pid").agg(gp=("game_id", "nunique"), sv=("sv", "sum"), ga=("ga", "sum"))
    sch = sim["schedule"]
    missed = {k: float(v) for k, v in ov.get("season", {}).get("games", {}).items()}
    ro = ctx.roster(ov)
    rows, grows = [], []
    for team in sim["teams"]:
        mine = sch[(sch.home == team) | (sch.away == team)]
        left = len(mine) + float(tbl.ncaa_gp.get(team, 0.0)) if "ncaa_gp" in tbl else len(mine)
        xs = pd.concat([mine[mine.home == team].xg_home, mine[mine.away == team].xg_away])
        team_xg = float(xs.mean()) if len(xs) else float(np.exp(ctx.TR["base"]))
        S = sim["sides"][team]
        active = list(S.players.index)
        extra = [p for p in ro[(ro.team == team) & (ro.pos != "G")].pid if p not in active]
        ids = active + extra
        r = ctx.anchor_volume(team, apply_player_overrides(ctx.player_table(ids, ov.get("season", {}).get("pos")),
                                                           ov.get("players", {})))
        # scale so expected team goals per game (active at 1.0 + bench at 0.12 appearance rate) equal team xG
        exp_g = r.loc[active].g.sum() + 0.12 * r.loc[extra].g.sum() if extra else r.loc[active].g.sum()
        k_g = team_xg / max(exp_g, 1e-6)
        k_opp = team_xg / max(float(tbl.xg_for.get(team, team_xg)), 1e-6)     # schedule strength left
        # faceoff draws per game ~ 3.4 + goals for + goals against (+OT); share them among the team's FO men
        # the way the game sim does (proven men by rate, unproven at a quarter weight; bench by appearance rate)
        opp_xg = float(pd.concat([mine[mine.home == team].xg_away, mine[mine.away == team].xg_home]).mean()) if len(xs) else team_xg
        draws_g = 3.4 + team_xg + opp_xg          # every draw is taken by both teams: FO men take all of them
        fom = r[r.foa > 3]
        wfo = {p: float(r.foa[p]) * (1.0 if float(r.n_w.get(p, 0) or 0) > 0.5 else 0.25) * (1.0 if p in active else 0.12)
               for p in fom.index}
        wsum = sum(wfo.values()) or 1.0
        for pid in ids:
            p_act = 1.0 if pid in active else 0.12
            x = r.loc[pid]
            a0 = act.loc[pid] if pid in act.index else None
            get = lambda c: float(a0[c]) if a0 is not None else 0.0
            if pid in exp_gp:            # user's expected games for the whole season (played + to come)
                n_left = max(min(exp_gp[pid] - get("gp"), left), 0)
            else:
                n_left = max(left * p_act - missed.get(pid, 0), 0)
            g_rate, a_rate = x.g * k_g, x.a * k_g
            pre = SR.pts_pre.get(pid, np.nan) if len(SR) else np.nan
            if any(k in rated.get(pid, {}) for k in ("sh", "shp", "a")):
                pre = float(x.g + x.a)   # the user's scoring ratings are taken as the season rate
            if pd.notna(pre) or get("gp") > 0:
                # points/game: class-year season rate (or the game rating for freshmen / unrated) shrunk with this
                # season's ppg, then split goals/assists by the player's rating mix
                pre = float(pre) if pd.notna(pre) else float(x.g + x.a)
                gp0 = get("gp")
                ppg = (pre * IN_SEASON_K + get("pts")) / (IN_SEASON_K + gp0) if gp0 > 0 else pre
                sh_g = float(x.g / (x.g + x.a)) if (x.g + x.a) > 0 else 0.5
                if gp0 > 0 and get("pts") > 0:
                    sh_g = (sh_g * IN_SEASON_K + get("g") / get("pts") * gp0) / (IN_SEASON_K + gp0)
                g_rate, a_rate = ppg * sh_g * k_opp, ppg * (1 - sh_g) * k_opp
            cl = CLASS_NUM.get(str(yr_all.get(pid, "")), None)
            cl = CLASS_LABEL.get(cl if cl is not None else (int(SR.cls[pid]) if pid in SR.index else 0), "")
            rows.append(dict(player=pid, Player=x["name"], Team=team, Pos=x.pos, Class=cl, gp=get("gp"), g=get("g"), a=get("a"),
                             pts=get("pts"), sh=get("sh"), gb=get("gb"), ct=get("ct"), fow=get("fow"), foa=get("foa"),
                             games_left=n_left, g_rate=g_rate, a_rate=a_rate, sh_rate=x.sh, gb_rate=x.gb,
                             ct_rate=x.ct, fow_rate=draws_g * wfo.get(pid, 0) / wsum / max(p_act, 1e-9) * x.fo_pct,
                             foa_rate=draws_g * wfo.get(pid, 0) / wsum / max(p_act, 1e-9), active=pid in active))
        g = S.goalie
        if g is not None:
            a0 = gact.loc[g] if g in gact.index else None
            i = sim["teams"].index(team)
            xga = float(np.mean([sim["XN"][j, i, 0] for j in range(len(sim["teams"])) if j != i]))
            n_left = max(left - missed.get(g, 0), 0)
            sf = xga / max(1 - S.goalie_sv, 0.05)
            grows.append(dict(player=g, Player=ctx.names.get(g, "?"), Team=team, Pos="G",
                              gp=float(a0.gp) if a0 is not None else 0, sv=float(a0.sv) if a0 is not None else 0,
                              ga=float(a0.ga) if a0 is not None else 0, games_left=n_left, sv_rate=S.goalie_sv,
                              proj_sv=(float(a0.sv) if a0 is not None else 0) + n_left * (sf - xga),
                              proj_ga=(float(a0.ga) if a0 is not None else 0) + n_left * xga))
    d = pd.DataFrame(rows)
    d["proj_gp"] = d.gp + d.games_left
    for c in ["g", "a", "sh", "gb", "ct", "fow", "foa"]:
        d[f"proj_{c}"] = d[c] + d[f"{c}_rate"] * d.games_left
    d["proj_pts"] = d.proj_g + d.proj_a
    return d.sort_values("proj_pts", ascending=False).reset_index(drop=True), pd.DataFrame(grows)
