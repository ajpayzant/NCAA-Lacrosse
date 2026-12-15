"""Walk-forward features: for each game, ratings as of the game date + the players who actually played.

    python -m ncaa.backtest 2014 2026   -> data/cache/bt/season_YYYY.parquet (resumable), merged into
                                          data/cache/bt_features.parquet, data/cache/bt_players.parquet
Games before 2022 get team-rating features only (no box scores).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import lineups as LU
from . import ratings as R
from .paths import CACHE, FIRST_PLAYER_SEASON, LAKE


def params() -> R.Params:
    pj = LAKE / "params.json"
    return R.Params(**(json.loads(pj.read_text()) if pj.exists() else {}))


_NP = {}


def new_player(pos, pri, P):
    """Default (prior-only) player for a position. Cached per priors table: rebuilding it per call was 90% of runtime."""
    k = (id(pri), pos)
    if k not in _NP:
        if len(_NP) > 400:
            _NP.clear()
        _NP[k] = R.new_player(pos, pri, P)
    return _NP[k]


def _g(pids, RR, pos, pri, P):
    return float(sum(RR.g[p] if p in RR.index else new_player(pos.get(p, "M"), pri, P).g for p in pids))


def usual_g(pg_team: pd.DataFrame, RR: pd.DataFrame, asof, pri, P) -> float:
    """The team's usual lineup goal rate: mean over its last 5 games of the core 24 (by pre-game value)."""
    last = pg_team[(pg_team.date < asof) & (pg_team.pos != "G") & (pg_team.g_sec == 0)].sort_values("date")
    gids = last.game_id.drop_duplicates().tail(5)
    if not len(gids):
        return np.nan
    pos = dict(zip(last.pid, last.pos))
    pf = lambda ps: new_player(ps, pri, P)
    vals = []
    for gid in gids:
        x = last[last.game_id == gid]
        st = list(x[x.starter].pid) if "starter" in x else ()
        vals.append(_g(LU.core(list(x.pid), RR, lambda p: pos.get(p, "M"), pf, starters=st), RR, pos, pri, P))
    return float(np.mean(vals))


def lineup_feats(sk, gk, RR, GR, lg, pri, P):
    pos = dict(zip(sk.pid, sk.pos))
    keep = LU.core(list(sk.pid), RR, lambda p: pos.get(p, "M"), lambda ps: new_player(ps, pri, P),
                   starters=list(sk[sk.starter].pid) if "starter" in sk else ())
    sk = sk[sk.pid.isin(keep)]
    rr = RR.reindex(sk.pid)
    miss = rr.g.isna().to_numpy()
    g = np.where(miss, [new_player(p, pri, P).g for p in sk.pos], rr.g.fillna(0).to_numpy())
    sh = np.where(miss, [new_player(p, pri, P).sh for p in sk.pos], rr.sh.fillna(0).to_numpy())
    st = gk.sort_values("g_sec", ascending=False).pid.head(1)
    sv = float(GR.sv.reindex(st).fillna(lg - 0.01).mean()) if len(st) else lg - 0.01
    fo = sk[sk.foa > 0].sort_values("foa", ascending=False).pid.head(1)
    fo_p = float(RR.fo_pct.reindex(fo).fillna(0.45).iat[0]) if len(fo) else np.nan
    return dict(g=float(g.sum()), sh=float(sh.sum()), sv=sv, fo_man=fo_p, n_new=int(miss.sum()))


BT = CACHE / "bt"          # one file per season: resumable, low memory


def build_season(season: int, g, tg, pg, P) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward features for every game of one season (ratings as of each game's morning)."""
    out, pout = [], []
    hist_all = pg[(pg.season >= season - 4) & (pg.season <= season)]       # ratings look back <= 3 seasons
    by_game = {k: v for k, v in hist_all[hist_all.season == season].groupby(["game_id", "team"])}
    by_team = {k: v for k, v in hist_all.groupby("team")}
    for d in sorted(g[g.season == season].date.unique()):
        d = pd.Timestamp(d)
        TR = R.teams(tg, d, P)
        h = hist_all[hist_all.date < d]
        box = season >= FIRST_PLAYER_SEASON and len(h) > 0
        if box:
            pri = R.position_priors(pg[(pg.date < d) & (pg.season >= season - 4)])
            RR = R.players(h, d, P, pri)
            GR, lg = R.goalies(h, d, P)
        for gm in g[g.date == d].itertuples():
            rec = dict(game_id=gm.game_id, season=gm.season, date=d, postseason=gm.postseason, neutral=gm.neutral,
                       home=gm.home, away=gm.away, hg=gm.hg, ag=gm.ag, ot=gm.ot, env=TR["env"], home_edge=TR["home"],
                       h_seen=gm.home in TR["att"].index, a_seen=gm.away in TR["att"].index)
            rec["s_h"], rec["s_a"] = R.team_xg(TR, gm.home, gm.away, gm.neutral)
            rec["h_fo"], rec["a_fo"] = float(TR["fo"].get(gm.home, 0.5)), float(TR["fo"].get(gm.away, 0.5))
            rec["h_saf"], rec["a_saf"] = float(TR["sa_f"].get(gm.home, 1)), float(TR["sa_f"].get(gm.away, 1))
            if box:
                rec["lg_sv"] = lg
                for side, t in [("h", gm.home), ("a", gm.away)]:
                    x = by_game.get((gm.game_id, t))
                    if x is None:
                        continue
                    sk = x[(x.pos != "G") & (x.g_sec == 0)]
                    gk = x[x.g_sec > 0]
                    if len(sk) < 8:
                        continue
                    for k, v in lineup_feats(sk, gk, RR, GR, lg, pri, P).items():
                        rec[f"{side}_{k}"] = v
                    tt = by_team.get(t)
                    rec[f"{side}_usual"] = usual_g(tt, RR, d, pri, P) if tt is not None else np.nan
                    rr = RR.reindex(sk.pid)
                    pout.append(pd.DataFrame(dict(game_id=gm.game_id, season=gm.season, date=d, team=t, side=side,
                                                  pid=sk.pid.to_numpy(), pos=sk.pos.to_numpy(),
                                                  **{f"r_{c}": rr[c].to_numpy() for c in ["g", "a", "sh", "sog", "gb", "ct", "to", "fo_pct", "foa", "n_w"]},
                                                  **{c: sk[c].to_numpy() for c in ["g", "a", "sh", "sog", "gb", "ct", "to", "fow", "foa"]})))
            out.append(rec)
    return pd.DataFrame(out), (pd.concat(pout, ignore_index=True) if pout else pd.DataFrame())


def build(first=2016, last=2026, P=None, force=False):
    """Season by season; each season saved to data/cache/bt/ as soon as it is done, finished seasons skipped on rerun.
    Then merged into bt_features.parquet / bt_players.parquet for ncaa.fit."""
    import gc
    import time
    P = P or params()
    BT.mkdir(parents=True, exist_ok=True)
    stamp = f"{(LAKE / 'player_games.parquet').stat().st_mtime:.0f}"     # lake version: a rebuilt lake reruns seasons
    for season in range(first, last + 1):
        fs, fp_, fv = BT / f"season_{season}.parquet", BT / f"players_{season}.parquet", BT / f"season_{season}.stamp"
        if fs.exists() and fv.exists() and fv.read_text() == stamp and not force:
            print(f"{season}: done earlier, skipped", flush=True)
            continue
        t0 = time.time()
        g = pd.read_parquet(LAKE / "games.parquet")
        tg = pd.read_parquet(LAKE / "team_games.parquet")
        pg = pd.read_parquet(LAKE / "player_games.parquet")
        pg = pg[pg.played & (pg.season >= season - 4) & (pg.season <= season)]
        f, p = build_season(season, g, tg, pg, P)
        f.to_parquet(fs)
        p.to_parquet(fp_)
        fv.write_text(stamp)
        print(f"{season}: {len(f)} games, {len(p):,} player rows, {time.time() - t0:.0f}s", flush=True)
        del g, tg, pg, f, p
        gc.collect()
    return merge(first, last)


def merge(first=2016, last=2026):
    fs = [pd.read_parquet(BT / f"season_{s}.parquet") for s in range(first, last + 1) if (BT / f"season_{s}.parquet").exists()]
    ps = [pd.read_parquet(BT / f"players_{s}.parquet") for s in range(first, last + 1) if (BT / f"players_{s}.parquet").exists()]
    f = pd.concat(fs, ignore_index=True)
    p = pd.concat([x for x in ps if len(x)], ignore_index=True) if ps else pd.DataFrame()
    f.to_parquet(CACHE / "bt_features.parquet")
    p.to_parquet(CACHE / "bt_players.parquet")
    return f, p


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:3]] or [2016, 2026]
    f, p = build(*a)
    print(len(f), "games;", len(p), "player rows")
