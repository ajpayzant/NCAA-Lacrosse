"""Projected active lineups for upcoming games (college: ~20-24 field players play, 1 goalie usually all game).

In season: the team's most recent game's players who appear on the current roster, refilled from the roster by
rating (same position first). Preseason / first game: the roster's best-rated players by position slot
(A 4, M 8, FO 2, SSDM 3, LSM 2, D 5).
Starting goalie = last starter on the roster; preseason = roster goalie with most weighted shots faced.
Overrides: {"inactive": [pid], "active": [pid], "goalie": pid}.
"""
from __future__ import annotations

import pandas as pd

SLOTS = {"A": 4, "M": 8, "FO": 2, "SSDM": 3, "LSM": 2, "D": 5}
N_FIELD = sum(SLOTS.values())


def _value(RR, pid, pos, pri_fn):
    if pid in RR.index:
        r = RR.loc[pid]
        return float(r.pts + 0.25 * r.gb + 0.35 * r.ct + (0.15 * r.foa * (r.fo_pct - 0.45) if pos == "FO" else 0))
    p = pri_fn(pos)
    return float(p.pts + 0.25 * p.gb + 0.35 * p.ct) * 0.9


def core(pids, RR, pos_of, pri_fn, n: int = N_FIELD, starters=()) -> list:
    """The n most valuable field players of a list (by pre-game rating), starters always in. Box scores list everyone
    who dressed and blowouts use more of the bench, so using every player who appeared leaks the result into lineup
    strength. Starters are known before the game (lineups are announced), so they never leak."""
    pids = list(dict.fromkeys(pids))
    if len(pids) <= n:
        return pids
    st = set(starters)
    return sorted(pids, key=lambda p: (p not in st, -_value(RR, p, pos_of(p), pri_fn)))[:n]


def project_lineup(team, asof, pg, roster, RR, GR, pri_fn, ov: dict | None = None) -> dict:
    asof = pd.Timestamp(asof)
    ov = ov or {}
    ro = roster[roster.team == team]
    ro_ids = list(ro.pid)
    pos = dict(zip(ro.pid, ro.pos))
    inactive = set(ov.get("inactive", []))
    hist = pg[(pg.team == team) & (pg.date < asof) & pg.played]
    cur = hist[hist.season == (asof.year if asof.month <= 7 else asof.year + 1)]
    pool = [p for p in ro_ids if pos.get(p) != "G" and p not in inactive]
    val = {p: _value(RR, p, pos.get(p, "M"), pri_fn) for p in pool}
    if len(cur):
        last_gid = cur.sort_values("date").game_id.iloc[-1]
        lg = hist[(hist.game_id == last_gid) & (hist.pos != "G") & (hist.g_sec == 0)]
        lg = lg[lg.pid.isin(val)]
        starters = set(lg[lg.starter].pid) if "starter" in lg else set()
        # last game's starters first (known from school box scores), then its most valuable subs: not the whole bench
        base = sorted(lg.pid, key=lambda x: (x not in starters, -val[x]))[:N_FIELD]
        src = "last game"
    else:
        base, src = [], "roster"
    chosen = list(dict.fromkeys(base))
    if len(chosen) < N_FIELD:
        # fill by slot, then best remaining
        for ps, n in SLOTS.items():
            have = sum(pos.get(p) == ps for p in chosen)
            for p in sorted([p for p in pool if pos.get(p) == ps and p not in chosen], key=lambda x: -val[x]):
                if have >= n:
                    break
                chosen.append(p)
                have += 1
        for p in sorted([p for p in pool if p not in chosen], key=lambda x: -val[x]):
            if len(chosen) >= N_FIELD:
                break
            chosen.append(p)
    for p in ov.get("active", []):
        if p not in chosen:
            chosen.append(p)
    if not chosen:
        # no roster and no history (a new programme, or a team missing from the archive): a full lineup of
        # position-average newcomers (priors), so the team still projects instead of breaking the season sim
        chosen = [f"{team}:newcomer-{ps}-{i}" for ps, n in SLOTS.items() for i in range(n)]
        src = "newcomers"
    # goalie
    goalie = ov.get("goalie")
    gk_ro = [p for p in ro_ids if pos.get(p) == "G" and p not in inactive]
    if goalie is None:
        gh = hist[hist.g_sec > 0].sort_values(["date", "g_sec"])
        for g in gh.drop_duplicates("game_id", keep="last").pid.iloc[::-1]:
            if g in gk_ro:
                goalie = g
                break
    if goalie is None and gk_ro:
        goalie = max(gk_ro, key=lambda g: (GR.wsf.get(g, 0) if g in GR.index else 0))
    return dict(team=team, players=chosen, goalie=goalie, source=src if not ov else "override",
                n_roster=len(ro_ids), inactive=sorted(inactive))
