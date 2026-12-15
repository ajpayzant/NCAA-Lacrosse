"""Season schedule = ncaa.com scoreboard (played + listed games) + ESPN scoreboard + school schedule grids,
merged on (date, home, away). Team names from every source are mapped to ncaa.com slugs.

For the season projection, teams whose published schedule is short get placeholder games: the rest of last season's
regular-season matchups (same home/away), flagged `placeholder` and dated across the open weeks.
"""
from __future__ import annotations

import datetime as dt
import json
import re

import pandas as pd

from . import sources as S
from .lake import norm
from .paths import CURRENT_SEASON, LAKE, RAW

ALIAS = {"ualbany": "albany-ny", "albany": "albany-ny", "university at albany": "albany-ny", "boston university": "boston-u",
         "bu": "boston-u", "loyola maryland": "loyola-maryland", "loyola": "loyola-maryland", "loyola md": "loyola-maryland",
         "saint josephs": "saint-josephs", "st josephs": "saint-josephs", "st johns": "st-johns-ny",
         "queens university": "queens-nc", "queens university of charlotte": "queens-nc", "queens": "queens-nc",
         "long island university": "long-island", "long-island": "long-island", "umass lowell": "umass-lowell", "massachusetts lowell": "umass-lowell",
         "university of massachusetts lowell": "umass-lowell", "umass": "massachusetts", "massachusetts": "massachusetts",
         "umbc": "umbc", "university of maryland baltimore county": "umbc", "maryland baltimore county": "umbc",
         "njit": "njit", "new jersey institute of technology": "njit", "pennsylvania": "penn", "penn": "penn",
         "university of pennsylvania": "penn", "unc": "north-carolina", "north carolina": "north-carolina",
         "ohio state": "ohio-st", "penn state": "penn-st", "cleveland state": "cleveland-st", "mount st marys": "mt-st-marys",
         "mt st marys": "mt-st-marys", "st bonaventure": "st-bonaventure", "stony brook": "stony-brook", "high point": "high-point",
         "army west point": "army", "navy": "navy", "air force": "air-force", "hobart": "hobart", "hobart college": "hobart",
         "le moyne": "le-moyne", "holy cross": "holy-cross", "sacred heart": "sacred-heart", "robert morris": "robert-morris",
         "notre dame": "notre-dame", "johns hopkins": "johns-hopkins", "vmi": "vmi", "virginia military institute": "vmi"}
DROP = re.compile(r"scrimmage|exbh|exhibition|alumni|tournament|championship|first round|semifinal|quarterfinal|final four|"
                  r"tba|to be determined|^\s*$", re.I)


def teams_index() -> dict:
    """normalised name/short/code -> slug, from every season's ncaa.com team metadata."""
    T = pd.read_parquet(LAKE / "team_seasons_meta.parquet")
    idx = {}
    for r in T.itertuples():
        for k in (r.team.replace("-", " "), r.short, r.full, r.code):
            if isinstance(k, str) and k:
                idx[norm(k.replace("St.", "St"))] = r.team
    for k, v in ALIAS.items():
        idx[norm(k)] = v
    return idx


def to_slug(name: str, idx: dict) -> str | None:
    s = re.sub(r"\(.*?\)|\*|#\d+", " ", str(name))
    s = norm(s.replace("St.", "St"))
    if s in idx:
        return idx[s]
    for pre in ("university of ", "the "):
        if s.startswith(pre) and s[len(pre):] in idx:
            return idx[s[len(pre):]]
    for suf in (" university", " college"):
        if s.endswith(suf) and s[: -len(suf)] in idx:
            return idx[s[: -len(suf)]]
    return None


def _date(s: str, season: int):
    s = re.sub(r"\(.*?\)", "", s).strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return pd.Timestamp(dt.datetime.strptime(s, fmt))
        except ValueError:
            pass
    return None


def build(season: int = CURRENT_SEASON, fetch: bool = True) -> pd.DataFrame:
    idx = teams_index()
    rows = []
    # 1) ncaa.com scoreboard
    G = pd.read_parquet(LAKE / "schedule_ncaa.parquet")
    for r in G[G.season == season].itertuples():
        rows.append(dict(date=r.date, home=r.home, away=r.away, neutral=bool(r.neutral), game_id=r.game_id,
                         source="ncaa", start_epoch=r.start_epoch, hg=r.hg, ag=r.ag, state=r.state,
                         postseason=bool(r.postseason)))
    # 2) ESPN
    for d in S.season_dates(season):
        if fetch and d >= dt.date.today() - dt.timedelta(days=3):
            evs = S.espn_scoreboard(d, refresh=True)
        else:
            p = RAW / "espn" / f"{d:%Y%m%d}.json"
            evs = json.loads(p.read_text(encoding="utf-8")) if p.exists() else (S.espn_scoreboard(d) if fetch else [])
        for e in evs:
            c = e["competitions"][0]
            h = next(t for t in c["competitors"] if t["homeAway"] == "home")
            a = next(t for t in c["competitors"] if t["homeAway"] == "away")
            hs, as_ = to_slug(h["team"].get("location", ""), idx), to_slug(a["team"].get("location", ""), idx)
            if hs and as_:
                rows.append(dict(date=pd.Timestamp(e["date"][:10]) if False else pd.Timestamp(d), home=hs, away=as_,
                                 neutral=bool(c.get("neutralSite")), game_id=None, source="espn",
                                 start_epoch=int(pd.Timestamp(e["date"]).timestamp()), hg=None, ag=None,
                                 state="pre"))
    # 3) school grids
    for f in sorted((RAW / "schedules" / str(season)).glob("*.json")):
        me = f.stem
        games_ = json.loads(f.read_text(encoding="utf-8"))
        # card-layout pages say "vs" for home and neutral games alike: home city = the most common "vs" location
        vs_locs = [g.get("location", "") for g in games_ if str(g.get("at", "")).lower() == "vs" and g.get("location")]
        home_city = max(set(vs_locs), key=vs_locs.count) if vs_locs else ""
        for g in games_:
            if DROP.search(g["opp"]) or "(scrimmage" in g["opp"].lower():
                continue
            d = _date(g["date"], season)
            o = to_slug(g["opp"], idx)
            if d is None or o is None or d.year != season or d.month > 5 or d.month < 2 and d.day < 25:
                continue
            if d.month == 5 and (d.day > 3 or at.startswith("neutral") if (at := g["at"].lower()) else False):
                continue                     # May: conference-tournament guesses ("vs Atlantic 10", neutral rematches)
            at = g["at"].lower()
            home, away = (me, o) if at.startswith("home") or at == "vs" else (o, me)
            neutral = at.startswith("neutral") or (at == "vs" and bool(home_city) and g.get("location", "") != home_city)
            rows.append(dict(date=d, home=home, away=away, neutral=neutral, game_id=None,
                             source="school", start_epoch=0, hg=None, ag=None, state="pre"))
    X = pd.DataFrame(rows)
    X["pair"] = [tuple(sorted(p)) for p in zip(X.home, X.away)]
    pri = {"ncaa": 0, "espn": 1, "school": 2}
    X["pri"] = X.source.map(pri)
    X["postseason"] = X.get("postseason", pd.Series(False, index=X.index)).fillna(False).astype(bool)
    # source priority first, then date: within a pair's +-1-day window the ncaa.com row (with the score) always wins
    X = X.sort_values(["pri", "date"])
    # same pair within 1 day = one game (sources disagree on time zones)
    X["dkey"] = X.date.dt.normalize()
    keep, seen = [], {}
    for r in X.itertuples():
        k = r.pair
        hit = [d for d in seen.get(k, []) if abs((d - r.dkey).days) <= 1]
        if hit:
            continue
        seen.setdefault(k, []).append(r.dkey)
        keep.append(r.Index)
    # venue: a school's own page beats the ESPN listing (ESPN files neutral-site games as home games). For a kept
    # ESPN row with a matching school row (same pair, +-1 day), take the school row's home/away and neutral flag.
    sch_rows = X[X.source == "school"]
    sch_idx = {}
    for r in sch_rows.itertuples():
        sch_idx.setdefault(r.pair, []).append(r)
    X = X.loc[keep].drop(columns=["pri"]).reset_index(drop=True)
    for i, r in X[X.source == "espn"].iterrows():
        for m in sch_idx.get(r.pair, []):
            if abs((m.dkey - r.dkey).days) <= 1:
                X.at[i, "neutral"] = bool(m.neutral)
                if not m.neutral:
                    X.at[i, "home"], X.at[i, "away"] = m.home, m.away
                break
    X = X.drop(columns=["dkey"])
    X["season"] = season
    X["placeholder"] = False
    return X.sort_values("date").reset_index(drop=True)


def with_placeholders(X: pd.DataFrame, d1: list[str], season: int = CURRENT_SEASON, target: int | None = None) -> pd.DataFrame:
    """Fill unpublished schedules so every D1 team plays a realistic number of games against realistic opponents.

    Target per team = last season's regular-season games against D1 opponents (a new team: the D1 median).
    1. Last season's matchups (same home/away), conference games first: conference pairs repeat 86-99% of the time
       year to year, non-conference pairs 65-71% (2024-26). A matchup is added only while BOTH teams are below
       their targets (no team is pushed past last season's count).
    2. Teams still short: extra games against the closest-rated short teams (non-conference schedules are made
       between programmes of similar level), alternating home and away.
    Every added game is flagged `placeholder`; published games always come first and replace them as they appear."""
    G = pd.read_parquet(LAKE / "games.parquet")
    prev = G[(G.season == season - 1) & ~G.postseason]
    prev = prev[prev.home.isin(d1) & prev.away.isin(d1)]
    reg = X[X.home.isin(d1) & X.away.isin(d1) & ~X.get("postseason", pd.Series(False, index=X.index)).fillna(False).astype(bool)]
    cnt = pd.concat([reg.home, reg.away]).value_counts().to_dict()
    prev_cnt = pd.concat([prev.home, prev.away]).value_counts()
    med = int(prev_cnt.median()) if len(prev_cnt) else 14
    tgt = {t: int(target or prev_cnt.get(t, med)) for t in d1}
    have = {tuple(sorted(p)) for p in zip(reg.home, reg.away)}
    meta = pd.read_parquet(LAKE / "team_seasons_meta.parquet")
    conf = meta[meta.conf_seo != ""].sort_values("season").groupby("team").conf_seo.last().to_dict()
    add = []

    def put(home, away, date, neutral=False):
        p = tuple(sorted((home, away)))
        add.append(dict(date=date, home=home, away=away, neutral=bool(neutral), game_id=None, source="last season",
                        start_epoch=0, hg=None, ag=None, state="pre", pair=p, season=season, placeholder=True,
                        postseason=False))
        have.add(p)
        cnt[home] = cnt.get(home, 0) + 1
        cnt[away] = cnt.get(away, 0) + 1

    short = lambda t: cnt.get(t, 0) < tgt[t]
    room = lambda t: cnt.get(t, 0) < tgt[t]
    prev = prev.assign(conf_game=[conf.get(h, "h") == conf.get(a_, "a") for h, a_ in zip(prev.home, prev.away)])
    for r in prev.sort_values(["conf_game", "date"], ascending=[False, True]).itertuples():
        p = tuple(sorted((r.home, r.away)))
        if p in have:
            continue
        if short(r.home) and short(r.away):
            put(r.home, r.away, r.date + pd.DateOffset(years=1), r.neutral)
    # 2) still short: pair with the closest-rated short teams (rating = last season's goal margin per game)
    tg = pd.concat([prev.assign(team=prev.home, m=prev.hg - prev.ag), prev.assign(team=prev.away, m=prev.ag - prev.hg)])
    rating = tg.groupby("team").m.mean().to_dict()
    day = pd.Timestamp(f"{season}-02-20")
    for _ in range(400):
        need = sorted([t for t in d1 if short(t)], key=lambda t: cnt.get(t, 0) - tgt[t])
        if len(need) < 2:
            break
        t = need[0]
        opts = [o for o in d1 if o != t and room(o) and tuple(sorted((t, o))) not in have]
        if not opts:
            tgt[t] = cnt.get(t, 0)               # nobody left to play: accept a shorter schedule
            continue
        o = min(opts, key=lambda o: (not short(o), abs(rating.get(o, 0) - rating.get(t, 0))))
        home, away = (t, o) if sum(1 for g_ in add if g_["home"] == t) <= sum(1 for g_ in add if g_["away"] == t) else (o, t)
        put(home, away, day)
        day += pd.Timedelta(days=7) if day.month < 4 else pd.Timedelta(days=-49)
    out = pd.concat([X, pd.DataFrame(add)], ignore_index=True) if add else X
    return out.sort_values("date").reset_index(drop=True)
