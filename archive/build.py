"""Build the clean historic archive (archive/clean/*.parquet) from the write-once raw pages.

Sources
  archive/raw/school/{team}/{season}/   school-site stats page, season roster, every box score  (fetch_school.py)
  data/raw/                             ncaa.com scoreboards, box scores, play-by-play          (ncaa/sources.py)
  data/lake/                            ncaa.com-derived lake (games, team_games, player_games, goals ...)

Clean tables (one schema, documented in archive/SCHEMA.md)
  sb_games          one row per school box score, matched to the ncaa.com game (game_id) by date + school + score
  sb_player_games   field-player lines from school box scores: starter flag + starting position, jersey, roster id
  sb_goalie_games   goalie lines with exact minutes (every goalie, including backups)
  sb_team_periods   team stats by quarter (shots, SOG, saves, GB, TO, clears, faceoffs, extra-man ...)
  sb_rosters        season rosters: listed position, class, height, weight, hometown, high school
  sb_season_stats   season cumulative player stats incl. games played / games started
  manifest          every fetch (url, path, status, bytes, sha1, fetched_at)
  parse_log         every raw page that failed to parse

    python archive/build.py
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "archive"))
import parse_school as PS  # noqa: E402

RAW = ROOT / "archive" / "raw" / "school"
CLEAN = ROOT / "archive" / "clean"
LAKE = ROOT / "data" / "lake"

POS = {"A": "A", "ATT": "A", "AT": "A", "M": "M", "MF": "M", "MID": "M", "D": "D", "DEF": "D", "G": "G", "GK": "G",
       "GOAL": "G", "LSM": "LSM", "SSDM": "SSDM", "DM": "SSDM", "FO": "FO", "M/FO": "FO", "FOGO": "FO", "LSM/D": "LSM",
       "D/LSM": "LSM", "A/M": "A", "M/A": "M", "M/D": "SSDM", "D/M": "LSM", "F/O": "FO"}


def norm_pos(p: str) -> str:
    p = re.sub(r"[^A-Z/]", "", str(p).upper())
    return POS.get(p, POS.get(p.split("/")[0], "")) if p else ""


def nkey(name: str) -> str:
    """Same normalisation as ncaa.lake.norm, so archive names join to ncaa.com names."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " ").replace(".", " ").replace("'", ""))
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def _read(p: Path) -> str:
    return gzip.decompress(p.read_bytes()).decode("utf-8", "ignore")


def parse_one(args):
    team, season, f = args
    try:
        b = PS.parse_box(_read(f))
    except Exception as e:  # noqa: BLE001
        return dict(err=f"{type(e).__name__}: {e}", team=team, season=season, file=str(f))
    return dict(team=team, season=season, box_id=f.name.split(".")[0], box=b, file=str(f))


def parse_date(s: str):
    try:
        return pd.Timestamp(pd.to_datetime(s, format="%m/%d/%Y"))
    except (ValueError, TypeError):
        return pd.NaT


def _slug_from_label(label: str, slugs: dict) -> str:
    """Map a box-score team label ('Army West Point', 'RUTGERS', 'UMass') to an ncaa.com slug."""
    k = nkey(label).replace(" ", "")
    if k in slugs:
        return slugs[k]
    best, score = "", 0.0
    for kk, sl in slugs.items():
        if not kk:
            continue
        if k.startswith(kk) or kk.startswith(k):
            sc = min(len(k), len(kk)) / max(len(k), len(kk)) + 0.5
        else:
            common = len(set(k) & set(kk)) / max(len(set(k) | set(kk)), 1)
            sc = common if common > 0.8 else 0
        if sc > score:
            best, score = sl, sc
    return best if score >= 0.6 else ""


def add_school_only_games(games, P, GK, res):
    """Games ncaa.com does not list (mostly 2012-16): build them from the school box score. The same game seen from
    both schools collapses to one id: school-<date>-<teamA>-<teamB> (teams sorted)."""
    T = pd.read_parquet(LAKE / "teams.parquet")
    meta = pd.read_parquet(LAKE / "team_seasons_meta.parquet")
    slugs = {}
    for df in (T, meta):
        for c in ("short", "full", "code"):
            if c in df:
                for sl, v in zip(df.team, df[c]):
                    if isinstance(v, str) and v:
                        slugs.setdefault(nkey(v).replace(" ", ""), sl)
    for sl in set(T.team) | set(meta.team):
        slugs.setdefault(sl.replace("-", ""), sl)
    um = games.game_id.isna()
    to_s = lambda x: x.map(lambda v: "" if pd.isna(v) else str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) else str(v)).astype(object)
    games["game_id"] = to_s(games.game_id)
    for df in (P, GK):
        df["game_id"] = to_s(df.game_id)
        df["team"] = df.team.astype(object)
    for c in ("home", "away"):
        games[c] = games[c].astype(object)
    games["hg"], games["ag"] = games.hg.astype(float), games.ag.astype(float)
    games["goals_match"] = games.goals_match.astype(object)
    for i in games[um].index:
        r = games.loc[i]
        labs = [l for l in r["labels"].split("|") if l]
        if len(labs) != 2:
            continue
        own = r["owner"]
        sl = {l: _slug_from_label(l, slugs) for l in labs}
        # the owner's own label: whichever maps to the owner, else the other one is the opponent
        own_lab = next((l for l in labs if sl[l] == own), None)
        if own_lab is None:
            own_lab = max(labs, key=lambda l: len(set(nkey(l).replace(" ", "")) & set(own.replace("-", ""))))
        opp_lab = next(l for l in labs if l != own_lab)
        opp = sl[opp_lab] or "nonD1:" + nkey(opp_lab).replace(" ", "-")
        lab2 = {own_lab: own, opp_lab: opp}
        pp = P[P.box_id.eq(r["box_id"]) & P.owner.eq(own)]
        gf = int(pp[pp.team_label == own_lab].g.sum())
        ga = int(pp[pp.team_label == opp_lab].g.sum())
        home_is_own = " at " not in r["title"].split(" on ")[0]           # "Lacrosse vs X" = home, "at X" = away
        home, away = (own, opp) if home_is_own else (opp, own)
        gid = "school-" + (r["date"].strftime("%Y%m%d") if pd.notna(r["date"]) else "nodate") + "-" + "-".join(sorted([own, opp]))
        games.loc[i, ["game_id", "home", "away", "hg", "ag", "goals_match"]] = [gid, home, away,
                                                                              gf if home_is_own else ga, ga if home_is_own else gf, True]
        games.loc[i, "source"] = "school only"
        for df in (P, GK):
            m = df.box_id.eq(r["box_id"]) & df.owner.eq(own)
            df.loc[m, "game_id"] = gid
            df.loc[m, "team"] = df.loc[m, "team_label"].map(lab2).fillna("")
    games["source"] = games.get("source", pd.Series(index=games.index, dtype=object)).fillna("ncaa.com match")
    games["goals_match"] = games.goals_match.astype(bool)
    return games, P, GK


def build():
    CLEAN.mkdir(parents=True, exist_ok=True)
    jobs = [(t.name, int(s.name), f) for t in sorted(RAW.iterdir()) if t.is_dir() for s in sorted(t.iterdir())
            if s.is_dir() and s.name.isdigit() for f in sorted((s / "box").glob("*.html.gz"))]
    print(len(jobs), "school box scores", flush=True)
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(parse_one, jobs, chunksize=40))
    errs = [r for r in res if "err" in r]
    res = [r for r in res if "err" not in r]
    # some sites serve the current season for an old /stats/{year} URL: keep a box score only under the season its
    # date belongs to (the copy filed under the wrong year is dropped, and logged)
    good = []
    for r in res:
        d = parse_date(r["box"]["meta"].get("date", ""))
        if pd.notna(d) and d.year != r["season"]:
            errs.append(dict(err=f"season mismatch: dated {d.date()}, filed under {r['season']}", team=r["team"],
                             season=r["season"], file=r["file"]))
            continue
        good.append(r)
    res = good

    # ---- match each school box score to its ncaa.com game: same date (+-1 day), owner school plays in it
    G = pd.read_parquet(LAKE / "games.parquet")
    G = G[G.game_id >= 0]               # ncaa.com games only: negative ids are school-only games a previous build added
    G["date"] = pd.to_datetime(G.date).dt.normalize()
    by_team = {}
    for r in G.itertuples():
        by_team.setdefault(r.home, []).append(r)
        by_team.setdefault(r.away, []).append(r)
    games, P, GK, TP, unmatched = [], [], [], [], []
    for r in res:
        b, own = r["box"], r["team"]
        d = parse_date(b["meta"].get("date", ""))
        cands = [g for g in by_team.get(own, []) if pd.notna(d) and abs((g.date - d).days) <= 1]
        teams_lab = sorted({p["team"] for p in b["players"]} | {g["team"] for g in b["goalies"]})
        # goals per side label from player lines, to orient labels to home/away
        gl = {}
        for p in b["players"]:
            gl[p["team"]] = gl.get(p["team"], 0) + p["g"]
        gm = None
        if not cands and pd.notna(d) and len(gl) == 2:     # site dated it differently: same score within a week
            sc = sorted(gl.values())
            cands = [g for g in by_team.get(own, []) if abs((g.date - d).days) <= 7 and sorted([g.hg, g.ag]) == sc]
        if len(cands) == 1:
            gm = cands[0]
        elif len(cands) > 1:        # doubleheader / tournament: pick by score
            sc = sorted(gl.values())
            gm = next((g for g in cands if sorted([g.hg, g.ag]) == sc), cands[0])
        rec = dict(box_id=r["box_id"], owner=own, season=r["season"], date=d, title=b["meta"].get("title", ""),
                   n_players=len(b["players"]), n_goalies=len(b["goalies"]), n_starters=sum(p["starter"] for p in b["players"]),
                   labels="|".join(teams_lab), game_id=gm.game_id if gm is not None else np.nan,
                   home=gm.home if gm is not None else "", away=gm.away if gm is not None else "",
                   hg=gm.hg if gm is not None else np.nan, ag=gm.ag if gm is not None else np.nan)
        # label -> team slug: owner's label is the one whose goals equal the owner's score (else name similarity)
        lab2 = {}
        if gm is not None:
            own_score = gm.hg if gm.home == own else gm.ag
            opp = gm.away if gm.home == own else gm.home
            opp_score = gm.ag if gm.home == own else gm.hg
            labs = list(gl)
            if len(labs) == 2:
                a_, b_ = labs
                if gl[a_] == own_score and gl[b_] == opp_score and own_score != opp_score:
                    lab2 = {a_: own, b_: opp}
                elif gl[b_] == own_score and gl[a_] == opp_score and own_score != opp_score:
                    lab2 = {b_: own, a_: opp}
                else:      # tie in goals or mismatch: owner label = the one sharing the most characters with the slug
                    sim = lambda lab, slug: len(set(nkey(lab).replace(" ", "")) & set(slug.replace("-", "")))
                    if sim(a_, own) - sim(a_, opp) >= sim(b_, own) - sim(b_, opp):
                        lab2 = {a_: own, b_: opp}
                    else:
                        lab2 = {b_: own, a_: opp}
            rec["goals_match"] = sorted(gl.values()) == sorted([gm.hg, gm.ag])
        else:
            rec["goals_match"] = False
            unmatched.append(rec)
        games.append(rec)
        # goalie table labels can differ from player-table labels ("UVM" vs "Vermont"): map by order / similarity
        glabs = list(dict.fromkeys(g["team"] for g in b["goalies"]))
        plabs = list(dict.fromkeys(p["team"] for p in b["players"]))
        gmap = {}
        if lab2 and len(glabs) == 2 and len(plabs) == 2:
            gmap = {glabs[0]: lab2.get(plabs[0], ""), glabs[1]: lab2.get(plabs[1], "")}
        for p in b["players"]:
            P.append(dict(box_id=r["box_id"], owner=own, season=r["season"], game_id=rec["game_id"], date=d,
                          team=lab2.get(p["team"], ""), team_label=p["team"], name=p["name"], nkey=nkey(p["name"]),
                          num=p["num"], rid=p.get("rid", ""), starter=p["starter"], start_pos=norm_pos(p["pos"]),
                          g=p["g"], a=p["a"], sh=p["sh"], sog=p["sog"], gb=p["gb"], to=p["to"], ct=p["ct"],
                          fow=p["fow"], foa=p["foa"], pen=p["pen"]))
        for g in b["goalies"]:
            GK.append(dict(box_id=r["box_id"], owner=own, season=r["season"], game_id=rec["game_id"], date=d,
                           team=gmap.get(g["team"], lab2.get(g["team"], "")), team_label=g["team"], name=g["name"],
                           nkey=nkey(g["name"]), num=g["num"], rid=g.get("rid", ""), sec=g["sec"], ga=g["ga"], sv=g["sv"],
                           dec=g["dec"]))
        for t in b["team_periods"]:
            TP.append(dict(box_id=r["box_id"], owner=own, season=r["season"], game_id=rec["game_id"], stat=t["stat"],
                           team_label=t["team"], periods="|".join(t["periods"]), total=t["total"]))
    games = pd.DataFrame(games)
    P, GK, TP = pd.DataFrame(P), pd.DataFrame(GK), pd.DataFrame(TP)
    games, P, GK = add_school_only_games(games, P, GK, res)
    # team-period rows: carry the final game id; drop women's box scores that slip in on shared sites
    gid = dict(zip(zip(games.box_id, games.owner), games.game_id))
    TP["game_id"] = [gid.get((b, o), "") for b, o in zip(TP.box_id, TP.owner)]
    womens = set(TP[TP.stat.str.contains("Draw Control", case=False)].set_index(["box_id", "owner"]).index)
    if womens:
        keep = lambda df: df[[k not in womens for k in zip(df.box_id, df.owner)]].reset_index(drop=True)
        games, P, GK, TP = keep(games), keep(P), keep(GK), keep(TP)
    TP["stat"] = TP.stat.str.replace("Shots on Goal", "Shots On Goal")

    # ---- rosters and season stats
    R, S = [], []
    for t in sorted(RAW.iterdir()):
        for s in sorted(x for x in t.iterdir() if x.is_dir() and x.name.isdigit()):
            rf, sf = s / "roster.html.gz", s / "stats.html.gz"
            if sf.exists():
                ttl = re.search(r"<title>[^<]*?(\d{4})(?:-(\d{2}))?\s", _read(sf))
                if ttl:
                    y = int(ttl.group(1)) + (1 if ttl.group(2) else 0)      # "2025-26" -> 2026
                    if y != int(s.name):
                        errs.append(dict(err=f"stats page is season {y}, filed under {s.name}", team=t.name,
                                         season=int(s.name), file=str(sf)))
                        continue
            if rf.exists():
                try:
                    for x in PS.parse_roster(_read(rf)):
                        R.append(dict(team=t.name, season=int(s.name), **x, pos_norm=norm_pos(x["pos"]), nkey=nkey(x["name"])))
                except Exception as e:  # noqa: BLE001
                    errs.append(dict(err=str(e), team=t.name, season=int(s.name), file=str(rf)))
            if sf.exists():
                try:
                    for x in PS.parse_stats(_read(sf)):
                        raw = x.pop("raw")
                        S.append(dict(team=t.name, season=int(s.name), **x, nkey=nkey(x["name"]), raw=json.dumps(raw)))
                except Exception as e:  # noqa: BLE001
                    errs.append(dict(err=str(e), team=t.name, season=int(s.name), file=str(sf)))
    R, S = pd.DataFrame(R), pd.DataFrame(S)

    # ---- manifest
    man = ROOT / "archive" / "manifest_school.jsonl"
    M = pd.read_json(man, lines=True) if man.exists() else pd.DataFrame()
    if len(M):
        M = M.sort_values("fetched_at").drop_duplicates("url", keep="last")

    for name, df in [("sb_games", games), ("sb_player_games", P), ("sb_goalie_games", GK), ("sb_team_periods", TP),
                     ("sb_rosters", R), ("sb_season_stats", S), ("manifest", M), ("parse_log", pd.DataFrame(errs))]:
        df.to_parquet(CLEAN / f"{name}.parquet", index=False)
        print(f"{name:16s} {len(df):>8,}", flush=True)
    m = games.game_id.ne("")
    print(f"matched to ncaa.com games: {m.mean():.1%}; goals agree: {games[m].goals_match.mean():.1%}; "
          f"distinct games: {games[m].game_id.nunique():,}")


if __name__ == "__main__":
    build()
