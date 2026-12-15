"""Build the data lake (data/lake/*.parquet) from the raw ncaa.com json.

Tables
  games          one row per D1 men's game 2013+ (scores, OT, postseason, neutral, conferences)
  team_games     one row per team-game (2022+ also shots, SOG, GB, TO, CT, faceoffs, clears, EMO, saves)
  player_games   one row per player-game 2022+ (field players and goalies; faceoffs parsed from play-by-play)
  players        one row per player key (name, latest team, position, seasons)
  teams          one row per team slug (name, short, 6-char code, colour, conference by season)

Player key: ncaa.com has no player ids, so a player is "<team-slug>:<normalised full name>" for his first team;
transfers are linked when a normalised name is on exactly one team in season s and one other team in s+1, and he
has no games for the old team in s+1.

    python -m ncaa.lake
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd

from .paths import FIRST_BOX_SEASON, FIRST_SCORE_SEASON, LAKE, RAW

POS_MAP = {"a": "A", "attack": "A", "attacker": "A", "m": "M", "midfield": "M", "midfielder": "M", "mf": "M",
           "d": "D", "defense": "D", "defender": "D", "defenseman": "D", "lsm": "LSM", "ssdm": "SSDM",
           "fo": "FO", "faceoff": "FO", "fogo": "FO", "g": "G", "gk": "G", "goalie": "G", "goalkeeper": "G"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " ").replace(".", " ").replace("'", ""))
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def nice(first: str, last: str) -> str:
    f, l = str(first or "").strip(), str(last or "").strip()
    fix = lambda x: x.title() if x.isupper() or x.islower() else x
    return " ".join(p for p in [fix(f), fix(l)] if p)


def _i(x) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


# ------------------------------------------------------------------------------------------------ scoreboards
def load_games() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, teams = [], {}
    for f in sorted((RAW / "scoreboard").glob("*.json")):
        day = pd.Timestamp(f.stem)
        for g in json.loads(f.read_text(encoding="utf-8")):
            g = g["game"]
            gid = int(g["url"].split("/")[-1])
            h, a = g["home"], g["away"]
            for t in (h, a):
                n = t["names"]
                conf = (t.get("conferences") or [{}])[0]
                teams[(n["seo"], day.year)] = dict(team=n["seo"], season=day.year, short=n["short"], code=n["char6"],
                                                   full=n.get("full") or n["short"],
                                                   conf=conf.get("conferenceName") or conf.get("conferenceSeo", ""),
                                                   conf_seo=conf.get("conferenceSeo", ""))
            rnd = g.get("bracketRound")
            champ = g.get("championshipId")
            bid = _i(g.get("bracketId"))
            rows.append(dict(game_id=gid, season=day.year, date=day, home=h["names"]["seo"], away=a["names"]["seo"],
                             hg=_i(h["score"]) if h["score"] != "" else np.nan,
                             ag=_i(a["score"]) if a["score"] != "" else np.nan, state=g.get("gameState", ""),
                             start_epoch=_i(g.get("startTimeEpoch")), postseason=rnd not in ("", None),
                             ncaa_round=_i(rnd) if rnd not in ("", None) else 0,
                             home_seed=h.get("seed", ""), away_seed=a.get("seed", ""),
                             home_rank=h.get("rank", ""), away_rank=a.get("rank", ""),
                             champ_id=_i(champ) if rnd not in ("", None) else 0, bracket_id=bid))
    G = pd.DataFrame(rows).drop_duplicates("game_id", keep="last")
    G = G[G.season >= FIRST_SCORE_SEASON]
    # The D1 scoreboard also lists another division's championship (D2/D3) in some seasons. The D1 bracket is the
    # championship with the most games that season; drop the others. Rounds are numbered back from the final
    # (bracketId hundreds digit) so 5 = final, 4 = semis, 3 = quarterfinals, 2 = first round, 1 = play-in, in both
    # the 16-team (to 2021) and 18-team (2022+) formats.
    post = G[G.champ_id > 0]
    if len(post):
        d1c = post.groupby(["season", "champ_id"]).size().reset_index(name="n").sort_values("n").drop_duplicates("season", keep="last")
        keep = set(zip(d1c.season, d1c.champ_id))
        other = (G.champ_id > 0) & ~pd.Series([(s, c) in keep for s, c in zip(G.season, G.champ_id)], index=G.index)
        G = G[~other].copy()
        top = G[G.champ_id > 0].groupby("season").bracket_id.max() // 100
        dig = G.bracket_id // 100
        G["ncaa_round"] = np.where(G.champ_id > 0, 5 - (G.season.map(top) - dig), 0).astype(int)
    G = G.drop(columns=["champ_id", "bracket_id"])
    # NCAA tournament: first round on campus (seeded team hosts), quarterfinals onward at neutral sites
    G["neutral"] = G.ncaa_round >= 3
    G["conf_game"] = False
    T = pd.DataFrame(teams.values())
    cs = T.set_index(["team", "season"]).conf_seo
    hc = cs.reindex(list(zip(G.home, G.season))).to_numpy()
    ac = cs.reindex(list(zip(G.away, G.season))).to_numpy()
    G["conf_game"] = (hc == ac) & (pd.Series(hc).fillna("") != "").to_numpy()
    return G.sort_values(["date", "game_id"]).reset_index(drop=True), T


# ------------------------------------------------------------------------------------------------ play-by-play
FO_RE = re.compile(r"^Faceoff (.+?) vs (.+?) won by ([^,.(]+?)\s*(?:[,.(]|$)")
SHOT_RE = re.compile(r"^Shot by (\S+) (.+?)(?:,| )(WIDE|HIGH|SAVE|BLOCKED|HIT POST|HIT CROSSBAR|POST)", re.I)
GOAL_RE = re.compile(r"^GOAL by (\S+) (.+?)(?: \(|, Assist|, goal number|\.$)")
EMO_RE = re.compile(r"\b(EMO|man-up|extra-man) goal|\(EMO\)|\(MAN-UP\)", re.I)


def _name_keys(name: str) -> set[str]:
    """'Baldwin, Colby' / 'Colby Baldwin' -> {'colby baldwin'} plus surname for fallback."""
    name = name.strip().rstrip(".")
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
        name = f"{first} {last}"
    return {norm(name)}


def parse_pbp(d: dict, team_by_id: dict, rosters: dict) -> dict:
    """Per game: faceoffs per player (won/taken), clears per team, periods played, EMO goals per team.
    rosters = {team_slug: {norm full name: pid}}."""
    out = dict(fo=defaultdict(lambda: [0, 0]), clears=defaultdict(lambda: [0, 0]), periods=0,
               team_fo=defaultdict(lambda: [0, 0]), emo=defaultdict(int), goals=[], box={}, gk=defaultdict(int))
    if not d or not d.get("periods"):
        return out
    out["periods"] = max(p.get("periodNumber", 0) or 0 for p in d["periods"])
    # name -> (team, pid) lookup over both teams; surname fallback when unique
    full, sur = {}, defaultdict(list)
    for t, ro in rosters.items():
        for nm, pid in ro.items():
            full[nm] = (t, pid)
            sur[nm.split()[-1] if nm else ""].append((t, pid))

    def who(name):
        k = next(iter(_name_keys(name)))
        if k in full:
            return full[k]
        s = sur.get(k.split()[-1] if k else "", [])
        return s[0] if len(s) == 1 else None

    seen = set()
    box = defaultdict(lambda: defaultdict(int))      # player index -> stat -> count (pbp reconstruction)

    def add(name, stat, n=1):
        x = who(name) if name else None
        if x:
            box[x[1]][stat] += n
    for p in d["periods"]:
        for e in p.get("playbyplayStats", []):
            tm = team_by_id.get(str(e.get("teamId")))
            for pl in e.get("plays", []):
                t = pl.get("playText") or ""
                k = (p.get("periodNumber"), pl.get("clock") or e.get("clock"), t)
                if k in seen:
                    continue
                seen.add(k)
                _pbp_stats(t, add)
                mg = re.match(r"^(.+?) at goalie for ", t)
                if mg:
                    x = who(mg.group(1))
                    if x:
                        out["gk"][x[1]] += 5
                ms = re.search(r"SAVE ([^.{]+?)\s*(?:\{|\.|$)", t)
                if ms:
                    x = who(ms.group(1))
                    if x:
                        out["gk"][x[1]] += 1
                if t.startswith("Faceoff"):
                    m = FO_RE.match(t)
                    if not m:
                        continue
                    a, b = who(m.group(1)), who(m.group(2))
                    win_team = tm
                    if a and b and a[0] != b[0]:
                        if win_team not in (a[0], b[0]):
                            continue
                        w, l = (a, b) if a[0] == win_team else (b, a)
                        out["fo"][w[1]][0] += 1; out["fo"][w[1]][1] += 1
                        out["fo"][l[1]][1] += 1
                    elif a or b:
                        x = a or b
                        out["fo"][x[1]][1] += 1
                        out["fo"][x[1]][0] += x[0] == win_team
                    if win_team:
                        for tt in team_by_id.values():
                            out["team_fo"][tt][1] += 1
                        out["team_fo"][win_team][0] += 1
                elif t.startswith("Clear attempt") and tm:
                    out["clears"][tm][1] += 1
                    out["clears"][tm][0] += " good" in t
                elif t.startswith("GOAL") and tm:
                    if EMO_RE.search(t):
                        out["emo"][tm] += 1
                    m = GOAL_RE.match(t)
                    am = re.search(r"Assist by ([^,(]+?)(?:,|\.|$| goal number)", t)
                    sc, asst = (m.group(2).strip() if m else ""), (am.group(1).strip() if am else "")
                    out["goals"].append(dict(period=p.get("periodNumber"), clock=pl.get("clock") or e.get("clock"), team=tm,
                                             scorer=(who(sc) or (None, None))[1], scorer_name=sc,
                                             assist=(who(asst) or (None, None))[1] if asst else None, assist_name=asst,
                                             hs=pl.get("homeScore"), vs=pl.get("visitorScore"),
                                             emo=bool(EMO_RE.search(t)), text=t[:200]))
    out["box"] = box
    return out


SHOT2 = re.compile(r"^Shot by \S+ (.+?)(?:,? (WIDE|HIGH|BLOCKED|HIT POST|HIT CROSSBAR|POST|LOW)|, SAVE (.+?))?(?: \{.*\})?\.?$")
GB2 = re.compile(r"Ground ball pickup by \S+ ([^.\[]+?)\.?(?:$|\s*\[)")
TO2 = re.compile(r"^Turnover by \S+ (.+?)(?: \(caused by (.+?)\))?\.?$")


def _pbp_stats(t: str, add):
    """Player stats implied by one play-by-play line (used when the box score's stat columns are empty)."""
    if t.startswith("GOAL by"):
        m = GOAL_RE.match(t)
        if m:
            add(m.group(2).strip(), "g"); add(m.group(2).strip(), "sh"); add(m.group(2).strip(), "sog")
        am = re.search(r"Assist by ([^,(]+?)(?:,|\.|$| goal number)", t)
        if am:
            add(am.group(1).strip(), "a")
    elif t.startswith("Shot by"):
        m = SHOT2.match(t)
        if m:
            add(m.group(1).strip(), "sh")
            if m.group(3) or (m.group(2) or "").upper() in ("HIT POST", "HIT CROSSBAR", "POST"):
                pass
            if m.group(3):
                add(m.group(1).strip(), "sog")
                add(m.group(3).strip(), "sv")
    elif t.startswith("Turnover by"):
        m = TO2.match(t)
        if m:
            add(m.group(1).strip(), "to")
            if m.group(2):
                add(m.group(2).strip(), "ct")
    elif t.startswith("Ground ball pickup"):
        m = GB2.search(t)
        if m:
            add(m.group(1).strip(), "gb")
    elif t.startswith("Faceoff") and "Ground ball pickup" in t:
        m = GB2.search(t)
        if m:
            add(m.group(1).strip(), "gb")
    elif t.startswith("Penalty on"):
        m = re.match(r"^Penalty on \S+ (.+?) \(", t)
        if m:
            add(m.group(1).strip(), "pen")


# ------------------------------------------------------------------------------------------------ box scores
def box_rows(gid: int, b: dict, season: int):
    """Player rows + team rows from one boxscore json (player key assigned later)."""
    teams = {str(t["teamId"]): t["seoname"] for t in b.get("teams", [])}
    P, T = [], []
    for tb in b.get("teamBoxscore", []):
        team = teams.get(str(tb["teamId"]))
        for p in tb.get("playerStats", []):
            gl = p.get("goalie") or {}
            pen = p.get("penalties") or {}
            gt = p.get("goalTypes") or {}
            name = nice(p.get("firstName"), p.get("lastName"))
            if not name or name.lower() in ("team", "totals"):
                continue
            gsec = _i(gl.get("minutesPlayed")) if gl else 0
            P.append(dict(game_id=gid, season=season, team=team, name=name, nkey=norm(name), num=p.get("number"),
                          pos_raw=POS_MAP.get(str(p.get("position") or "").strip().lower(), ""),
                          starter=bool(p.get("starter")), played=bool(p.get("participated")),
                          g=_i(p["goals"]), a=_i(p["assists"]), sh=_i(p["shots"]), sog=_i(p["shotsOnGoal"]),
                          gb=_i(p["groundBalls"]), to=_i(p["turnovers"]), ct=_i(p["causedTurnovers"]),
                          pen=_i(pen.get("count")), emo_g=_i(gt.get("powerplayGoals")),
                          g_sec=gsec, sv=_i(gl.get("saves")) if gl else 0, ga=_i(gl.get("goalsAllowed")) if gl else 0,
                          g_start=_i(gl.get("gamesStarted")) if gl else 0))
        ts = tb.get("teamStats") or {}
        pp = ts.get("powerPlay") or {}
        pen = ts.get("penalties") or {}
        T.append(dict(game_id=gid, team=team, emo_g=_i(pp.get("goals")), emo_att=_i(pp.get("opportunities")),
                      pen=_i(pen.get("count")), pim_sec=_i(pen.get("minutes")) * 60 if pen else 0))
    return P, T, teams


def build_players(pg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign player keys (team:name, linked across transfers) and positions."""
    pg = pg.copy()
    # exact repeats (a line listed twice in one box score)
    stat_cols = [c for c in ["g", "a", "sh", "sog", "gb", "to", "ct", "fow", "foa", "g_sec", "sv", "ga"] if c in pg]
    pg = pg.drop_duplicates(["game_id", "team", "nkey", "num"] + stat_cols)
    # two different players with the same name on one team: the second one (by jersey) keys as "name #num"
    dup = pg.duplicated(["game_id", "team", "nkey"], keep=False)
    if dup.any():
        first_num = pg[dup].groupby(["team", "season", "nkey"]).num.agg(lambda s: sorted(map(str, s))[0])
        fn = [first_num.get((t, se, n)) for t, se, n in zip(pg.team, pg.season, pg.nkey)]
        same_nm = pd.Series([(t, se, n) in first_num.index for t, se, n in zip(pg.team, pg.season, pg.nkey)], index=pg.index)
        other = same_nm & (pg.num.astype(str) != pd.Series(fn, index=pg.index).astype(str))
        pg.loc[other, "nkey"] = pg.loc[other, "nkey"] + " #" + pg.loc[other, "num"].astype(str)
        pg = pg.drop_duplicates(["game_id", "team", "nkey"])
    pg["pid"] = pg.team + ":" + pg.nkey
    # transfers: unique name on one team in s and one different team in s+1, absent from old team in s+1
    seas = pg.groupby(["nkey", "season"]).team.unique()
    alias = {}
    for (nk, s), tms in seas.items():
        if len(tms) != 1 or (nk, s + 1) not in seas.index:
            continue
        nxt = seas[(nk, s + 1)]
        # a transfer: one team in s, one different team in s+1, and the old team does not still have the name in s+1
        if len(nxt) == 1 and nxt[0] != tms[0] and tms[0] not in nxt:
            alias[f"{nxt[0]}:{nk}"] = alias.get(f"{tms[0]}:{nk}", f"{tms[0]}:{nk}")
    # resolve chains in season order
    for _ in range(4):
        alias = {k: alias.get(v, v) for k, v in alias.items()}
    orig = pg.pid.copy()
    pg["pid"] = pg.pid.map(lambda x: alias.get(x, x))
    # a pid can never play for both teams in one game: undo the alias for any key that causes that
    clash = pg[pg.duplicated(["game_id", "pid"], keep=False)]
    if len(clash):
        bad = set(orig[clash.index]) & set(alias)
        pg.loc[orig.isin(bad), "pid"] = orig[orig.isin(bad)]
    # positions per player-season: explicit box position if any, else inferred from stats
    ps = pg[pg.played].groupby(["pid", "season"]).agg(gp=("game_id", "nunique"), g=("g", "sum"), a=("a", "sum"),
                                                       sh=("sh", "sum"), gb=("gb", "sum"), ct=("ct", "sum"),
                                                       fow=("fow", "sum"), foa=("foa", "sum"), g_sec=("g_sec", "sum"))
    raw = pg[pg.pos_raw != ""].groupby(["pid", "season"]).pos_raw.agg(lambda s: s.value_counts().index[0])
    ps["pos_raw"] = raw.reindex(ps.index)
    gp = ps.gp.clip(lower=1)
    inf = np.select([ps.g_sec / gp > 900, ps.foa / gp >= 5, (ps.sh / gp < 0.6) & ((ps.gb + ps.ct) / gp >= 0.8),
                     (ps.a / gp >= 0.55) | ((ps.sh / gp >= 2.2) & (ps.gb / gp < 1.6))],
                    ["G", "FO", "D", "A"], "M")
    ps["pos_inf"] = inf
    # starting position (school box scores) and the school roster's listed position for that season
    if "start_pos" in pg:
        stp = pg[pg.start_pos.fillna("") != ""].groupby(["pid", "season"]).start_pos.agg(lambda s: s.value_counts().index[0])
        ps["pos_start"] = stp.reindex(ps.index)
    else:
        ps["pos_start"] = np.nan
    try:
        from . import history as H
        ro = H.rosters() if H.available() else pd.DataFrame()
    except Exception:  # noqa: BLE001
        ro = pd.DataFrame()
    if len(ro):
        ro = ro[ro.pos_norm.fillna("") != ""].drop_duplicates(["team", "season", "nkey"])
        lst = dict(zip(zip(ro.team + ":" + ro.nkey, ro.season), ro.pos_norm))
        # pid may be an alias of an earlier-team key; look up by (team of that season, name)
        ts_ = pg.drop_duplicates(["pid", "season"]).set_index(["pid", "season"])
        ps["pos_list"] = [lst.get((f"{ts_.team.get((p_, s_), '')}:{ts_.nkey.get((p_, s_), '')}", s_)) for p_, s_ in ps.index]
    else:
        ps["pos_list"] = np.nan
    # evidence order: listed roster position > starting position > box position > inferred from stats
    ps["pos"] = ps.pos_inf
    for c in ("pos_raw", "pos_start", "pos_list"):
        ok = ps[c].notna() & (ps[c].astype(str) != "")
        ps.loc[ok, "pos"] = ps.loc[ok, c]
    # a goalie / faceoff role in the stats beats a stale listed position
    ps.loc[ps.pos_inf.isin(["G", "FO"]), "pos"] = ps.pos_inf
    pg = pg.merge(ps.pos.rename("pos").reset_index(), on=["pid", "season"], how="left")
    pg["pos"] = pg.pos.fillna("M")
    last = pg.sort_values(["season", "game_id"]).groupby("pid").last()
    players = pd.DataFrame(dict(pid=last.index, name=last.name.to_numpy(), team=last.team.to_numpy(),
                                pos=last.pos.to_numpy(), num=last.num.to_numpy(), last_season=last.season.to_numpy()))
    first = pg.groupby("pid").season.min()
    players["first_season"] = first.reindex(players.pid).to_numpy()
    players["seasons"] = pg.groupby("pid").season.nunique().reindex(players.pid).to_numpy()
    return pg, players


def d1_flags(fin: pd.DataFrame) -> pd.DataFrame:
    """Which teams are Division I each season. The D1 scoreboard also lists games against D2/D3 opponents.
    Core = 8+ games on the D1 scoreboard; D1 = 5+ games against core teams. Short or thinly covered seasons
    (2020 stopped in March; 2013-16 coverage is partial) also accept a team that is D1 the season before or after."""
    c = pd.concat([fin[["season", "home", "away"]].rename(columns={"home": "t", "away": "o"}),
                   fin[["season", "away", "home"]].rename(columns={"away": "t", "home": "o"})])
    n = c.groupby(["season", "t"]).size()
    core = set(n[n >= 8].index)
    c["core_opp"] = [(s, o) in core for s, o in zip(c.season, c.o)]
    vs = c.groupby(["season", "t"]).core_opp.sum()
    d1 = set(vs[vs >= 5].index)
    seasons = sorted(fin.season.unique())
    per = {s: {t for (ss, t) in d1 if ss == s} for s in seasons}
    full = [s for s in seasons if len(per[s]) >= 60]
    for s in seasons:
        if len(per[s]) < 60:           # short/partial season: borrow membership from the nearest full seasons
            near = [x for x in full if abs(x - s) <= 2]
            near = sorted(near, key=lambda x: abs(x - s))[:2]
            pool = set().union(*(per[x] for x in near)) if near else set()
            here = set(n.loc[s].index) if s in n.index.get_level_values(0) else set()
            per[s] = per[s] | (pool & here)
    return pd.DataFrame([dict(season=s, team=t, d1=True) for s in seasons for t in per[s]])


def build():
    G, TS = load_games()
    fin = G[G.state.eq("final") & G.hg.notna()].copy()
    from . import history as H
    HIST = H.available()
    if HIST:
        so = H.school_only_games()
        if len(so):
            so = so[~so.game_id.isin(fin.game_id)]
            # conference flag for the added games
            cs = TS.set_index(["team", "season"]).conf_seo
            hc = cs.reindex(list(zip(so.home, so.season))).to_numpy()
            ac = cs.reindex(list(zip(so.away, so.season))).to_numpy()
            so["conf_game"] = (hc == ac) & (pd.Series(hc).fillna("") != "").to_numpy()
            fin = pd.concat([fin, so.drop(columns=["game_key"])], ignore_index=True).sort_values(["date", "game_id"])
            print(f"history: {len(so)} games added that ncaa.com does not list")
    P, TT, CL, GL = [], [], [], []
    per = {}
    for r in fin[fin.season >= FIRST_BOX_SEASON].itertuples():
        bf = RAW / "boxscore" / f"{r.game_id}.json"
        if not bf.exists():
            continue
        b = json.loads(bf.read_text(encoding="utf-8"))
        if not b or not b.get("teamBoxscore"):
            continue
        p, t, teams = box_rows(r.game_id, b, r.season)
        # goalie time: 2023-24 box scores give minutesPlayed in MINUTES ("60"), later ones in SECONDS ("3600").
        # A team's goalies must cover ~60+ minutes, so a team total <= 100 means minutes.
        for tm_ in set(x["team"] for x in p):
            tot = sum(x["g_sec"] for x in p if x["team"] == tm_)
            if 0 < tot <= 100:
                for x in p:
                    if x["team"] == tm_:
                        x["g_sec"] *= 60
        # faceoffs/clears from the play-by-play, matched to box-score names
        pf = RAW / "play-by-play" / f"{r.game_id}.json"
        d = json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else {}
        ros = defaultdict(dict)
        for i, x in enumerate(p):
            ros[x["team"]][x["nkey"]] = i
        pb = parse_pbp(d, teams, ros)
        empty = sum(x["g"] for x in p) == 0 and r.hg + r.ag > 0
        if empty and not pb["box"]:
            continue                    # empty box score and no play-by-play: scores only
        for i, x in enumerate(p):
            w, a = pb["fo"].get(i, [0, 0])
            x["fow"], x["foa"] = w, a
            x["src"] = "pbp" if empty else "box"
            if empty:
                b = pb["box"].get(i, {})
                for st_ in ["g", "a", "sh", "sog", "gb", "to", "ct", "pen", "sv"]:
                    x[st_] = int(b.get(st_, 0))
                x["played"] = x["played"] or bool(sum(b.values()) or a)
        for tm_ in set(x["team"] for x in p):
            if not any(x["team"] == tm_ and x["g_sec"] > 0 for x in p):
                cand = sorted([i for i, x in enumerate(p) if x["team"] == tm_ and pb["gk"].get(i)], key=lambda i: -pb["gk"][i])
                if cand:
                    gx = p[cand[0]]
                    gx["g_sec"], gx["g_start"], gx["played"] = 3600, 1, True
                    gx["ga"] = int(r.ag if tm_ == r.home else r.hg)
                    for i in cand[1:]:
                        if pb["gk"][i] >= 3:     # a backup who also made saves: give him a token stint
                            p[i]["g_sec"] = max(p[i]["g_sec"], 1)
        if empty:
            # goalie: whoever "at goalie" / made saves; goals allowed = opponent goals while he played (starter gets all)
            for tm_ in set(x["team"] for x in p):
                gk = [x for x in p if x["team"] == tm_ and (x["sv"] > 0 or x["pos_raw"] == "G")]
                gk = sorted(gk, key=lambda x: -x["sv"])
                opp_goals = r.ag if tm_ == r.home else r.hg
                if gk:
                    gk[0]["g_sec"] = 3600
                    gk[0]["ga"] = int(opp_goals)
                    gk[0]["g_start"] = 1
                    gk[0]["played"] = True
                    for o in gk[1:]:
                        if o["sv"] > 0:
                            o["g_sec"] = 1
            # team stats rows were zero too: rebuild EMO from pbp
            for x in t:
                x["emo_g"] = pb["emo"].get(x["team"], 0)
        for x in t:
            cw, ca = pb["clears"].get(x["team"], [0, 0])
            fw, fa = pb["team_fo"].get(x["team"], [0, 0])
            x.update(clr=cw, clr_att=ca, fow=fw, foa=fa, emo_g_pbp=pb["emo"].get(x["team"], 0))
        per[r.game_id] = pb["periods"]
        for k, gl in enumerate(pb["goals"]):
            sc = p[gl["scorer"]] if isinstance(gl["scorer"], int) else None
            asn = p[gl["assist"]] if isinstance(gl["assist"], int) else None
            GL.append(dict(game_id=r.game_id, seq=k, period=gl["period"], clock=gl["clock"], team=gl["team"],
                           scorer_key=f"{sc['team']}:{sc['nkey']}" if sc else None, scorer_name=sc["name"] if sc else gl["scorer_name"],
                           assist_key=f"{asn['team']}:{asn['nkey']}" if asn else None,
                           assist_name=asn["name"] if asn else gl["assist_name"], emo=gl["emo"], hs=gl["hs"], vs=gl["vs"]))
        P += p
        TT += t
    pg = pd.DataFrame(P)
    pg = pg.merge(fin[["game_id", "date"]], on="game_id", how="left")
    # saves: the box score's own saves column under-reports (8.4/team-game vs 12.0 = opponent SOG - goals), so a
    # goalie's saves = his share (by minutes) of opponent shots on goal minus the goals he allowed.
    fp = pg[pg.g_sec == 0].groupby(["game_id", "team"]).sog.sum()
    teams_of = pg.groupby("game_id").team.unique()
    opp_sog = {}
    for gid_, ts in teams_of.items():
        if len(ts) == 2:
            opp_sog[(gid_, ts[0])] = fp.get((gid_, ts[1]), np.nan)
            opp_sog[(gid_, ts[1])] = fp.get((gid_, ts[0]), np.nan)
    gk = pg.g_sec > 0
    sec_tot = pg[gk].groupby(["game_id", "team"]).g_sec.transform("sum")
    # share of the game in net. Divide by at least 60 minutes: when a backup is missing from the box score, the
    # listed goalie must not be credited with saves on shots he never faced.
    share = pg.loc[gk, "g_sec"] / sec_tot.clip(lower=3600)
    osog = pd.Series([opp_sog.get(k, np.nan) for k in zip(pg.loc[gk, "game_id"], pg.loc[gk, "team"])], index=pg.index[gk])
    pg["sv_box"] = pg.sv
    est = (osog * share - pg.loc[gk, "ga"]).round().clip(lower=0)
    pg.loc[gk, "sv"] = np.where(est.notna(), np.maximum(est, pg.loc[gk, "sv"]), pg.loc[gk, "sv"])
    pg["starter"] = pg.get("starter", False)
    if HIST:
        hp = H.player_rows()
        hp = hp[hp.game_id.isin(set(fin.game_id)) & ~hp.game_id.isin(set(pg.game_id))]   # never double a game
        if len(hp):
            pg = pd.concat([pg, hp.drop(columns=["game_key"])], ignore_index=True)
            print(f"history: {len(hp):,} player-game lines from school box scores "
                  f"({hp.season.min()}-{hp.season.max()}, {hp.game_id.nunique():,} games)")
        # starters + starting position, and exact goalie seconds, for every season (ncaa.com rows included)
        st = H.starters()
        pg = pg.drop(columns=[c for c in ("start_pos",) if c in pg]).merge(
            st.rename(columns={"starter": "starter_sb"}), on=["game_id", "team", "nkey"], how="left")
        pg["starter"] = pg.starter_sb.fillna(False).astype(bool) | (pg.src.eq("school") & pg.starter.fillna(False).astype(bool))
        pg["start_pos"] = pg.start_pos.fillna("")
        pg = pg.drop(columns=["starter_sb"])
        fo = H.faceoffs_fill()
        pg = pg.merge(fo, on=["game_id", "team", "nkey"], how="left")
        no_fo = pg.groupby(["game_id", "team"]).foa.transform("sum").fillna(0) == 0   # this team-game has no FO data
        fill = no_fo & pg.foa_sb.notna()
        pg.loc[fill, "fow"] = pg.loc[fill, "fow_sb"].astype(int)
        pg.loc[fill, "foa"] = pg.loc[fill, "foa_sb"].astype(int)
        pg = pg.drop(columns=["fow_sb", "foa_sb"])
        gs = H.goalie_seconds()
        pg = pg.merge(gs, on=["game_id", "team", "nkey"], how="left")
        fix = pg.sec.notna() & pg.src.ne("school") & (pg.sec > 0)
        pg.loc[fix, "g_sec"] = pg.loc[fix, "sec"].astype(int)      # school minutes are exact (mm:ss)
        pg = pg.drop(columns=["sec"])
    pg["starter"] = pg.starter.fillna(False).astype(bool)
    pg["start_pos"] = pg.get("start_pos", pd.Series("", index=pg.index)).fillna("")
    pg["date"] = pd.to_datetime(pg.date)
    pg["num"] = pg.num.map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).split(".")[0])
    pg, players = build_players(pg)
    key2pid = dict(zip(pg.team + ":" + pg.nkey, pg.pid))
    gl = pd.DataFrame(GL)
    if len(gl):
        gl["scorer"] = gl.scorer_key.map(key2pid)
        gl["assist"] = gl.assist_key.map(key2pid)
        gl = gl.drop(columns=["scorer_key", "assist_key"])
        gl.to_parquet(LAKE / "goals.parquet")
    fin["periods"] = fin.game_id.map(per)
    fin["ot"] = fin.periods.fillna(0) > 4
    # team-game rows (every final game; box stats where available)
    rows = []
    for side, opp, gf, ga in [("home", "away", "hg", "ag"), ("away", "home", "ag", "hg")]:
        t = fin[["game_id", "season", "date", side, opp, gf, ga, "postseason", "ncaa_round", "neutral", "conf_game", "ot"]].copy()
        t.columns = ["game_id", "season", "date", "team", "opp", "gf", "ga", "postseason", "ncaa_round", "neutral",
                     "conf_game", "ot"]
        t["home"] = (side == "home") & ~t.neutral
        rows.append(t)
    tg = pd.concat(rows, ignore_index=True)
    tg = tg.merge(d1_flags(fin), on=["season", "team"], how="left")
    tg["d1"] = tg.d1.fillna(False).astype(bool)
    od = tg[["game_id", "team", "d1"]].rename(columns={"team": "opp", "d1": "opp_d1"})
    tg = tg.merge(od, on=["game_id", "opp"], how="left")
    tg["opp_d1"] = tg.opp_d1.fillna(False).astype(bool)
    agg = pg.groupby(["game_id", "team"]).agg(sh=("sh", "sum"), sog=("sog", "sum"), gb=("gb", "sum"), to=("to", "sum"),
                                              ct=("ct", "sum"), a=("a", "sum"), sv=("sv", "sum"), g_box=("g", "sum"),
                                              n_players=("pid", "nunique"))
    tg = tg.merge(agg.reset_index(), on=["game_id", "team"], how="left")
    tt = pd.DataFrame(TT) if TT else pd.DataFrame(columns=["game_id", "team"])
    if HIST:
        ht = H.team_fill().drop(columns=["sv_team"])
        if len(ht):
            new = ht[~ht.game_id.isin(set(tt.game_id))]
            tt = pd.concat([tt, new], ignore_index=True)
            # ncaa.com games whose play-by-play lacked faceoffs / clears: fill from the school box score
            if len(tt):
                tt = tt.merge(ht.add_suffix("_sb").rename(columns={"game_id_sb": "game_id", "team_sb": "team"}),
                              on=["game_id", "team"], how="left")
                for c in ["fow", "foa", "clr", "clr_att", "emo_g", "emo_att"]:
                    if f"{c}_sb" in tt:
                        miss = tt[c].isna() | ((tt[c] == 0) & tt[f"{c}_sb"].fillna(0).gt(0) & (c in ("fow", "foa", "clr_att", "emo_att")))
                        tt.loc[miss, c] = tt.loc[miss, f"{c}_sb"]
                tt = tt.drop(columns=[c for c in tt if c.endswith("_sb")])
    if len(tt):
        tg = tg.merge(tt, on=["game_id", "team"], how="left")
    o = tg[["game_id", "team", "sh", "sog", "gb", "to", "ct", "fow", "foa", "clr", "clr_att", "emo_g", "emo_att", "sv"]].rename(
        columns=lambda c: c if c in ("game_id",) else ("opp" if c == "team" else f"o_{c}"))
    tg = tg.merge(o, on=["game_id", "opp"], how="left")
    tg["has_box"] = tg.n_players.notna()
    # QA: box goals must equal the score
    tg["box_ok"] = ~tg.has_box | (tg.g_box == tg.gf)
    srcs = pg.groupby(["game_id", "team"]).src.first() if "src" in pg else None
    if srcs is not None:
        tg["box_src"] = srcs.reindex(list(zip(tg.game_id, tg.team))).to_numpy()
    T = TS.sort_values("season").groupby("team").last().reset_index()
    LAKE.mkdir(parents=True, exist_ok=True)
    G.to_parquet(LAKE / "schedule_ncaa.parquet")
    fin.drop(columns=["state"]).to_parquet(LAKE / "games.parquet")
    tg.to_parquet(LAKE / "team_games.parquet")
    pg.drop(columns=["nkey"]).to_parquet(LAKE / "player_games.parquet")
    players.to_parquet(LAKE / "players.parquet")
    TS.to_parquet(LAKE / "team_seasons_meta.parquet")
    T.to_parquet(LAKE / "teams.parquet")
    print(f"games {len(fin)}  team-games {len(tg)} (box {tg.has_box.sum()}, goals mismatch {(~tg.box_ok).sum()})  "
          f"player-games {len(pg)}  players {len(players)}  teams {len(T)}")
    return fin, tg, pg, players


if __name__ == "__main__":
    build()
