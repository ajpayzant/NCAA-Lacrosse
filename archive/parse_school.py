"""Parse archived school (Sidearm) pages into plain records. Standard library only (html.parser).

    tables(html)          -> [{"label": str, "head": [..], "rows": [[..], ..]}]   every <table>, cells as text
    parse_box(html)       -> dict(meta, players, goalies, team_periods, scoring, pbp)
    parse_roster(html)    -> [dict(num, name, pos, cls, height, weight, hometown, school)]
    parse_stats(html)     -> [dict(...)] season cumulative player rows (gp, gs, ...)

Both Sidearm layouts are handled: the classic one (aria-label tables, "Last, First" names) and the newer one
(captioned tables, "First Last" names). Anything unparseable returns empty lists rather than raising, and
the caller records it in the parse log.
"""
from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser


VOID = {"br", "img", "input", "meta", "link", "hr", "source", "wbr", "col", "area", "base", "embed", "param", "track"}


class _T(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_tags = []
        self.cell_link = None
        self.tables, self.stack = [], []
        self.cell = None
        self.skip = 0
        self.last_heading = ""
        self._h = None

    def handle_starttag(self, tag, a):
        a = dict(a)
        if tag in ("script", "style", "svg") or (tag == "span" and a.get("aria-hidden") == "true"):
            self.skip += 1
            self._skip_tags.append(tag)
            return
        if self.skip:
            if tag not in VOID:
                self._skip_tags.append(tag)
            return
        if tag == "a" and self.cell is not None:
            m = re.search(r"/roster/[^/]+/(\d+)", a.get("href") or "")
            if m:
                self.cell_link = m.group(1)
        if tag in ("h2", "h3", "h4", "caption") and not self.stack:
            self._h = []
        if tag == "table":
            self.stack.append(dict(label=a.get("aria-label") or "", caption="", head=[], rows=[], heading=self.last_heading,
                                   _row=None, _in_head=False, _cap=None))
        elif self.stack:
            t = self.stack[-1]
            if tag == "caption":
                t["_cap"] = []
            elif tag == "thead":
                t["_in_head"] = True
            elif tag == "tr":
                t["_row"] = []
            elif tag in ("td", "th"):
                self.cell = []
                self.cell_link = None
        if tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if self.skip:
            # unwind the skipped subtree
            if self._skip_tags and self._skip_tags[-1] == tag:
                self._skip_tags.pop()
                if not self._skip_tags:
                    self.skip = 0
            return
        if tag in ("h2", "h3", "h4", "caption") and self._h is not None and not self.stack:
            self.last_heading = re.sub(r"\s+", " ", "".join(self._h)).strip()
            self._h = None
        if not self.stack:
            return
        t = self.stack[-1]
        if tag == "caption" and t["_cap"] is not None:
            t["caption"] = re.sub(r"\s+", " ", "".join(t["_cap"])).strip()
            t["_cap"] = None
        elif tag in ("td", "th") and self.cell is not None and t["_row"] is not None:
            t["_row"].append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            if self.cell_link:
                t.setdefault("_links", {})[(len(t["rows"]), len(t["_row"]) - 1)] = self.cell_link
            self.cell = None
        elif tag == "tr" and t["_row"] is not None:
            if t["_in_head"] or (not t["head"] and not t["rows"] and self._all_th):
                t["head"] = t["_row"]
            elif t["_row"]:
                t["rows"].append(t["_row"])
            t["_row"] = None
        elif tag == "thead":
            t["_in_head"] = False
        elif tag == "table":
            done = self.stack.pop()
            for k in ("_row", "_in_head", "_cap"):
                done.pop(k)
            done["links"] = done.pop("_links", {})
            self.tables.append(done)

    _all_th = False

    def handle_data(self, d):
        if self.skip:
            return
        if self._h is not None:
            self._h.append(d)
        if self.stack:
            t = self.stack[-1]
            if t["_cap"] is not None:
                t["_cap"].append(d)
            if self.cell is not None:
                self.cell.append(d)


def tables(html: str) -> list[dict]:
    p = _T()
    try:
        p.feed(html)
    except Exception:  # noqa: BLE001
        pass
    for t in p.tables:
        t["title"] = t["label"] or t["caption"] or t["heading"]
    return p.tables


# ---------------------------------------------------------------- helpers
def num(x, default=0):
    try:
        return int(str(x).strip().split("-")[0]) if str(x).strip() not in ("", "-", "--") else default
    except ValueError:
        return default


def pair(x):
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", str(x))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def mmss(x) -> int:
    m = re.match(r"\s*(\d+):(\d+)", str(x))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else 0


def name_fl(x: str) -> str:
    """'Last, First' -> 'First Last'; strips jersey/position noise."""
    x = re.sub(r"\s+", " ", unescape(str(x))).strip()
    if "," in x:
        last, first = [s.strip() for s in x.split(",", 1)]
        x = f"{first} {last}"
    return x


def _idx(head, *names):
    h = [c.strip().lower() for c in head]
    for n in names:
        if n.lower() in h:
            return h.index(n.lower())
    return None


# ---------------------------------------------------------------- box score
def parse_box(html: str) -> dict:
    T = tables(html)
    out = dict(meta={}, players=[], goalies=[], team_periods=[], scoring=[], pbp=[])
    # scoreboard: first table with team names + period columns + T/F
    for t in T:
        if t["head"] and t["rows"] and len(t["rows"]) == 2 and any(c.strip().upper() in ("T", "F", "TOTAL", "FINAL") for c in t["head"]):
            hd = t["head"]
            ti = next(i for i, c in enumerate(hd) if c.strip().upper() in ("T", "F", "TOTAL", "FINAL"))
            per = [c for c in hd[1:ti]]
            out["meta"]["teams"] = [r[0] for r in t["rows"]]
            out["meta"]["score"] = [num(r[ti]) for r in t["rows"]]
            out["meta"]["periods"] = len(per)
            out["meta"]["by_period"] = [[num(c) for c in r[1:ti]] for r in t["rows"]]
            break
    title = re.search(r"<title>(.*?)</title>", html, re.S)
    out["meta"]["title"] = re.sub(r"\s+", " ", unescape(title.group(1))).strip() if title else ""
    # the page title ("... vs Denver on 3/16/25 | Box Score") is reliable; the first date in the body is not (some
    # sites print one stale date on every box of a season), so it is only the fallback
    mt = re.search(r"\bon (\d{1,2})/(\d{1,2})/(\d{2}|\d{4})\b", out["meta"]["title"])
    m = re.search(r"(\d{1,2}/\d{1,2}/\d{4})", html)
    if mt:
        y = mt.group(3)
        out["meta"]["date"] = f"{mt.group(1)}/{mt.group(2)}/{'20' + y if len(y) == 2 else y}"
    else:
        out["meta"]["date"] = m.group(1) if m else ""
    for lab, key in [("Site", "site"), ("Stadium", "stadium"), ("Attendance", "attendance")]:
        mm = re.search(lab + r"\s*:?\s*</?[^>]*>\s*([^<]{1,80})<", html)
        if mm:
            out["meta"][key] = unescape(mm.group(1)).strip()
    for t in T:
        ttl = t["title"].lower()
        hd = t["head"]
        if not hd:
            continue
        team = re.sub(r"\s*(player|goalkeeping|individual)\s*statistics.*$", "", t["title"], flags=re.I)
        team = re.sub(r"\s*-\s*goalkeeping.*$", "", team, flags=re.I)
        team = re.sub(r"\s+\d+$", "", team).strip(" -")         # "Vermont 8" (team + score) -> "Vermont"
        links = t.get("links", {})
        if "goalkeep" in ttl or (_idx(hd, "minutes", "min") is not None and _idx(hd, "saves", "sv") is not None):
            ip, im, iga, isv = _idx(hd, "player", "name"), _idx(hd, "minutes", "min"), _idx(hd, "ga"), _idx(hd, "saves", "sv")
            idec = _idx(hd, "dec", "w/l")
            for ri, r in enumerate(t["rows"]):
                if ip is None or ip >= len(r) or r[ip].lower().startswith("total"):
                    continue
                out["goalies"].append(dict(team=team, num=r[0] if ip > 0 else "", name=name_fl(r[ip]), rid=links.get((ri, ip), ""), sec=mmss(r[im]) if im is not None else 0,
                                           ga=num(r[iga]) if iga is not None else 0, sv=num(r[isv]) if isv is not None else 0,
                                           dec=r[idec] if idec is not None and idec < len(r) else ""))
        elif _idx(hd, "sog") is not None and _idx(hd, "gb") is not None and _idx(hd, "player", "name") is not None:
            ip, ipos = _idx(hd, "player", "name"), _idx(hd, "pos")
            col = {k: _idx(hd, *v) for k, v in dict(g=["g"], a=["a"], sh=["sh"], sog=["sog"], gb=["gb"], to=["to"], ct=["ct"],
                                                      fo=["fo"], pen=["pen"]).items()}
            ino = _idx(hd, "#", "no")
            for ri, r in enumerate(t["rows"]):
                if ip >= len(r) or r[ip].lower().startswith(("total", "team")) or not r[ip]:
                    continue
                g = lambda k: r[col[k]] if col[k] is not None and col[k] < len(r) else ""
                fw, fa = pair(g("fo"))
                pos = r[ipos].strip() if ipos is not None and ipos < len(r) else ""
                out["players"].append(dict(team=team, num=r[ino] if ino is not None and ino < len(r) else "", name=name_fl(r[ip]),
                                           rid=links.get((ri, ip), ""),
                                           pos=pos if pos not in ("-", "--") else "", starter=pos not in ("", "-", "--"),
                                           g=num(g("g")), a=num(g("a")), sh=num(g("sh")), sog=num(g("sog")), gb=num(g("gb")),
                                           to=num(g("to")), ct=num(g("ct")), fow=fw, foa=fa, pen=g("pen")))
        elif hd and hd[0].strip() in ("", "-") and len(hd) >= 5 and any(c.strip().lower() == "totals" for c in hd):
            # team statistics by period: rows alternate "Stat | team | p1..pn | total"
            stat = None
            for r in t["rows"]:
                if len(r) == 1 or (len(r) >= 1 and r[0] and all(c == "" for c in r[1:])):
                    stat = r[0]
                    continue
                cells = r
                if stat and cells:
                    out["team_periods"].append(dict(stat=stat, team=cells[0], periods=cells[1:-1], total=cells[-1]))
        elif "scoring" in ttl and _idx(hd, "time") is not None:
            for r in t["rows"]:
                out["scoring"].append(dict(zip([h.lower() for h in hd], r)))
        elif "play" in ttl and ("by" in ttl or "plays" in ttl):
            for r in t["rows"]:
                out["pbp"].append(dict(period=t["title"], cells=r))
    # team statistics (classic layout puts "Shots | Duke | 20 | ..." rows in one table without per-stat headers)
    if not out["team_periods"]:
        for t in T:
            rows = t["rows"]
            if rows and any(r and r[0] in ("Shots", "Ground Balls", "Clears", "Face Offs", "Faceoffs") for r in rows):
                stat = None
                for r in rows:
                    if r and r[0] and len([c for c in r if c]) == 1:
                        stat = r[0]
                    elif stat and len(r) >= 3:
                        out["team_periods"].append(dict(stat=stat, team=r[0], periods=r[1:-1], total=r[-1]))
    return out


# ---------------------------------------------------------------- roster
def parse_roster(html: str) -> list[dict]:
    out = []
    for t in tables(html):
        hd = [h.lower() for h in t["head"]]
        if not hd or not any("name" in h or "player" in h for h in hd) or not any(h in ("pos", "pos.", "position") for h in hd):
            continue
        g = lambda r, *ks: next((r[i] for i, h in enumerate(hd) if any(h.startswith(k) for k in ks) and i < len(r)), "")
        for r in t["rows"]:
            nm = g(r, "name", "full name", "player")
            if not nm:
                continue
            out.append(dict(num=g(r, "#", "no"), name=name_fl(nm), pos=g(r, "pos"), cls=g(r, "cl", "yr", "class", "academic"),
                            height=g(r, "ht", "height"), weight=g(r, "wt", "weight"),
                            hometown=g(r, "hometown"), school=g(r, "high school", "last school", "previous", "high")))
        if out:
            break
    if not out:            # card layout (no table): parse the per-player blocks
        for m in re.finditer(r"sidearm-roster-player-name.*?<a[^>]*>(.*?)</a>(.*?)(?=sidearm-roster-player-name|$)", html, re.S):
            blk = m.group(2)
            f = lambda cls: (re.search(cls + r'[^>]*>\s*([^<]+)<', blk) or [None, ""])[1].strip()
            out.append(dict(num=f("roster-player-jersey-number"), name=name_fl(re.sub("<[^>]+>", " ", m.group(1))),
                            pos=f("sidearm-roster-player-position(?:-long-short)?"), cls=f("sidearm-roster-player-academic-year"),
                            height=f("sidearm-roster-player-height"), weight=f("sidearm-roster-player-weight"),
                            hometown=f("sidearm-roster-player-hometown"), school=f("sidearm-roster-player-highschool")))
    return out


# ---------------------------------------------------------------- season stats
def parse_stats(html: str) -> list[dict]:
    out = []
    for t in tables(html):
        hd = [h.lower() for h in t["head"]]
        if not hd or not any(h in ("gp-gs", "gp - gs", "gp") for h in hd) or "player" not in hd:
            continue
        ip = hd.index("player")
        for r in t["rows"]:
            if ip >= len(r) or r[ip].lower().startswith(("total", "team", "opponent")):
                continue
            d = dict(zip(hd, r))
            gpgs = d.get("gp-gs") or d.get("gp - gs") or d.get("gp", "")
            gp, gs = pair(gpgs) if "-" in str(gpgs) else (num(gpgs), num(d.get("gs", 0)))
            out.append(dict(table=t["title"], name=name_fl(r[ip]), num=d.get("#", ""), gp=gp, gs=gs,
                            rid=t.get("links", {}).get((len(out), ip), ""), raw=d))
    return out
