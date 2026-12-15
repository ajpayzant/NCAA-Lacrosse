"""Raw downloads, cached as json under data/raw/.

- Scoreboards + box scores + play-by-play: ncaa.com data via the open ncaa-api proxy (https://github.com/henrygd/ncaa-api).
  Scoreboard results exist from 2013; player box scores and play-by-play from 2022.
- Upcoming schedule (games not yet on ncaa.com) and team logos: ESPN's public site API.
- Rosters: each school's athletics site (most run Sidearm; the roster page carries schema.org Person JSON-LD).
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

from . import http
from .paths import DIVISION, RAW, SPORT

NCAA = "https://ncaa-api.henrygd.me"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/lacrosse/mens-college-lacrosse"


def _cache(path: Path, fetch, refresh=False):
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    data = fetch()
    if data is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    return data


def season_dates(season: int):
    """Every day of a college lacrosse season (late January through Memorial Day week)."""
    d, end = dt.date(season, 1, 20), dt.date(season, 6, 5)
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def scoreboard(day: dt.date, refresh=False) -> list[dict]:
    p = RAW / "scoreboard" / f"{day:%Y%m%d}.json"
    def f():
        try:
            r = http.get(f"{NCAA}/scoreboard/{SPORT}/{DIVISION}/{day:%Y/%m/%d}/all-conf", tries=4)
        except RuntimeError as e:      # transient: don't cache, the next run retries
            print("skip", e, flush=True)
            return None
        return r.json().get("games", []) if r is not None else []
    return _cache(p, f, refresh) or []


def game_json(gid: str | int, kind: str, refresh=False):
    """kind = boxscore | play-by-play. None when the game has no such feed (older seasons)."""
    p = RAW / kind / f"{gid}.json"
    if p.exists() and not refresh:
        return json.loads(p.read_text(encoding="utf-8")) or None
    try:
        r = http.get(f"{NCAA}/game/{gid}/{kind}", tries=2)
    except RuntimeError:           # 5xx (older seasons have no feed) - cache as empty
        r = None
    try:
        data = r.json() if r is not None else {}
    except ValueError:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")
    return data or None


def espn_scoreboard(day: dt.date, refresh=False) -> list[dict]:
    p = RAW / "espn" / f"{day:%Y%m%d}.json"
    def f():
        r = http.get(f"{ESPN}/scoreboard", params={"dates": f"{day:%Y%m%d}"})
        return r.json().get("events", []) if r is not None else []
    return _cache(p, f, refresh)


def _txt(c: str, cls: str) -> str:
    m = re.search(rf'class="{cls}(?: [^"]*)?"[^>]*>(.*?)</span>', c, re.S)
    return " ".join(re.sub(r"<[^>]+>", " ", m.group(1)).replace("&quot;", '"').replace("&#39;", "'").split()) if m else ""


def _clean(x: str) -> str:
    x = re.sub(r"<[^>]+>", " ", x).replace("&quot;", '"').replace("&#39;", "'").replace("&amp;", "&")
    return " ".join(x.split())


def _new_cards(html: str) -> list[dict]:
    """Newer Sidearm (Nuxt) layout: s-person-card blocks."""
    out = []
    for c in re.split(r'class="s-person-card s-person-card--list', html)[1:]:
        nm = re.search(r"<h3>([^<]+)</h3>", c)
        if not nm:
            continue
        def item(test):
            m = re.search(rf'data-test-id="{test}"[^>]*>(.*?)</span>\s*(?:<!---->)?\s*(?:</span>|<span)', c, re.S)
            if not m:
                m = re.search(rf'data-test-id="{test}"[^>]*>(.*?)</span>', c, re.S)
            return re.sub(r"^(Position|Academic Year|Height|Weight)\s*", "", _clean(m.group(1))) if m else ""
        num = re.search(r'Jersey Number</span>\s*([0-9]+)', c)
        loc = re.search(r'person__location-item[^>]*>.*?</span>\s*(?:<span[^>]*>)?([^<]+)', c, re.S)
        hs = re.search(r'person__high-school-item[^>]*>.*?</span>\s*(?:<span[^>]*>)?([^<]+)', c, re.S)
        bio = re.search(r'href="(/sports/[^"]+/roster/[^"]+/\d+)"', c)
        out.append(dict(name=_clean(nm.group(1)), num=num.group(1) if num else "",
                        pos=item("s-person-details__bio-stats-person-position-short"), pos_long="",
                        year=item("s-person-details__bio-stats-person-title"),
                        height=item("s-person-details__bio-stats-person-season"),
                        hometown=_clean(loc.group(1)) if loc else "", school=_clean(hs.group(1)) if hs else "",
                        bio=bio.group(1) if bio else ""))
    return out


def _wmt_cards(html: str) -> list[dict]:
    """WMT / oas-frontend layout (Penn State, Virginia, Notre Dame...): roster-card-item blocks."""
    out = []
    for c in re.split(r'<div class="roster-card-item__info"', html)[1:]:
        nm = re.search(r'roster-card-item__title-link[^>]*>([^<]+)</a>', c)
        if not nm:
            continue
        prev = html  # jersey number sits just before the info block; captured below via lookback
        f = dict(re.findall(r'profile-field-content__title">([^<]+)</strong><span class="profile-field-content__value">([^<]*)<', c))
        f2 = dict(re.findall(r'roster-player-card-profile-field__label">([^<]+)<.*?roster-player-card-profile-field__value">([^<]*)<', c, re.S))
        f.update(f2)
        pos = re.search(r'roster-card-item__position">([^<]+)<', c)
        bio = re.search(r'href="(/sports/[^"]+/roster/[^"]+)"', c)
        out.append(dict(name=_clean(nm.group(1)), num="", pos=_clean(pos.group(1)) if pos else f.get("Position", ""),
                        pos_long="", year=f.get("Class", f.get("Year", "")), height=f.get("Height", ""),
                        hometown=f.get("Hometown", ""), school=f.get("High School", f.get("Last School", "")),
                        bio=bio.group(1) if bio else ""))
    nums = re.findall(r'roster-card-item__jersey-number">#?([0-9]*)<', html)
    if len(nums) == len(out):
        for o, n in zip(out, nums):
            o["num"] = n
    return out


def parse_sidearm(html: str) -> tuple[str, list[dict]]:
    """Sidearm roster page (either layout) -> (season label, [{name, num, pos, year, height, hometown, school, bio}])."""
    m = re.search(r'<option selected[^>]*>\s*(\d{4}(?:-\d{2})?)[^<]*Roster', html) or \
        re.search(r'(\d{4}(?:-\d{2})?) Men(?:&#39;|\')s Lacrosse Roster', html)
    season = m.group(1) if m else ""
    out = []
    for c in re.split(r'<li class="sidearm-roster-player[ "]', html)[1:]:
        nm = re.search(r'sidearm-roster-player-name.*?<a[^>]*>([^<]+)</a>', c, re.S)
        if not nm:
            continue
        pos = re.findall(r'sidearm-roster-player-position-long-short[^"]*">\s*([^<]+?)\s*<', c)
        if not pos:
            m = re.search(r'sidearm-roster-player-position">\s*(?:<span class="text-bold">)?\s*([^<]+?)\s*<', c)
            pos = [m.group(1)] if m and m.group(1).strip() else []
        yrs = re.findall(r'sidearm-roster-player-academic-year[^"]*">([^<]+)<', c)
        bio = re.search(r'href="(/sports/[^"]+/roster/[^"]+/\d+)"', c)
        out.append(dict(name=" ".join(nm.group(1).split()), num=_txt(c, "sidearm-roster-player-jersey-number"),
                        pos=(pos[-1] if pos else "").strip(), pos_long=(pos[0] if pos else "").strip(),
                        year=(yrs[-1] if yrs else "").strip(), height=_txt(c, "sidearm-roster-player-height"),
                        hometown=_txt(c, "sidearm-roster-player-hometown"),
                        school=_txt(c, "sidearm-roster-player-highschool"), bio=bio.group(1) if bio else ""))
    if not out:
        out = _new_cards(html)
    if not out:
        out = _wmt_cards(html)
    seen, keep = set(), []
    for x in out:
        if "/coaches/" in x["bio"] or "/staff/" in x["bio"] or x["name"] in seen:
            continue
        seen.add(x["name"])
        keep.append(x)
    return season, keep


SITE_FIX = {"hobart": "https://hwsathletics.com", "notre-dame": "https://fightingirish.com",
            "syracuse": "https://cuse.com"}


def school_site(seo: str, refresh=False) -> str:
    """Athletics site of a school, from its ncaa.com school page (cached)."""
    if seo in SITE_FIX:
        return SITE_FIX[seo]
    p = RAW / "sites.json"
    sites = json.loads(p.read_text()) if p.exists() else {}
    if seo in sites and not refresh:
        return sites[seo]
    r = http.get(f"https://www.ncaa.com/schools/{seo}", tries=2)
    site = ""
    if r is not None:
        bad = ("ncaa.com", "bit.ly", "amazon", "google", "facebook", "twitter", "instagram", "youtube", "gstatic",
               "tiktok", "apple", "turner", "warnermedia", "x.com", "doubleclick", "cookielaw", "onetrust")
        for u in re.findall(r'href="(https?://[^"/]+)/?"', r.text):
            if not any(b in u for b in bad):
                site = u.replace("http://", "https://")
                break
    sites[seo] = site
    p.write_text(json.dumps(sites, indent=1, sort_keys=True))
    return site


def roster(seo: str, season: int, refresh=False) -> list[dict]:
    """Current men's lacrosse roster for a school from its athletics site (Sidearm layout). Cached per season."""
    p = RAW / "rosters" / str(season) / f"{seo}.json"
    if p.exists() and not refresh:
        return json.loads(p.read_text(encoding="utf-8"))
    site = school_site(seo)
    rows = []
    if site:
        for path in (f"/sports/mens-lacrosse/roster/{season}", "/sports/mens-lacrosse/roster", "/sports/mlax/roster",
                     f"/sports/mlax/roster/{season}", f"/sports/m-lacros/roster/{season}", "/sports/m-lacros/roster"):
            try:
                r = http.get(site + path, tries=2, timeout=40)
            except RuntimeError:
                r = None
            if r is None:
                continue
            lab, rows = parse_sidearm(r.text)
            if rows:
                rows = [dict(x, season_label=lab, url=site + path) for x in rows]
                break
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _cells(html: str) -> list[list[str]]:
    i = html.find("<table")
    if i < 0:
        return []
    t = html[i:html.find("</table>", i)]
    return [[_clean(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] for r in re.findall(r"<tr.*?</tr>", t, re.S)]


def _is_season(html: str, season: int) -> bool:
    """Schedule pages for a season that isn't published yet redirect to the latest one: trust the page title
    ("2027 Men's Lacrosse Schedule") and drop pages titled with another year."""
    m = re.search(r"<title>\s*(\d{4})", html)
    return m is None or int(m.group(1)) == season


def _game_cards(html: str, season: int) -> list[dict]:
    """Newer Sidearm (Nuxt) schedule layout: s-game-card blocks -> [{date, time, at, opp, location, result}].
    The stamp is 'vs' (home or neutral) / 'at' (away); the location tells a neutral 'vs' from a home one, so it is kept."""
    def txt(c, tid):
        m = re.search(rf'data-test-id="{re.escape(tid)}"[^>]*>(.*?)</(?:a|span|div|p)>', c, re.S)
        return _clean(m.group(1)) if m else ""
    out = []
    for c in re.split(r'data-test-id="s-game-card-standard__root"', html)[1:]:
        stamp = re.search(r's-stamp__text[^>]*><!--\[-->(.*?)<!--\]-->', c)
        opp = txt(c, "s-game-card-standard__header-team-opponent-link") or txt(c, "s-game-card-standard__header-team-event-info")
        day = txt(c, "s-game-card-standard__header-game-date")
        m = re.match(r"([A-Z][a-z]{2})\w*\.? (\d{1,2})", day)
        if not (opp and m):
            continue
        at = (stamp.group(1).strip().lower() if stamp else "")
        out.append(dict(date=f"{m.group(1)} {m.group(2)}, {season}", time=txt(c, "s-game-card-standard__header-game-time"),
                        at="away" if at == "at" else ("vs" if at == "vs" else at),
                        opp=opp, location=txt(c, "s-game-card-facility-and-location__standard-location-details"),
                        result=txt(c, "s-game-card-standard__header-game-result")))
    return out


def _wmt_schedule(html: str, season: int) -> list[dict]:
    """WMT / oas-frontend schedule layout (Penn State...): schedule-event-date__wrapper blocks. The page repeats the
    list (list + table views), so games are de-duplicated on date + opponent."""
    out, seen = [], set()
    for b in re.split(r'class="schedule-event-date__wrapper', html)[1:]:
        b = b[:7000]
        day = re.search(r'schedule-event-date__day[^>]*>(.*?)</', b, re.S)
        dv = re.search(r'schedule-event-item-team__divider[^>]*>(.*?)</', b, re.S)
        nm = re.search(r'schedule-event-item-team__name[^"]*"[^>]*>(.*?)</', b, re.S)
        loc = re.search(r'schedule-event-location[^>]*>(.*?)</(?:div|span)>', b, re.S)
        if not (day and nm):
            continue
        m = re.match(r"([A-Z][a-z]{2})\w*\.? (\d{1,2})", _clean(day.group(1)))
        if not m:
            continue
        opp, dd = _clean(nm.group(1)), f"{m.group(1)} {m.group(2)}, {season}"
        if (dd, opp) in seen:
            continue
        seen.add((dd, opp))
        at = _clean(dv.group(1)).lower().rstrip(".") if dv else ""
        place = _clean(loc.group(1)).split(" / ")[0] if loc else ""
        out.append(dict(date=dd, time="", at="away" if at == "at" else "vs", opp=opp, location=place, result=""))
    return out


def school_schedule(seo: str, season: int, refresh=False) -> list[dict]:
    """A school's men's lacrosse schedule: Sidearm grid view, else the newer game-card page.
    [{date, time, at, opp, location, result}]. Cached; an empty result is not cached (re-tried next refresh)."""
    p = RAW / "schedules" / str(season) / f"{seo}.json"
    if p.exists() and not refresh:
        rows = json.loads(p.read_text(encoding="utf-8"))
        if rows:
            return rows
    site = school_site(seo)
    rows = []
    if site:
        for slug in ("mens-lacrosse", "mlax", "m-lacros"):
            try:
                r = http.get(f"{site}/sports/{slug}/schedule/{season}?grid=true", tries=2, timeout=40)
            except RuntimeError:
                r = None
            if r is None:
                continue
            if not _is_season(r.text, season):
                continue                       # site redirected to the latest published season (last year's)
            cells = _cells(r.text)
            if len(cells) > 3 and "Opponent" in cells[0]:
                h = cells[0]
                for c in cells[1:]:
                    d = dict(zip(h, c))
                    rows.append(dict(date=d.get("Date", ""), time=d.get("Time", ""), at=d.get("At", ""),
                                     opp=d.get("Opponent", ""), location=d.get("Location", ""), result=d.get("Result", "")))
                break
            cards = _game_cards(r.text, season)
            if not cards:
                try:
                    r2 = http.get(f"{site}/sports/{slug}/schedule/{season}", tries=2, timeout=40)
                    cards = _game_cards(r2.text, season) if r2 is not None and _is_season(r2.text, season) else []
                except RuntimeError:
                    cards = []
            if cards:
                rows = cards
                break
        if not rows:                           # WMT sites: /schedule/season/YYYY
            try:
                r3 = http.get(f"{site}/sports/mens-lacrosse/schedule/season/{season}", tries=1, timeout=40)
                if r3 is not None and _is_season(r3.text, season):
                    rows = _wmt_schedule(r3.text, season)
            except RuntimeError:
                pass
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows), encoding="utf-8")
    return rows
