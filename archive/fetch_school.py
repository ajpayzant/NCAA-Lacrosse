"""Download school athletics-site (Sidearm) lacrosse pages into the write-once raw archive.

For every D1 school and season: the cumulative stats page, the season roster, and every box score linked from the
stats page. Pages are stored gzip-compressed under archive/raw/school/{team}/{season}/ and every fetch is logged in
archive/manifest.parquet (url, path, status, bytes, sha1, fetched_at). Re-running skips anything already stored, so
the job is resumable and never re-downloads.

Politeness: robots.txt on these sites allows /sports/ and /boxscore.aspx for general crawlers. One request per site
every 1.5 s, a handful of sites in parallel, browser UA, backoff on 429/5xx.

    python archive/fetch_school.py                 # all schools, 2012-2026
    python archive/fetch_school.py army navy 2019  # some schools / one season
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "archive"
RAW = ARCH / "raw" / "school"
MANIFEST = ARCH / "manifest_school.jsonl"       # append-only log; compacted to parquet by archive/build.py
SITES = json.loads((ROOT / "data" / "raw" / "sites.json").read_text(encoding="utf-8"))
SITE_FIX = {"syracuse": "https://cuse.com", "air-force": "https://goairforcefalcons.com", "hobart": "https://hwsathletics.com",
            "colgate": "https://colgateathletics.com", "quinnipiac": "https://gobobcats.com",
            "stony-brook": "https://stonybrookathletics.com", "iona": "https://ionagaels.com",
            "ohio-st": "https://ohiostatebuckeyes.com",
            # not reachable: WMT platform (JavaScript-only stats) and Harvard (Incapsula bot protection).
            # Their games vs covered schools come from the opponent's box score; 2022+ also from ncaa.com.
            "notre-dame": "", "virginia": "", "penn-st": "", "harvard": ""}
PATHS = ["/sports/mens-lacrosse", "/sports/lacrosse", "/sports/mlax", "/sports/m-lacros"]
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
GAP = 1.5
SEASONS = list(range(2012, 2027))

_log_lock = threading.Lock()


def site(team: str) -> str:
    return (SITE_FIX[team] if team in SITE_FIX else SITES.get(team) or "").rstrip("/")


class Fetcher:
    """One per site: its own session and pacing."""

    def __init__(self, team: str):
        self.team = team
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.last = 0.0

    def get(self, url: str, tries: int = 4) -> tuple[int, bytes]:
        for i in range(tries):
            wait = self.last + GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                r = self.s.get(url, timeout=40, allow_redirects=True)
                if r.status_code == 200:
                    return 200, r.content
                if r.status_code in (404, 410):
                    return r.status_code, b""
                if r.status_code in (429, 503):
                    time.sleep(30 * (i + 1))
                    continue
            except requests.RequestException:
                pass
            time.sleep(5 * (i + 1))
        return -1, b""


def store(rel: str, url: str, status: int, body: bytes, kind: str, team: str, season: int):
    p = RAW / rel
    if status == 200 and body:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(body, 6))
    rec = dict(url=url, path=str(Path("school") / rel).replace("\\", "/"), status=status, bytes=len(body),
               sha1=hashlib.sha1(body).hexdigest() if body else "", fetched_at=pd.Timestamp.now(tz="UTC").isoformat(),
               kind=kind, team=team, season=season)
    with _log_lock, MANIFEST.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def done_set() -> dict:
    """url -> status of every earlier attempt (200 = stored; 404 = known missing; others retried)."""
    out = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                out[r["url"]] = r["status"]
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def read(rel: str) -> str:
    return gzip.decompress((RAW / rel).read_bytes()).decode("utf-8", "ignore")


BOX_RE = re.compile(r"""href=['"]((?:/sports/[^'"]+/stats/\d{4}/[^'"]+/boxscore/\d+)|(?:/boxscore\.aspx\?id=\d+[^'"]*))['"]""")


def box_links(html: str) -> list[str]:
    out = []
    for m in BOX_RE.finditer(html):
        u = m.group(1).replace("&amp;", "&")
        if u not in out:
            out.append(u)
    return out


def box_id(u: str) -> str:
    m = re.search(r"boxscore/(\d+)", u) or re.search(r"id=(\d+)", u)
    return m.group(1)


def do_team(team: str, seasons: list[int], done: dict):
    base = site(team)
    if not base:
        print(f"{team}: no Sidearm site, skipped", flush=True)
        return
    F = Fetcher(team)
    sport = None
    n_new = 0
    for season in seasons:
        # stats page (find the sport path once)
        rel = f"{team}/{season}/stats.html.gz"
        if (RAW / rel).exists():
            html = read(rel)
        else:
            html = ""
            urls = [(path, f"{base}{path}/stats/{season}") for path in ([sport] if sport else PATHS)]
            if season == SEASONS[-1]:          # some sites only serve the current season at /stats
                urls += [(path, f"{base}{path}/stats") for path in ([sport] if sport else PATHS)]
            for path, url in urls:
                if done.get(url) == 404:
                    continue
                st, body = F.get(url)
                txt = body.decode("utf-8", "ignore")
                if st == 200 and ("boxscore" in txt and ("Goalkeeping" in txt or "Faceoff" in txt or "GB" in txt)):
                    store(rel, url, st, body, "stats", team, season)
                    html, sport = txt, path
                    n_new += 1
                    break
                store(rel, url, st if st != 200 else 404, b"", "stats", team, season)
        if not html:
            continue
        sport = sport or next((p for p in PATHS if p in html), PATHS[0])
        # season roster
        rrel = f"{team}/{season}/roster.html.gz"
        if not (RAW / rrel).exists():
            url = f"{base}{sport}/roster/{season}"
            if done.get(url) not in (200, 404):
                st, body = F.get(url)
                store(rrel, url, st, body, "roster", team, season)
                n_new += st == 200
        # box scores
        for u in box_links(html):
            brel = f"{team}/{season}/box/{box_id(u)}.html.gz"
            url = base + u
            if (RAW / brel).exists() or done.get(url) == 404:
                continue
            st, body = F.get(url)
            store(brel, url, st, body, "box", team, season)
            n_new += st == 200
        print(f"{team} {season}: {len(box_links(html))} box links", flush=True)
    print(f"== {team} done, {n_new} new pages", flush=True)


def main(argv):
    seasons = [int(a) for a in argv if a.isdigit()] or SEASONS
    teams = [a for a in argv if not a.isdigit()]
    if not teams:
        tg = pd.read_parquet(ROOT / "data" / "lake" / "team_games.parquet")
        teams = sorted(set(tg[tg.d1 & (tg.season >= 2012)].team))
    RAW.mkdir(parents=True, exist_ok=True)
    done = done_set()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda t: do_team(t, seasons, done), teams))


if __name__ == "__main__":
    main(sys.argv[1:])
