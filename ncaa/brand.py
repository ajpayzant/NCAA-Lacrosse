"""Team names, colours and logos keyed by ncaa.com slug. Logos: ncaa.com school logo CDN (every school);
colours: ESPN team colours where known (data/lake/brand_espn.json), else the ncaa.com scoreboard colour."""
from __future__ import annotations

import html
import json

import pandas as pd

from .paths import LAKE

LEAGUE_LOGO = "https://www.ncaa.com/modules/custom/casablanca_core/img/sportbanners/lacrosse-men.png"
LOGO_URL = "https://www.ncaa.com/sites/default/files/images/logos/schools/bgl/{}.svg"


def _load():
    try:
        T = pd.read_parquet(LAKE / "teams.parquet").set_index("team")
    except Exception:  # noqa: BLE001
        T = pd.DataFrame(columns=["short", "code", "full", "conf"])
    try:
        E = json.loads((LAKE / "brand_espn.json").read_text())
    except Exception:  # noqa: BLE001
        E = {}
    return T, E


_T, _E = _load()
TEAM_NAME = {t: str(r.short) for t, r in _T.iterrows()}
ABBR = {t: (_E.get(t, {}).get("abbr") or str(r.code).replace(" ", "")[:5]) for t, r in _T.iterrows()}
COLOR = {t: _E.get(t, {}).get("color", "#5f6b7a") for t in _T.index}
NICK = {t: _E.get(t, {}).get("name", TEAM_NAME.get(t, t)) for t in _T.index}
CONF_NAME = {"acc": "ACC", "america-east": "America East", "asun": "ASUN", "atlantic-10": "Atlantic 10",
             "big-east": "Big East", "big-ten": "Big Ten", "caa": "CAA", "ivy-league": "Ivy League", "metro": "MAAC",
             "nec": "NEC", "patriot": "Patriot League", "": "Independent", "dii-independent": "Independent",
             "independent": "Independent", "southern": "SoCon", "atlantic-sun": "ASUN"}


def LOGO_FOR(t: str) -> str:
    return LOGO_URL.format(t)


LOGO = type("L", (dict,), {"__missing__": lambda self, k: LOGO_URL.format(k)})()


def logo(t: str, px: int = 28) -> str:
    return (f"<img src='{LOGO_URL.format(html.escape(str(t)))}' width='{px}' height='{px}' "
            f"style='object-fit:contain;vertical-align:middle;flex:0 0 {px}px' alt='' title='{html.escape(TEAM_NAME.get(t, t))}'>")


def team_chip(t: str, px: int = 20) -> str:
    return f"{logo(t, px)} {html.escape(TEAM_NAME.get(t, t))}"


def name(t: str) -> str:
    return TEAM_NAME.get(t, str(t).replace("-", " ").title())


def abbr(t: str) -> str:
    return ABBR.get(t, str(t)[:4].upper())


def conf_name(c: str) -> str:
    return CONF_NAME.get(c or "", (c or "").replace("-", " ").title())
