"""Class year (Fr / So / Jr / Sr / Gr) for any player-season.

Current season: the school roster's listed year (season overrides win). Past seasons: the current roster year stepped
back a year per season, else the count of D1 seasons the player appears in the box scores (2020 doesn't count, as it
didn't for eligibility). The box-score count is only shown from 2017 (the archive starts in 2014, so earlier counts
undercount). The count matches the listed year for ~95% of current players."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import CURRENT_SEASON

NUM = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4, "Gr": 5}
LABEL = {1: "Fr", 2: "So", 3: "Jr", 4: "Sr", 5: "Gr"}
ORDER = ["Fr", "So", "Jr", "Sr", "Gr"]
LONG = {"Fr": "Freshman", "So": "Sophomore", "Jr": "Junior", "Sr": "Senior", "Gr": "Graduate"}
FIRST_COUNT_SEASON = 2017


def normalise(v) -> str:
    """'Sr.', 'Senior', 'R-Sr', '5th', 'Graduate' ... -> Fr/So/Jr/Sr/Gr ('' if unknown)."""
    s = str(v or "").strip().lower().replace(".", "").replace("redshirt", "").replace("r-", "").strip()
    if not s:
        return ""
    if s.startswith(("gr", "5", "6", "fifth", "sixth")):
        return "Gr"
    for k, lab in (("fr", "Fr"), ("so", "So"), ("jr", "Jr"), ("ju", "Jr"), ("sr", "Sr"), ("se", "Sr")):
        if s.startswith(k):
            return lab
    return ""


def table(pg: pd.DataFrame, rosters: pd.DataFrame | None = None, year_ov: dict | None = None) -> pd.DataFrame:
    """Every (pid, season) with a class label. pg: player_games (pid, season, played)."""
    x = pg[pg.played][["pid", "season"]].drop_duplicates() if "played" in pg else pg[["pid", "season"]].drop_duplicates()
    x = x.sort_values(["pid", "season"])
    counted = x.season != 2020
    x["n"] = counted.astype(int).groupby(x.pid).cumsum().clip(lower=1)
    x["cls"] = np.where(x.season >= FIRST_COUNT_SEASON, x.n.clip(upper=5), np.nan)
    if rosters is not None and "year" in rosters:
        ro = rosters.drop_duplicates("pid").set_index("pid").year.map(normalise)
        ro = ro[ro != ""].map(NUM)
        if year_ov:
            ro = pd.concat([ro, pd.Series({p: NUM[v] for p, v in year_ov.items() if v in NUM}, dtype=float)])
            ro = ro[~ro.index.duplicated(keep="last")]
        back = x.pid.map(ro) - (CURRENT_SEASON - x.season) + (x.season <= 2020) * (CURRENT_SEASON > 2020)
        x["cls"] = np.where(back.notna() & (back >= 1), back.clip(upper=5), x.cls)
        cur = pd.DataFrame({"pid": ro.index, "season": CURRENT_SEASON, "cls": ro.to_numpy()})
        x = pd.concat([x[x.season != CURRENT_SEASON], cur], ignore_index=True)
    x["Class"] = x.cls.map(LABEL).fillna("")
    return x[["pid", "season", "Class"]]


def current(rosters: pd.DataFrame, pg: pd.DataFrame | None = None, year_ov: dict | None = None) -> pd.Series:
    """pid -> class this season (roster year / override, else D1 seasons played before this one + 1)."""
    out = pd.Series(dtype=str)
    if pg is not None:
        x = pg[pg.played & (pg.season < CURRENT_SEASON) & (pg.season != 2020)][["pid", "season"]].drop_duplicates()
        out = (x.groupby("pid").size() + 1).clip(upper=5).map(LABEL)
    if "year" in rosters:
        ro = rosters.drop_duplicates("pid").set_index("pid").year.map(normalise)
        out = pd.concat([out, ro[ro != ""]])
    if year_ov:
        out = pd.concat([out, pd.Series({p: v for p, v in year_ov.items() if v in NUM}, dtype=str)])
    return out[~out.index.duplicated(keep="last")]
