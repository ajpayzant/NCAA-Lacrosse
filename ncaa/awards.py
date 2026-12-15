"""Tewaaraton Award (best men's college lacrosse player) pricing.

Model (research/tewaaraton.py, 12 award seasons 2014-2026, scored leave-one-season-out): conditional logit over the
season's players on four features standardised within the season -
    ppg         points per game (season to date, plus the projection of the rest once the season is under way)
    rate_pts    the projection model's points-per-game rating
    win_pct     team win % (projected for the full season)
    team_rating the team's rating (goals of margin)
fitted at three points: opening day, mid-season, end of the regular season. Live prices blend the two nearest fits by
the share of the season played. PAR added nothing once points and team success were in (its weight fitted to ~0.2
of points' and it scored worse alone), so PAR is not a feature.
Backtest (leave-one-season-out): opening day the winner averaged 4% (rank top-10 in 8 of 11); mid-season 11%
(top-3 in 6 of 12); end of regular season 29% (top-3 in 11 of 13, favourite won 5 of 12). Voters went outside
scorers once (2026, defenseman Shawn Lyght): FIELD keeps 1/12 of the probability for players the model can't see.

    python -m ncaa.awards fit       # refit coefficients -> data/lake/tewaaraton_coef.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .paths import LAKE

FEATURES = ["ppg", "rate_pts", "win_pct", "team_rating"]
STAGES = (0.0, 0.5, 1.0)
FIELD = 1 / 12            # one winner in twelve seasons came from outside what box-score scoring can see
L2 = 1.0                  # ridge on the logit (best leave-one-season-out log loss of 0.1 / 1 / 3)
COEF_FILE = LAKE / "tewaaraton_coef.json"
# fallback if the coefficient file is missing (2026-12-15 fit, all seasons)
DEFAULT = {"0.0": [0.58, 0.58, 0.0, 1.32], "0.5": [0.0, 1.18, 0.03, 2.43], "1.0": [-0.18, 1.42, 1.41, 1.96]}
MIN_GP = 3


# Men's Tewaaraton Award winners (season = spring year). No award in 2020 (season cancelled); shared in 2014.
WINNERS = [
    (2001, "Doug Shanahan", "hofstra", "M"), (2002, "Mike Powell", "syracuse", "A"),
    (2003, "Chris Rotelli", "virginia", "M"), (2004, "Mike Powell", "syracuse", "A"),
    (2005, "Kyle Harrison", "johns-hopkins", "M"), (2006, "Matt Ward", "virginia", "A"),
    (2007, "Matt Danowski", "duke", "A"), (2008, "Mike Leveille", "syracuse", "A"),
    (2009, "Max Seibald", "cornell", "M"), (2010, "Ned Crotty", "duke", "A"),
    (2011, "Steele Stanwick", "virginia", "A"), (2012, "Peter Baum", "colgate", "A"),
    (2013, "Rob Pannell", "cornell", "A"), (2014, "Lyle Thompson", "albany-ny", "A"),
    (2014, "Miles Thompson", "albany-ny", "A"), (2015, "Lyle Thompson", "albany-ny", "A"),
    (2016, "Dylan Molloy", "brown", "A"), (2017, "Matt Rambo", "maryland", "A"),
    (2018, "Ben Reeves", "yale", "A"), (2019, "Pat Spencer", "loyola-maryland", "A"),
    (2021, "Jared Bernhardt", "maryland", "A"), (2022, "Logan Wisnauskas", "maryland", "A"),
    (2023, "Brennan O'Neill", "duke", "A"), (2024, "Pat Kavanagh", "notre-dame", "A"),
    (2025, "CJ Kirst", "cornell", "A"), (2026, "Shawn Lyght", "notre-dame", "D"),
]


# Class year when he won: the school's roster for that season (scraped by ncaa.sources.roster) where it exists,
# else the school's published record (Rotelli, Ward seniors; Stanwick, Baum juniors; Kavanagh a graduate student).
# Lyght 2026 is left blank: no 2026 Notre Dame roster page to check.
CLASS = {(2001, "Doug Shanahan"): "Jr", (2002, "Mike Powell"): "So", (2003, "Chris Rotelli"): "Sr",
         (2004, "Mike Powell"): "Sr", (2005, "Kyle Harrison"): "Sr", (2006, "Matt Ward"): "Sr",
         (2007, "Matt Danowski"): "Sr", (2008, "Mike Leveille"): "Sr", (2009, "Max Seibald"): "Sr",
         (2010, "Ned Crotty"): "Sr", (2011, "Steele Stanwick"): "Jr", (2012, "Peter Baum"): "Jr",
         (2013, "Rob Pannell"): "Gr", (2014, "Lyle Thompson"): "Jr", (2014, "Miles Thompson"): "Sr",
         (2015, "Lyle Thompson"): "Sr", (2016, "Dylan Molloy"): "Jr", (2017, "Matt Rambo"): "Sr",
         (2018, "Ben Reeves"): "Sr", (2019, "Pat Spencer"): "Sr", (2021, "Jared Bernhardt"): "Sr",
         (2022, "Logan Wisnauskas"): "Gr", (2023, "Brennan O'Neill"): "Jr", (2024, "Pat Kavanagh"): "Gr",
         (2025, "CJ Kirst"): "Sr"}


def winners() -> pd.DataFrame:
    w = pd.DataFrame(WINNERS, columns=["season", "name", "team", "pos"])
    w["cls"] = [CLASS.get((s, n), "") for s, n in zip(w.season, w.name)]
    return w


def find_pid(board: pd.DataFrame, season: int, name: str, team: str | None = None):
    """The winner's player id in a season board (name match on first initial + surname, team preferred)."""
    first, last = name.split()[0].lower(), name.split()[-1].lower().replace("'", "")
    b = board[board.season == season]
    nm = b.name.str.lower().str.replace("'", "", regex=False)
    m = b[nm.str.contains(last, regex=False) & nm.str.startswith(first[0])]
    if team is not None and len(m) > 1 and m.team.str.contains(team, regex=False).any():
        m = m[m.team.str.contains(team, regex=False)]
    return m.sort_values("par_g", ascending=False).pid.iat[0] if len(m) else None


def coef() -> dict:
    try:
        return json.loads(COEF_FILE.read_text())
    except (OSError, ValueError):
        return DEFAULT


def _z(df: pd.DataFrame) -> np.ndarray:
    X = df[FEATURES].astype(float)
    sd = X.std().replace(0, 1).fillna(1)
    return ((X - X.mean()) / sd).fillna(0).to_numpy()


def blend_weights(frac: float) -> dict:
    frac = float(np.clip(frac, 0, 1))
    if frac <= 0.5:
        w = frac / 0.5
        return {"0.0": 1 - w, "0.5": w}
    w = (frac - 0.5) / 0.5
    return {"0.5": 1 - w, "1.0": w}


def price(ps: pd.DataFrame, table: pd.DataFrame, ratings: pd.DataFrame, frac: float) -> pd.DataFrame:
    """Tewaaraton probabilities for the current season.
    ps: projected player season (proj_player_season), table: projected standings (season_sim table),
    ratings: player ratings indexed by pid (column pts), frac: share of the regular season played."""
    x = ps[ps.Pos != "G"].copy()
    started = frac > 0
    x["games"] = x.proj_gp.where(x.proj_gp > 0, np.nan)
    x["ppg"] = (x.proj_pts / x.games) if started else x.player.map(ratings.pts)
    x["rate_pts"] = x.player.map(ratings.pts)
    x = x.dropna(subset=["ppg", "rate_pts"])
    if started:
        x = x[(x.gp >= MIN_GP) | (x.games >= 8)]
    else:
        x = x[x.player.map(ratings.gp).fillna(0) >= 4]
    T = table.set_index("team")
    tot = (T.proj_w + T.proj_l).replace(0, np.nan)
    x["win_pct"] = x.Team.map(T.proj_w / tot).fillna(0.5)
    x["team_rating"] = x.Team.map(T.rating).fillna(T.rating.min())
    X = _z(x)
    C = coef()
    u = sum(w * (X @ np.array(C[k])) for k, w in blend_weights(frac).items())
    e = np.exp(u - u.max())
    x["p"] = (1 - FIELD) * e / e.sum()
    return x.sort_values("p", ascending=False)


def fit() -> dict:
    """Refit the three stages on every award season (research/tewaaraton.py builds the features)."""
    sys.path.insert(0, str(LAKE.parents[1] / "research"))
    import tewaaraton as TW
    B = TW.board()
    out = {}
    for frac in STAGES:
        M = TW.mid_features(B, frac)
        X, y, s = TW.zs(M, FEATURES), M.won.to_numpy(), M.season.to_numpy()
        out[str(frac)] = [round(float(v), 4) for v in TW.fit(X, y, s, L2)]
        print(frac, dict(zip(FEATURES, out[str(frac)])))
    COEF_FILE.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if (sys.argv[1:] or ["fit"])[0] == "fit":
        fit()
