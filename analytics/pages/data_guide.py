"""Stat definitions and where the data comes from."""
from __future__ import annotations

import streamlit as st

from analytics import page as P

P.init_page("Stat definitions", "What each number means and where it comes from", kicker="Reference")
st.markdown("""
#### Sources
* **Scores and schedules**: ncaa.com scoreboards, D1 men's lacrosse, 2014 onward (2014-2016 coverage is partial).
* **School box scores (2013 onward)**: about 70 schools' athletics sites, archived in `archive/`: player stats for
  2013-2021, starters and starting positions every game, exact goalie minutes, team clears and extra-man.
* **Box scores and play-by-play**: ncaa.com game centre, 2022 onward. 2022 box scores mostly carry no stats, so players'
  goals, assists, shots, ground balls, turnovers, caused turnovers and faceoffs for 2022 are rebuilt from the play-by-play.
* **Faceoffs, clears, extra-man**: parsed from the play-by-play (the box score has no faceoff columns).
* **Goalies**: identified from the play-by-play ("X at goalie for", "SAVE X"). Saves = opponent shots on goal while he
  was in net minus goals allowed (the box-score saves field undercounts).
* **Positions**: the school roster's listed position for that season first (incl. LSM / SSDM / FO), then the starting
  position from box scores, then inferred from stats (G = goalie minutes, FO = 5+ faceoffs a game).
* **Players**: ncaa.com has no player IDs; players are keyed by team and name, with transfers linked across seasons.

#### Team stats
| Stat | Meaning |
|---|---|
| Shot % | goals ÷ shots |
| Save % | 1 − goals allowed ÷ opponent shots on goal |
| Faceoff % | faceoffs won ÷ taken |
| Clear % | successful clears ÷ attempts |
| Ride % | 1 − opponent clear % |
| Extra-man % / Man-down % | goals on man-up chances ÷ chances, and 1 − the opponent's |
| Ground-ball share | team ground balls ÷ both teams' |
| Possessions (approx) | faceoffs taken ÷ 2 + clear attempts, per game |
| Expected W% | Pythagorean: GF^2.2 ÷ (GF^2.2 + GA^2.2) |

#### Player rating (PAR)
Goals added per game above a replacement player at the same position. See *Player ratings* for the weights.
""")
