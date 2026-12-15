"""Home: the latest season at a glance and where to go next."""
from __future__ import annotations

import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa.brand import logo, name as team_name

P.init_page("NCAA Lacrosse Analytics", "Division I men's lacrosse: results since 2014, box scores, play-by-play and player "
            "ratings since 2013.", kicker="League")
g = D.games()
season = int(g.season.max())
cur = g[g.season == season]
ts = D.team_seasons()
t = ts[ts.season == season].sort_values(["win_pct", "diff_g"], ascending=False)
ps = D.player_seasons()
ps = ps[ps.season == season]
k = st.columns(4)
with k[0]:
    P.stat_card("Latest season", str(season), sub=f"{len(cur)} D1 games · {len(D.teams_in(season))} teams")
with k[1]:
    P.stat_card("Seasons covered", f"{g.season.nunique()}", sub=f"scores {g.season.min()}-{season} · box scores 2013-{season}")
with k[2]:
    P.stat_card("Players", f"{D.player_games().pid.nunique():,}", sub=f"{len(D.player_games()):,} player-game lines")
with k[3]:
    gpg = (cur.hg + cur.ag).mean()
    prev = g[g.season == season - 1]
    P.stat_card("Goals per game", f"{gpg:.1f}", sub=f"{gpg - (prev.hg + prev.ag).mean():+.1f} vs {season - 1}")
fin = cur[cur.postseason & (cur.ncaa_round == 5)]
if len(fin):
    last = fin.iloc[-1]
    won = last.home if last.hg > last.ag else last.away
    lost = last.away if won == last.home else last.home
    st.markdown(f"<div class='stat-card' style='margin:.4rem 0 1rem 0'><div class='stat-label'>{season} national champion</div>"
                f"<div class='stat-value'>{logo(won, 30)} {team_name(won)}</div><div class='stat-sub'>beat {team_name(lost)} "
                f"{int(max(last.hg, last.ag))}-{int(min(last.hg, last.ag))} on {last.date:%b %d, %Y}</div></div>", unsafe_allow_html=True)
if len(t):
    P.section(f"{season} at a glance", "Best in D1 on each side of the ball.")
    tt = t[t.gp >= 8]
    picks = [("Best record", tt.iloc[0], lambda r: f"{int(r.w)}-{int(r.l)} · {r.diff_g:+.1f} goals/game"),
             ("Best offence", tt.sort_values("gf_g", ascending=False).iloc[0], lambda r: f"{r.gf_g:.1f} goals/game"),
             ("Best defence", tt.sort_values("ga_g").iloc[0], lambda r: f"{r.ga_g:.1f} goals allowed/game"),
             ("Best at the X", tt.sort_values("fo_pct", ascending=False).iloc[0], lambda r: f"faceoff {r.fo_pct:.1%}")]
    for c, (lab, r, f) in zip(st.columns(4), picks):
        with c:
            P.stat_card(lab, team_name(r.team), sub=f(r), team=r.team)
board, _ = D.ratings()
b = board[(board.season == season) & (board.gp >= 8)].sort_values("par_g", ascending=False)
if len(b):
    P.section(f"Top players of {season}", "By PAR: goals added per game above a replacement player at the same position (8+ games).")
    for c, r in zip(st.columns(5), b.head(5).itertuples()):
        tm = r.team.split("/")[-1]
        c.markdown(f"<div class='stat-card' style='text-align:center'><div style='display:flex;justify-content:center'>{logo(tm, 48)}</div>"
                   f"<div style='font-weight:700;margin-top:6px'>{r.name}</div><div class='stat-sub'>{team_name(tm)} · "
                   f"{D.POS_NAME.get(r.role, r.role)}<br><b>{r.par_g:+.2f} PAR/g</b></div></div>", unsafe_allow_html=True)
    P.link_to("ratings", "Full player ratings")
if len(ps):
    P.section(f"{season} leaders")
    gs = D.goalie_seasons()
    gs = gs[(gs.season == season) & (gs["min"] >= 400)]
    fo = ps[ps.foa >= 100]
    lead = [("Points", ps, "pts", "{:.0f}"), ("Goals", ps, "g", "{:.0f}"), ("Assists", ps, "a", "{:.0f}"),
            ("Ground balls", ps, "gb", "{:.0f}"), ("Faceoff % (100+)", fo, "fo_pct", "{:.1%}"), ("Save % (400+ min)", gs, "sv_pct", "{:.3f}")]
    for c, (lab, df, col, fmt) in zip(st.columns(6), lead):
        top = df.sort_values(col, ascending=False).head(3)
        with c:
            P.leader_card(lab, [(r.team.split("/")[-1], r.name, fmt.format(getattr(r, col))) for r in top.itertuples()])
    P.link_to("leaderboards", "All leaderboards")
P.section("Find what you need")
DEST = [("How good is this player?", "players", "Player profiles", "Career, season and game log, PAR and ranks at his position."),
        ("Who are the best players?", "ratings", "Player ratings (PAR)", "One value scale for every position."),
        ("How does the season look?", "league", "League overview", "Standings by conference, offence vs defence, tempo."),
        ("How good is this team?", "teams", "Team profiles", "Results, roster production, ranks, splits and history."),
        ("How does a team play?", "styles", "Team styles", "Pace, shooting, faceoffs, clearing, rides, extra-man."),
        ("Who wins this matchup?", "matchup", "Matchup history", "Head-to-head results and stat edges."),
        ("Who leads D1?", "leaderboards", "Leaderboards", "Every count and rate stat by season and position."),
        ("How did a game go?", "game", "Game Center", "Box score, team stats, scoring by quarter and scoring flow."),
        ("Goalies and faceoff men?", "specialists", "Goalies & faceoffs", "Save %, saves above average, faceoff men.")]
cols = st.columns(3)
for i, (q, key, lab, body) in enumerate(DEST):
    with cols[i % 3]:
        P.nav_card(q, body)
        P.link_to(key, lab)
