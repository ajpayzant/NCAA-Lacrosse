"""Tewaaraton Award history: every men's winner, with his season stats and where he ranked (box-score seasons)."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from analytics import data as D
from analytics import page as P
from ncaa import awards as AW

P.init_page("Tewaaraton Award", "College lacrosse's player of the year: every men's winner since 2001, his season, and "
            "where he ranked that year", kicker="Players")

W = AW.winners()
board, _ = D.ratings()
ps = D.player_seasons()
ts = D.team_seasons(False)
tsp = D.team_seasons(True)
g = D.games()


def ncaa_finish(team: str, season: int) -> str:
    x = g[(g.season == season) & g.postseason & ((g.home == team) | (g.away == team))]
    if x.empty:
        return "Did not make it" if season >= 2013 else ""
    last = x.sort_values("date").iloc[-1]
    won = (last.hg > last.ag) == (last.home == team)
    rnd = int(last.ncaa_round) if pd.notna(last.ncaa_round) else 0
    if rnd == 5:
        return "Champion" if won else "Runner-up"
    return {4: "Final Four", 3: "Quarterfinal", 2: "First round", 1: "Play-in"}.get(rnd, "NCAA")


def ncaa_finish_safe(team, season):
    return ncaa_finish(team, season) if season >= 2013 else ""


rows = []
for r in W.itertuples():
    row = dict(season=r.season, name=r.name, team=r.team, pos=r.pos, cls=r.cls)
    pid = AW.find_pid(board, r.season, r.name, r.team) if r.season in set(board.season) else None
    row["ncaa"] = ncaa_finish_safe(r.team, r.season)
    # games the team actually played that season (scoreboard) vs games we hold a box score for
    tg_all = g[(g.season == r.season) & ((g.home == r.team) | (g.away == r.team)) & g.hg.notna()]
    row["team_gp"] = len(tg_all)
    if len(tg_all) >= 8:                 # a couple of scoreboard games (2013): no record shown
        w_ = ((tg_all.hg > tg_all.ag) == (tg_all.home == r.team)).sum()
        row["team_rec"] = f"{int(w_)}-{int(len(tg_all) - w_)}"
        row["team_wp"] = w_ / len(tg_all)
    if pid is not None and int(board[(board.season == r.season) & (board.pid == pid)].gp.iat[0]) < 8:
        pid = None                    # a game or two of box scores (2012-13): not his season, leave stats blank
    if pid is not None:
        b = board[(board.season == r.season) & (board.pid == pid)].iloc[0]
        s = ps[(ps.season == r.season) & (ps.pid == pid)]
        season_ps = ps[(ps.season == r.season) & (ps.gp >= 6)]
        row |= dict(pid=pid, gp=int(b.gp), g=int(b.g), a=int(b.a), pts=int(b.g + b.a), ppg=(b.g + b.a) / b.gp,
                    par_g=float(b.par_g), par_rank=int(b["rank"]))
        if len(s):
            row["pts_rank"] = int((season_ps.pts > s.pts.iat[0]).sum()) + 1
            row["ppg_rank"] = int((season_ps.pts_g > s.pts_g.iat[0]).sum()) + 1
            row["gb"], row["ct"] = int(s.gb.iat[0]), int(s.ct.iat[0])
    rows.append(row)
H = pd.DataFrame(rows).sort_values("season", ascending=False).reset_index(drop=True)
H["partial"] = H.get("gp", pd.Series(np.nan, index=H.index)) < 0.75 * H.team_gp
has = H.dropna(subset=["pts_rank"])
has_full = has[~has.partial]

# ---- summary cards
k = st.columns(4)
with k[0]:
    P.stat_card("Winners", f"{W.name.nunique()}", sub=f"{len(W)} awards, {W.season.min()}–{W.season.max()} (none in 2020)")
with k[1]:
    att = (W.pos == "A").mean()
    P.stat_card("Attackmen", f"{att:.0%}", sub=f"midfield {(W.pos == 'M').mean():.0%} · defence {(W.pos == 'D').mean():.0%}")
with k[2]:
    top_sch = W.team.value_counts()
    P.stat_card("Most winners", D.team_name(top_sch.index[0]), sub=f"{top_sch.iat[0]} awards", team=top_sch.index[0])
with k[3]:
    if len(has):
        P.stat_card("Top-3 in D1 points per game", f"{(has.ppg_rank <= 3).sum()} of {len(has)}",
                    sub=f"seasons with box scores · team made the NCAA tournament {(has.ncaa != 'Did not make it').mean():.0%}")

tabs = st.tabs(["Winners", "Where they ranked", "Schools", "Who wins it"])
with tabs[0]:
    out = pd.DataFrame({"tm": H.team, "Season": H.season, "Winner": H.name, "Class": H.cls, "Team": H.team.map(D.team_name),
                        "Pos": H.pos, "GP": [f"{int(a)} of {int(b)}" if pd.notna(a) and p_ else (str(int(a)) if pd.notna(a) else "")
                                             for a, b, p_ in zip(H.get("gp"), H.team_gp, H.partial)], "G": H.get("g"), "A": H.get("a"), "PTS": H.get("pts"),
                        "PTS/G": H.get("ppg"), "Record (incl. NCAA)": H.get("team_rec").fillna(""), "NCAA": H.ncaa.fillna(""),
                        "PAR/g": H.get("par_g")})
    cfg = {"Season": st.column_config.NumberColumn(format="%d", width="small"),
           "PTS/G": st.column_config.NumberColumn(format="%.2f"),
           "Class": st.column_config.TextColumn(width="small", help="Class year when he won (Gr = graduate / 5th year)"),
           "PAR/g": st.column_config.NumberColumn(format="%.2f", help="Goals added per game above replacement (Player ratings)"),
           "GP": st.column_config.TextColumn(help="Games with a box score. 'x of y': the archive is missing some of his team's "
                                               "games that season, so his totals are short (points per game still holds)"),
           **{c: st.column_config.NumberColumn(format="%d") for c in ("G", "A", "PTS")}}
    fmt = {"G": "{:.0f}", "A": "{:.0f}", "PTS": "{:.0f}", "PTS/G": "{:.2f}", "PAR/g": "{:+.2f}"}
    for c_, f_ in fmt.items():                 # pre-box-score seasons: blank cells rather than "None"
        out[c_] = [f_.format(v) if pd.notna(v) else "" for v in pd.to_numeric(out[c_], errors="coerce")]
        cfg[c_] = st.column_config.TextColumn(c_, help=(cfg.get(c_) or {}).get("help") if isinstance(cfg.get(c_), dict) else None)
    ev = P.table(out, cfg, logo_team="tm", height=min(980, 35 * (len(out) + 1) + 3), on_select="rerun",
                 selection_mode="single-row", key="tew_tbl")
    if ev and ev.selection and ev.selection.rows:
        r = H.iloc[ev.selection.rows[0]]
        if pd.notna(r.get("pid")):
            P.link_to("players", f"Profile: {r['name']} ({r.season})", player=r.pid)
        else:
            st.caption(f"No box scores for {r['name']}'s {r.season} season in the data.")
    st.caption("Stats from the box scores we hold (2014+; some 2014-16 seasons are partial, shown as 'x of y' games); earlier "
               "winners show the award only. Team records come from the scoreboards (incl. NCAA games), which miss some 2014-16 games. Pick a row to open the player's profile. The 2014 award was shared by Albany's Lyle and "
               "Miles Thompson.")
    st.download_button("Download (CSV)", out.drop(columns="tm").to_csv(index=False), "tewaaraton_winners.csv", "text/csv",
                       key="tew_csv")

with tabs[1]:
    x = has.copy()
    rk = pd.DataFrame({"tm": x.team, "Season": x.season, "Winner": x.name, "Class": x.cls, "Pos": x.pos,
                       "D1 points rank": [("" if p_ else str(int(v))) for v, p_ in zip(x.pts_rank, x.partial)],
                       "Points/game rank": x.ppg_rank.astype(int),
                       "PAR rank": x.par_rank.astype(int), "Team win %": x.team_wp, "NCAA": x.ncaa})
    P.table(rk, {"Season": st.column_config.NumberColumn(format="%d", width="small"), "Team win %": P.PCT},
            logo_team="tm", height=35 * (len(rk) + 1) + 3)
    st.caption("Ranks among D1 players with 6+ games that season. Points rank is left blank where the archive is missing some "
               "of his games (totals short); points per game still compares fairly. PAR rank: overall Player ratings rank.")
    d = x.melt(id_vars=["season", "name"], value_vars=["ppg_rank", "par_rank"], var_name="m", value_name="rank")
    d["Measure"] = d.m.map({"ppg_rank": "D1 points per game", "par_rank": "PAR"})
    d["shown"] = d["rank"].clip(upper=60)
    st.altair_chart(alt.Chart(d).mark_circle(size=120).encode(
        x=alt.X("season:O", title=None), y=alt.Y("shown:Q", title="Rank that season (capped at 60)", scale=alt.Scale(reverse=True)),
        color=alt.Color("Measure:N", scale=alt.Scale(range=["#2a78d6", "#d9534f"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["season", "name", "Measure", "rank"]).properties(height=300), width="stretch")
    st.markdown(
        f"Winners were **top 3 in D1 points per game in {(x.ppg_rank <= 3).sum()} of {len(x)}** seasons and **top 3 by PAR in "
        f"{(x.par_rank <= 3).sum()}**. Voters reward points on a winning team: {(x.team_wp >= 0.7).mean():.0%} of winners' "
        f"teams won 70%+ of their games. The exceptions are a Maryland attackman with 81 points on a title team (Rambo, "
        "2017) and a defenseman (Shawn Lyght, 2026), whom no scoring stat ranks.")

with tabs[2]:
    sc = W.groupby("team").agg(n=("season", "size"), seasons=("season", lambda s: ", ".join(map(str, sorted(s)))),
                               players=("name", "nunique")).reset_index().sort_values(["n", "team"], ascending=[False, True])
    P.table(pd.DataFrame({"tm": sc.team, "School": sc.team.map(D.team_name), "Awards": sc.n, "Players": sc.players,
                          "Seasons": sc.seasons}), logo_team="tm", height=35 * (len(sc) + 1) + 3)
    pos = W.pos.map(D.POS_NAME).value_counts()
    st.caption("By position: " + " · ".join(f"{p} {n}" for p, n in pos.items()) + ".")
    cl = W.cls.replace("", np.nan).dropna().map({"Fr": "Freshman", "So": "Sophomore", "Jr": "Junior", "Sr": "Senior",
                                                 "Gr": "Graduate / 5th year"}).value_counts()
    st.caption("By class year: " + " · ".join(f"{p} {n}" for p, n in cl.items()) + " (no freshman has won it).")

with tabs[3]:
    st.markdown("""
**What the voting has rewarded.** Across the box-score era the winner is almost always one of the top scorers on a
team that wins a lot of games. A vote-share model on four things (points per game, the Projections model's player
rating, team win %, team rating), fitted on these seasons, gave the eventual winner an average of 29% at the end of
the regular season, with the winner in its top three in 11 of 13 cases. PAR did not add anything once points and team
success were in.

**Live prices** for the current season are on the Projections app's **Season › Tewaaraton** page.
""")
