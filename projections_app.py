"""NCAA men's lacrosse projections: Slate · Game · Props · Lineups · Player | Standings · NCAA tournament ·
Player totals · Teams | Results · Leaders · Team ratings | History · How it works.

    streamlit run projections_app.py

Every game is simulated from the active lineups: the team's last game's players who are still on the roster (or,
before the season, the roster's best players by position), plus any saved overrides.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "projections"))
st.set_page_config(page_title="NCAA Lacrosse Projections", page_icon="data:image/png;base64," + __import__("base64").b64encode((Path(__file__).resolve().parent / "assets" / "ncaa_icon.png").read_bytes()).decode(), layout="wide")
import core as C  # noqa: E402
import ui  # noqa: E402
from core import (ACT, COLOR, LONG, LONG_POS, MUTED, PROJ, SHORT, abbr, american, conf_name, esc, fresh, ge,  # noqa: E402
                  odds_mode, pct_cols, team_name)

C.setup()


def sidebar_common(odds=True, past=False):
    if odds:
        C.odds_toggle()
    if past:
        C.past_toggle()
    C.sidebar_status()


def logo_title(t, px=34, size="1.35rem"):
    st.html(f"<div style='display:flex;align-items:center;gap:10px;font-size:{size};font-weight:700;margin:4px 0 2px'>"
            f"{C.logo(t, px)}{esc(team_name(t))}</div>")


# ================================================================ TODAY
def page_slate():
    day = C.pick_day()
    sidebar_common(past=True)
    games = C.schedule()
    games = games[(games.date == pd.Timestamp(day)) & games.both_d1]
    ui.header(f"Slate · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=C.day_kicker(day),
              sub=f"{len(games)} D1 game{'s' * (len(games) != 1)} · every active player, simulated {C.N_SIMS:,} times",
              meta=fresh())
    if games.empty:
        st.info("No D1 games on this date.")
        return
    q = st.text_input("Find a team", placeholder="Team name", key="sl_team_q")
    prs, cards = [], []
    for r, pr in C.day_projections(day):
        if q and q.lower() not in (team_name(r.home) + " " + team_name(r.away)).lower():
            continue
        prs.append(pr)
        when = ui.et(r.start, "%I:%M %p ET").lstrip("0") if pd.notna(r.start) else "time TBA"
        t = f"{abbr(r.away)} {'vs' if r.neutral else '@'} {abbr(r.home)} · {when}"
        if any(pr["lineups"][x]["source"] == "override" for x in (r.home, r.away)):
            t += " · your lineup"
        right = f"Final {int(r.ag)}–{int(r.hg)}" if r.final else ""
        cards.append((r.key, C.board_html(pr, small=True, title=t, right=right)))
    for i in range(0, len(cards), 2):
        cols = ui.flow(2, 520, key=f"slate{i}")
        for c, (gk, h) in zip(cols, cards[i:i + 2]):
            with c:
                st.html(ui.CSS + C.BOARD_CSS + h)
                if st.button("Open game", key=f"open_{gk}", type="tertiary", icon=":material/arrow_forward:"):
                    st.session_state.goto_game = gk
                    st.switch_page(PAGES["game"])
    if not prs:
        return
    p = pd.concat([x["players"] for x in prs], ignore_index=True)
    tab_p, tab_g = st.tabs(["Players", "Goalies"])
    with tab_p:
        c1, c2, c3 = st.columns([2, 1.6, 1.2])
        teams = c1.multiselect("Teams", sorted(p.Team.unique()), format_func=team_name, placeholder="All teams", key="sl_teams")
        pos = c2.multiselect("Position", list(C.POS_ORDER)[:-1], placeholder="All", key="sl_pos")
        search = c3.text_input("Find player", placeholder="Name", key="sl_find")
        view = C.view_picker("slate_view")
        t = C.player_table(p)
        t = t[t.Team.isin(teams)] if teams else t
        t = t[t.Pos.isin(pos)] if pos else t
        if search:
            t = t[t.Player.str.contains(search, case=False, na=False)]
        t = t.sort_values(C.VIEWS[view][0], ascending=False)
        C.show(t, view, height=min(760, ui.fit_height(len(t))))
        st.caption(f"{len(t)} players · click a column header to sort · oX.5 = true probability of the over (no margin).")
        st.download_button("Download all columns (CSV)", t.drop(columns="player").to_csv(index=False),
                           f"ncaa_lax_projections_{day}.csv", "text/csv")
    with tab_g:
        goalie_table(p)


def goalie_table(p: pd.DataFrame):
    g = p[p.Pos == "G"]
    if g.empty:
        st.info("No goalies projected.")
        return
    rows = []
    for r in g.itertuples():
        lad = r.sv_lad if isinstance(r.sv_lad, list) else (json.loads(r.sv_lad) if isinstance(r.sv_lad, str) else None)
        if not lad:
            continue
        line = float(np.argmin([abs(x - 0.5) for x in lad]) + 0.5)
        po = ge(lad, int(line + 0.5))
        d = {" ": C.LOGO[r.Team], "Team": abbr(r.Team), "Goalie": r.Player, "Vs": abbr(r.Opp), "Save % rating": r.sv_pct,
             "Proj saves": r.sv, "Proj GA": r.ga, "Shots on goal faced": r.sf, "Line": line,
             f"Over": po, "Under": 1 - po}
        for k in (-3, -2, 2, 3):
            d[f"o{line + k:g} SV"] = ge(lad, int(line + 0.5 + k))
        rows.append(d)
    t = pd.DataFrame(rows)
    pc = ["Over", "Under"] + [c for c in t.columns if c.endswith(" SV")]
    t, cfg = pct_cols(t, pc)
    cfg |= {" ": st.column_config.ImageColumn(" ", width=32), "Save % rating": st.column_config.NumberColumn(format="%.3f"),
            "Proj saves": st.column_config.NumberColumn(format="%.1f"), "Proj GA": st.column_config.NumberColumn(format="%.1f"),
            "Shots on goal faced": st.column_config.NumberColumn(format="%.1f"), "Line": st.column_config.NumberColumn(format="%.1f")}
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
    st.caption("Saves = opponent shots on goal − goals allowed, from the same simulation as the game lines. Line = the "
               "half-point line closest to 50/50. Change the starter or his save % on Lineups.")


def team_panel(team: str, pr: dict, side: str):
    lu = pr["lineups"][team]
    tp = pr["players"][pr["players"].Team == team]
    logo_title(team)
    pills = ui.pill(C.LINEUP_SOURCE.get(lu["source"], lu["source"]), "amber" if lu["source"] == "override" else "grey")
    pills += ui.pill(f"G {lu['goalie_name']} · {lu['goalie_sv']:.3f}")
    pills += ui.pill(f"FO {lu['fo']:.0%}")
    if lu.get("att_adj") or lu.get("def_adj"):
        pills += ui.pill("Team adjustments", "amber")
    st.markdown(pills, unsafe_allow_html=True)
    if lu.get("inactive"):
        st.caption("Inactive: " + ", ".join(map(str, lu["inactive"])))
    a, b, c, d = st.columns(4)
    mu = pr["mu_h"] if side == "home" else pr["mu_a"]
    a.metric("Goals", f"{mu:.1f}", help="Projected goals (expected, before overtime)")
    b.metric("Shots", f"{pr['team'][side]['sh']:.0f}", help=f"On goal: {pr['team'][side]['sog']:.0f}")
    c.metric("Faceoff wins", f"{pr['team'][side]['fow']:.0f}")
    d.metric("Ground balls", f"{tp.gb.sum():.0f}")


def actual_box(game_id) -> pd.DataFrame:
    pg = C.tables()["player_games"]
    return pg[pg.game_id == game_id]


def page_game():
    day = C.pick_day()
    row, home, away, neutral = C.pick_game(day)
    sidebar_common(past=True)
    pr = C.project(day, row, home, away, neutral)
    p = pr["players"]
    if row is not None:
        sub = ui.et(row.start) if pd.notna(row.start) else f"{pd.Timestamp(day):%a %b %d} · time TBA"
        if row.final:
            sub += f" · Final: {team_name(away)} {int(row.ag)} – {team_name(home)} {int(row.hg)}"
        if neutral:
            sub += " · neutral site"
    else:
        sub = f"Custom matchup on {day}" + (" · neutral site" if neutral else "")
    ui.header(f"{team_name(away)} {'vs' if neutral else '@'} {team_name(home)}", kicker="Game", sub=esc(sub), meta=fresh())
    st.html(ui.CSS + C.BOARD_CSS + C.matchup_banner(away, home, pr, row) + C.board_html(pr))
    with st.expander("Alternate totals, spreads and team totals"):
        C.alt_lines(pr)
    left, right = ui.flow(2, 380, gap="large", key="gpanels")
    with left:
        team_panel(away, pr, "away")
    with right:
        team_panel(home, pr, "home")
    st.divider()
    team = st.segmented_control("Team", [away, home], default=away, key=f"gv_{day}_{home}_{away}", format_func=team_name,
                                help="Which team the Players table and Edit lineup tab show") or away
    tabs = st.tabs(["Players", "Goalies", "Chart", "Projected vs actual", "Box score", "Matchup history", "Edit lineup"])
    with tabs[0]:
        view = C.view_picker("game_view")
        t = C.player_table(p[p.Team == team])
        C.show(t, view, height=ui.fit_height(len(t)))
        st.caption("oX.5 = true probability of the over · change who plays and player ratings on Edit lineup.")
    with tabs[1]:
        goalie_table(p)
    with tabs[2]:
        stat = st.segmented_control("Stat", ["pts", "g", "a", "sh", "gb", "ct", "fow"], format_func=lambda s: SHORT[s],
                                    default="pts", key="g_stat") or "pts"
        ch = p[p.Pos != "G"][["Team", "Player", "Pos", stat]].rename(columns={stat: "val"}).nlargest(20, "val")
        ch["Team"] = ch.Team.map(team_name)
        import altair as alt
        bar = alt.Chart(ch).mark_bar(cornerRadiusEnd=3, height=14).encode(
            y=alt.Y("Player:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("val:Q", title=f"Projected {LONG[stat].lower()}"),
            color=alt.Color("Team:N", scale=alt.Scale(domain=[team_name(away), team_name(home)],
                                                      range=[COLOR.get(away, ACT), COLOR.get(home, PROJ)]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Player", "Team", "Pos", alt.Tooltip("val:Q", title=SHORT[stat], format=".2f")])
        text = bar.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("val:Q", format=".2f"), color=alt.value(MUTED))
        st.altair_chart((bar + text).properties(height=20 * len(ch) + 50), width="stretch")
        st.caption("Top 20 in the game, both teams.")
    final_ok = row is not None and row.final and pd.notna(row.game_id) and len(actual_box(int(row.game_id)))
    with tabs[3]:
        if not final_ok:
            st.info("Shown once the game is final and its box score is in.")
        else:
            proj_vs_actual(pr, int(row.game_id), row)
    with tabs[4]:
        if not final_ok:
            st.info("Shown once the game is final and its box score is in.")
        else:
            box_score(int(row.game_id), home, away)
    with tabs[5]:
        matchup_history(home, away)
    with tabs[6]:
        lineup_editor(day, row, team, pr)


def proj_vs_actual(pr, game_id, row):
    p = pr["players"]
    box = actual_box(game_id)
    a, b, c = st.columns(3)
    mk = pr["markets"]
    hw = row.hg > row.ag
    right = (mk["p_home"] > .5) == hw
    a.metric("Model winner", f"{abbr(row.home if mk['p_home'] > .5 else row.away)} {max(mk['p_home'], 1 - mk['p_home']):.0%}",
             delta="correct" if right else "wrong", delta_color="normal" if right else "inverse")
    b.metric("Total", f"{int(row.hg + row.ag)} (proj {mk['exp_total']:.1f})")
    c.metric("Margin (home)", f"{int(row.hg - row.ag):+d} (proj {mk['exp_margin']:+.1f})")
    stats = ["pts", "g", "a", "sh", "gb", "ct", "fow"]
    act = box.drop_duplicates("pid").set_index("pid").assign(pts=lambda x: x.g + x.a)
    sk = p[p.Pos != "G"].copy()
    cmp = sk[["Team", "Pos", "Player", "player"] + stats].copy()
    for s in stats:
        cmp[f"{SHORT[s]} act"] = cmp.player.map(pd.to_numeric(act[s], errors="coerce"))
    cmp = cmp.rename(columns={s: f"{SHORT[s]} proj" for s in stats})
    cmp["Team"] = cmp.Team.map(abbr)
    cols = ["Team", "Pos", "Player"] + [f"{SHORT[s]} {k}" for s in stats for k in ("proj", "act")]
    st.dataframe(cmp[cols], hide_index=True, width="stretch", height=ui.fit_height(len(cmp)),
                 column_config={c: st.column_config.NumberColumn(format="%.1f" if c.endswith("proj") else "%d") for c in cols[3:]})
    src = pr["lineups"][pr["home"]]["source"]
    st.caption("Projection made with games before this date" + (" and the players who played." if src == "actual" else
               " and the lineup the model projected (switch in the sidebar)."))
    g = p[p.Pos == "G"]
    gk = box[box.g_sec > 0].drop_duplicates("pid").set_index("pid")
    if len(g):
        st.dataframe(pd.DataFrame({"Team": g.Team.map(abbr), "Goalie": g.Player, "Proj saves": g.sv.round(1),
                                   "Saves": g.player.map(gk.sv), "Proj GA": g.ga.round(1), "GA": g.player.map(gk.ga)}),
                     hide_index=True, width="stretch")


BOX_COLS = {"name": "Player", "pos": "Pos", "g": "G", "a": "A", "pts": "PTS", "sh": "Sh", "sog": "SOG", "gb": "GB",
            "to": "TO", "ct": "CT", "fo": "FO", "pen": "Pen"}


def box_score(game_id, home, away):
    box = actual_box(game_id).copy()
    box["pts"] = box.g + box.a
    box["fo"] = np.where(box.foa > 0, box.fow.astype(int).astype(str) + "-" + box.foa.astype(int).astype(str), "")
    tg = C.tables()["team_games"]
    t2 = tg[tg.game_id == game_id].set_index("team")
    if len(t2) == 2:
        rows = []
        for lab, f in [("Goals", lambda r: r.gf), ("Shots", lambda r: r.sh), ("On goal", lambda r: r.sog),
                       ("Ground balls", lambda r: r.gb), ("Faceoffs", lambda r: f"{int(r.fow)}-{int(r.foa)}" if r.foa else "—"),
                       ("Clears", lambda r: f"{int(r.clr)}/{int(r.clr_att)}" if r.clr_att else "—"),
                       ("Turnovers", lambda r: r.to), ("Caused TO", lambda r: r.ct),
                       ("Extra-man", lambda r: f"{int(r.emo_g)}/{int(r.emo_att)}" if r.emo_att else "—"), ("Saves", lambda r: r.sv)]:
            rows.append({"": lab, abbr(away): str(f(t2.loc[away])).replace(".0", ""), abbr(home): str(f(t2.loc[home])).replace(".0", "")})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    c1, c2 = ui.flow(2, 520, key=f"box{game_id}")
    for col, t in ((c1, away), (c2, home)):
        with col:
            logo_title(t, 26, "1.1rem")
            b = box[(box.team == t) & (box.g_sec == 0)].sort_values(["pts", "g", "gb"], ascending=False)
            st.dataframe(b[list(BOX_COLS)].rename(columns=BOX_COLS), hide_index=True, width="stretch",
                         height=ui.fit_height(len(b)))
            gb = box[(box.team == t) & (box.g_sec > 0)].copy()
            gb["MIN"] = (gb.g_sec / 60).round(0).astype(int)
            gb["SV%"] = (gb.sv / (gb.sv + gb.ga).replace(0, np.nan)).round(3)
            st.dataframe(gb[["name", "MIN", "sv", "ga", "SV%"]].rename(columns={"name": "Goalie", "sv": "SV", "ga": "GA"}),
                         hide_index=True, width="stretch")


def matchup_history(home, away):
    g = C.tables()["games"]
    m = g[((g.home == home) & (g.away == away)) | ((g.home == away) & (g.away == home))].sort_values("date", ascending=False)
    if m.empty:
        st.info("These teams haven't met since 2013.")
        return
    recent = m[m.season >= m.season.max() - 3]
    w_h = int(((recent.home == home) & (recent.hg > recent.ag)).sum() + ((recent.away == home) & (recent.ag > recent.hg)).sum())
    a, b, c = st.columns(3)
    a.metric(f"{abbr(home)} record vs {abbr(away)} (last 4 seasons)", f"{w_h}-{len(recent) - w_h}")
    gf = np.where(recent.home == home, recent.hg, recent.ag).mean()
    ga = np.where(recent.home == home, recent.ag, recent.hg).mean()
    b.metric("Avg score", f"{abbr(home)} {gf:.1f} – {ga:.1f} {abbr(away)}")
    c.metric("Avg total", f"{(recent.hg + recent.ag).mean():.1f}")
    st.dataframe(pd.DataFrame({"Date": m.date.dt.strftime("%Y-%m-%d"), "Season": m.season,
                               "Game": m.away.map(team_name) + np.where(m.neutral, " vs ", " @ ") + m.home.map(team_name),
                               "Score": m.ag.astype(int).astype(str) + " – " + m.hg.astype(int).astype(str) + np.where(m.ot, " OT", ""),
                               "NCAA tournament": np.where(m.postseason, "✓", "")}).head(30), hide_index=True, width="stretch")
    st.caption("Context only: head-to-head results don't feed the model beyond each team's ratings.")


# ---------------------------------------------------------------- lineup editor (Game > Edit lineup, Lineups page)
OVERRIDE_HELP = """
**You change the model's inputs, not its answers.** Every projection starts from *ratings*: what a player does per
game against an average opponent, how good each team is, and each goalie's save %. The model then applies the
opponent, its goalie and faceoff man, and home field to turn those ratings into this game's numbers.

**Roster:** who is active (tick **Active**) and the starting goalie. A college team usually plays 20-24 field players
in a game. The default is the team's last game, keeping only players still on the current roster and refilling from
the roster by position; before the season it is the roster's best-rated players by position.

**Player ratings** (per game, real units), only the ones that drive each role:
- **Attack / midfield:** **Shots/G** and **Shooting %** (goals = shots × shooting %; finishing barely repeats, so the
  model pulls it toward the position average), **Assists/G**.
- **Faceoff:** **FO win %** against an average faceoff man (the matchup is applied on top) and **Draws/G**.
- **Defence, LSM, SSDM:** **GB/G** (ground balls) and **CT/G** (caused turnovers).
- **Goalie:** **save %** moves his saves and how many goals the opponent scores.

**Team adjustments** in goals: **Attack +1** = one more goal for this team; **Defence −1** = one fewer goal for the
opponent. Use these for what ratings can't see (an injury to a star whose replacement is unknown, weather, a system change).

Goals and assists are shared: the team scores what its ratings say, and a higher scoring rating gives that player a
bigger share. **Save** stores the changes (shared gist on the cloud app, this computer locally); they drive every
page. Season-long changes (transfers, players out for the year) live in Season › Teams.
"""

RATING_COLS = {  # column -> (rating key, scale, min, max, roles)
    "Shots/G": ("sh", 1, 0.0, 15.0, {"A", "M", "SSDM", "LSM", "D", "FO"}),
    "Shooting %": ("shp", 100, 0.0, 70.0, {"A", "M", "SSDM", "LSM", "D", "FO"}),
    "Assists/G": ("a", 1, 0.0, 6.0, {"A", "M", "SSDM", "LSM", "D", "FO"}),
    "GB/G": ("gb", 1, 0.0, 15.0, {"A", "M", "SSDM", "LSM", "D", "FO"}),
    "CT/G": ("ct", 1, 0.0, 5.0, {"A", "M", "SSDM", "LSM", "D", "FO"}),
    "FO win %": ("fo_pct", 100, 0.0, 100.0, {"FO"}),
    "Draws/G": ("foa", 1, 0.0, 40.0, {"FO"}),
}


def lineup_editor(day: str, row, team: str, pr: dict):
    c = C.ctx(day)
    ov = json.loads(json.dumps(C.overrides()))
    tov = ov.setdefault("teams", {}).setdefault(team, {})
    with st.expander("How lineups and ratings work", icon=":material/help:"):
        st.markdown(OVERRIDE_HELP)
    base = c.lineup(team, {"season": ov.get("season", {})})
    cur = pr["lineups"][team]
    active_now = set(pr["players"][(pr["players"].Team == team) & (pr["players"].Pos != "G")].player)
    ro = c.roster(ov)
    ro = ro[ro.team == team]
    yr = C.class_map()
    pool = list(dict.fromkeys(list(active_now) + [p for p in ro[ro.pos != "G"].pid]))
    r = c.player_table(pool, ov.get("season", {}).get("pos"))
    pov = ov.setdefault("players", {})
    tonight = pr["players"].set_index("player").pts
    t = pd.DataFrame({"Active": [p in active_now for p in pool], "Player": r["name"].to_numpy(), "Pos": r.pos.to_numpy(),
                      "Class": [yr.get(p, "") for p in pool]}, index=pool)
    for col, (key, scale, lo, hi, roles) in RATING_COLS.items():
        t[col] = [round(scale * float(pov.get(p, {}).get(key, r.loc[p, key])), 1 if scale == 100 else 2) for p in pool]
    t["Model pts/G"] = r.pts.round(2).to_numpy()
    t["This game pts"] = [round(tonight.get(p, np.nan), 2) for p in pool]
    t["GP (3 yrs)"] = r.gp.fillna(0).astype(int).to_numpy()
    t = t.sort_values(["Active", "Pos", "Model pts/G"], ascending=[False, True, False],
                      key=lambda s: s.map(C.POS_ORDER) if s.name == "Pos" else s)
    st.markdown("#### Make changes")
    tab_r, tab_g, tab_t = st.tabs(["Roster & player ratings", "Starting goalie", "Team strength"])
    with tab_r:
        group = st.segmented_control("Ratings shown", ["Scoring", "Faceoffs", "Defence & possession"], default="Scoring",
                                     key=f"lu_grp_{team}_{day}") or "Scoring"
        show_cols = {"Scoring": ["Shots/G", "Shooting %", "Assists/G"], "Faceoffs": ["FO win %", "Draws/G"],
                     "Defence & possession": ["GB/G", "CT/G"]}[group]
        tv = t[["Active", "Player", "Pos", "Class"] + show_cols + ["Model pts/G", "This game pts", "GP (3 yrs)"]]
        if group == "Faceoffs":
            tv = tv[(tv.Pos == "FO") | (t["Draws/G"] >= 3)]
        st.caption("Tick **Active** to play or rest a player. Edit a rating to override the model for this player "
                   "(applies to every game). Press Save to apply.")
        with st.form(f"lu_form_{team}_{day}_{group}", border=False):
            cfg = {"Active": st.column_config.CheckboxColumn("Active", width=60, pinned=True),
                   "Player": st.column_config.TextColumn(pinned=True, width=160),
                   "Pos": st.column_config.TextColumn(width=50, help=C.POS_HELP), "Class": st.column_config.TextColumn(width=50),
                   "This game pts": st.column_config.NumberColumn(help="This game's projection with current saved changes"),
                   "Model pts/G": st.column_config.NumberColumn(help="Rating against an average opponent")}
            for col in show_cols:
                _, scale, lo, hi, _ = RATING_COLS[col]
                cfg[col] = st.column_config.NumberColumn(format="%.1f" if scale == 100 else "%.2f", min_value=lo, max_value=hi)
            ed = st.data_editor(tv, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(tv))),
                                disabled=["Player", "Pos", "Class", "Model pts/G", "This game pts", "GP (3 yrs)"],
                                column_config=cfg, key=f"ed_{team}_{day}_{group}")
            go = st.form_submit_button("Save roster & ratings", type="primary", icon=":material/save:")
        st.caption(f"Active field players: **{int(t.Active.sum())}** (typical 20-24).")
        if go:
            ed.index = tv.index
            act = t.Active.copy()
            act.loc[ed.index] = ed.Active
            want = set(act.index[act])
            auto = set(base["players"])
            tov["inactive"] = sorted(auto - want)
            tov["active"] = sorted(want - auto)
            for p in ed.index:
                d = dict(pov.get(p, {}))
                for col in show_cols:
                    key, scale, *_ = RATING_COLS[col]
                    model = round(float(r.loc[p, key]) * scale, 1 if scale == 100 else 2)
                    v = float(ed.loc[p, col])
                    if abs(v - model) > 1e-6:
                        d[key] = v / scale
                    else:
                        d.pop(key, None)
                if d:
                    pov[p] = d
                else:
                    pov.pop(p, None)
            C.save_overrides(ov, f"{team_name(team)} lineup saved")
            st.rerun()
    with tab_g:
        gks = list(ro[ro.pos == "G"].pid)
        gks = sorted(set(gks) | ({cur["goalie"]} if cur.get("goalie") else set()), key=lambda g: -float(c.GR.wsf.get(g, 0)))
        if not gks:
            st.info("No goalies on the roster.")
        else:
            gv = ov.setdefault("goalie_sv", {})
            dflt = c.lg - 0.015
            lab = {g: f"{c.names.get(g, g)} · rating {c.GR.sv.get(g, dflt):.3f} · {int(c.GR.gp.get(g, 0) or 0)} GP (3 yrs)"
                   for g in gks}
            with st.form(f"g_form_{team}_{day}", border=False):
                gsel = st.selectbox("Starting goalie", gks, index=gks.index(cur["goalie"]) if cur.get("goalie") in gks else 0,
                                    format_func=lab.get)
                curv = float(gv.get(gsel, c.GR.sv.get(gsel, dflt)))
                newv = st.number_input(f"Save % rating (D1 average {c.lg:.3f}; model {c.GR.sv.get(gsel, dflt):.3f})",
                                       0.300, 0.750, curv, 0.001, format="%.3f")
                go = st.form_submit_button("Save goalie", type="primary", icon=":material/save:")
            if go:
                if gsel != base["goalie"]:
                    tov["goalie"] = gsel
                else:
                    tov.pop("goalie", None)
                if abs(newv - c.GR.sv.get(gsel, dflt)) > 5e-4:
                    gv[gsel] = round(newv, 3)
                else:
                    gv.pop(gsel, None)
                C.save_overrides(ov, f"{team_name(team)} goalie saved")
                st.rerun()
            st.caption("Save % is shrunk toward the D1 average (it repeats only partly). Every 0.010 of save % is worth "
                       "about a quarter of a goal against.")
    with tab_t:
        with st.form(f"t_form_{team}_{day}", border=False):
            a1, a2 = st.columns(2)
            att = a1.number_input("Attack (goals for, per game)", -6.0, 6.0, float(tov.get("att", 0.0)), 0.1, format="%.1f")
            dfn = a2.number_input("Defence (goals allowed, per game; negative = better)", -6.0, 6.0,
                                  float(tov.get("def", 0.0)), 0.1, format="%.1f")
            go = st.form_submit_button("Save team adjustments", type="primary", icon=":material/save:")
        if go:
            tov["att"], tov["def"] = att, dfn
            C.save_overrides(ov, f"{team_name(team)} adjustments saved")
            st.rerun()
    if st.button(f"Reset {team_name(team)} to the model", key=f"reset_{team}_{day}", icon=":material/restart_alt:",
                 help="Removes this team's active/inactive changes, goalie choice, team strength and player rating edits"):
        ov["teams"].pop(team, None)
        for p in pool:
            ov.get("players", {}).pop(p, None)
        for g in ro[ro.pos == "G"].pid:
            ov.get("goalie_sv", {}).pop(g, None)
        C.save_overrides(ov, f"{team_name(team)} reset")
        st.rerun()


LU_CSS = """<style>
.lu-sum {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:2px 0 14px;}
.lu-sum .k {border:1px solid var(--line); border-radius:10px; padding:9px 12px; background:var(--card);}
.lu-sum .k .l {font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2);}
.lu-sum .k .v {font-size:1.12rem; font-weight:700; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.lu-sum .k .s {font-size:.74rem; color:var(--ink2); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.lu-sum .k.warn {border-color:var(--amber-line); background:var(--amber-bg);}
.lu-sum .k.edit {border-color:var(--pill-line); background:var(--pill-bg);}
.lu-depth {display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:10px; margin-bottom:6px;}
.lu-col {border:1px solid var(--line); border-radius:10px; background:var(--card); overflow:hidden;}
.lu-col h5 {margin:0; padding:7px 12px; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2);
  background:var(--surf); border-bottom:1px solid var(--line); display:flex; justify-content:space-between;}
.lu-col .r {display:flex; align-items:center; gap:8px; padding:5px 12px; border-bottom:1px solid var(--line2); font-size:.86rem;}
.lu-col .r:last-child {border-bottom:none;}
.lu-col .r .n {flex:1; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--ink);}
.lu-col .r .x {font-variant-numeric:tabular-nums; color:var(--ink2); font-size:.8rem;}
.lu-col .r .tag {font-size:.66rem; font-weight:650; padding:1px 6px; border-radius:999px; border:1px solid var(--line);
  color:var(--ink2); background:var(--grey-bg);}
.lu-col .r .tag.ov {color:var(--pill-ink); background:var(--pill-bg); border-color:var(--pill-line);}
.lu-col .r .tag.new {color:var(--green-ink); background:var(--green-bg); border-color:var(--green-line);}
.lu-col .empty {padding:8px 12px; font-size:.82rem; color:var(--ink2);}
</style>"""


def _lu_row(name, right="", tags=()):
    t = "".join(f'<span class="tag {k}">{esc(v)}</span>' for k, v in tags)
    return f'<div class="r"><span class="n">{esc(name)}</span>{t}<span class="x">{esc(right)}</span></div>'


def lineup_overview(day, team, pr, c, ov):
    cur = pr["lineups"][team]
    P = pr["players"][pr["players"].Team == team]
    fp = P[P.Pos != "G"]
    tov = (ov.get("teams") or {}).get(team) or {}
    pov = ov.get("players") or {}
    xg = pr["mu_h"] if team == pr["home"] else pr["mu_a"]
    n_ov = len(tov.get("inactive") or []) + len(tov.get("active") or []) + sum(p in pov for p in fp.player) \
        + bool(tov.get("goalie")) + bool(tov.get("att")) + bool(tov.get("def"))
    cnt = fp.Pos.value_counts()
    tiles = [("Lineup", C.LINEUP_SOURCE.get(cur["source"], cur["source"]).split(",")[0], "", "edit" if cur["source"] == "override" else ""),
             ("Active", f"{len(fp)} field players", " · ".join(f"{cnt.get(k, 0)} {k}" for k in ["A", "M", "FO", "D"]),
              "warn" if not 17 <= len(fp) <= 28 else ""),
             ("Goalie", cur.get("goalie_name") or "?", f"save % rating {cur['goalie_sv']:.3f}", "edit" if tov.get("goalie") else ""),
             ("Faceoff", f"{cur['fo']:.0%}", "faceoff man's win % rating", ""),
             ("Projected goals", f"{xg:.1f}", f"vs {team_name(pr['away'] if team == pr['home'] else pr['home'])}", ""),
             ("Your changes", str(n_ov) if n_ov else "None", "saved overrides for this team" if n_ov else "pure model",
              "edit" if n_ov else "")]
    html_ = '<div class="lu-sum">' + "".join(
        f'<div class="k {k}"><div class="l">{esc(a)}</div><div class="v">{esc(b)}</div><div class="s">{esc(s_)}</div></div>'
        for a, b, s_, k in tiles) + "</div>"
    cols = []
    for poss, lab in ((("A",), "Attack"), (("M",), "Midfield"), (("FO",), "Faceoff"), (("SSDM", "LSM"), "Defensive midfield"),
                      (("D",), "Defence")):
        q = fp[fp.Pos.isin(poss)].sort_values("pts", ascending=False)
        right = (lambda r: f"{r.fow:.1f} FOW") if lab == "Faceoff" else (lambda r: f"{r.gb:.1f} GB" if lab in ("Defence", "Defensive midfield") else f"{r.pts:.1f} pts")
        rows = "".join(_lu_row(f"{r.Player}" + (f" ({r.Pos})" if len(poss) > 1 else ""), right(r),
                               ([("ov", "edited")] if r.player in pov else [])
                               + ([("new", "added")] if r.player in (tov.get("active") or []) else []))
                       for r in q.itertuples()) or '<div class="empty">None active</div>'
        cols.append(f'<div class="lu-col"><h5><span>{lab}</span><span>{len(q)}</span></h5>{rows}</div>')
    out = [_lu_row(c.names.get(p, "?"), "", [("ov", "inactive")]) for p in tov.get("inactive") or []]
    cols.append(f'<div class="lu-col"><h5><span>Inactive (your changes)</span><span>{len(out)}</span></h5>'
                f'{"".join(out) or "<div class=empty>Nobody</div>"}</div>')
    st.html(ui.CSS + LU_CSS + html_ + '<div class="lu-depth">' + "".join(cols) + "</div>")


def page_lineups():
    day = C.pick_day()
    row, home, away, neutral = C.pick_game(day)
    sidebar_common(past=True)
    pr = C.project(day, row, home, away, neutral, n_sims=4000)
    ui.header(f"Lineups · {team_name(away)} {'vs' if neutral else '@'} {team_name(home)}", kicker=C.day_kicker(day),
              sub="Who is active, the starting goalie and the ratings behind the projections. Saved changes drive every page.",
              meta=ui.pill("Saved to: " + ("shared gist" if C.store.backend() == "gist" else "this computer"), "grey"))
    if C.store.on_cloud() and C.store.backend() != "gist":
        st.warning("Saved overrides on Streamlit Cloud need the `gist_id` and `github_token` secrets, otherwise they are "
                   "lost when the app restarts.")
    st.html(ui.CSS + C.BOARD_CSS + C.matchup_banner(away, home, pr, row))
    side = st.segmented_control("Team", [away, home], default=away, key=f"lu_side_{day}_{home}_{away}",
                                format_func=lambda t: f"{team_name(t)} ({'away' if t == away else 'home'})"
                                + ("  ✎" if pr["lineups"][t]["source"] == "override" else ""),
                                label_visibility="collapsed") or away
    c = C.ctx(day)
    ov = json.loads(json.dumps(C.overrides()))
    lineup_overview(day, side, pr, c, ov)
    lineup_editor(day, row, side, pr)
    st.caption("Lineups simulates 4,000 times for speed; Game, Slate and Props use 10,000.")


# ---------------------------------------------------------------- Props
def page_props():
    day = C.pick_day()
    sidebar_common(past=True)
    ui.header(f"Props · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=C.day_kicker(day),
              sub="Every player on the date for one stat: balanced line, true over / under and every oX.5 rung",
              meta=fresh())
    prs = C.day_projections(day)
    if not prs:
        st.info("No D1 games on this date.")
        return
    p = pd.concat([pr["players"] for _, pr in prs], ignore_index=True)
    stats = ["pts", "g", "a", "sh", "sog", "gb", "ct", "fow", "sv"]
    stat = st.segmented_control("Stat", stats, format_func=lambda s: LONG[s], default="pts", key="pp_stat") or "pts"
    c1, c2, c3 = st.columns([2, 1.6, 1.2])
    teams = c1.multiselect("Teams", sorted(p.Team.unique()), format_func=team_name, placeholder="All teams", key="pp_teams")
    pos = c2.multiselect("Position", list(C.POS_ORDER)[:-1], placeholder="All", key="pp_pos", disabled=stat == "sv")
    search = c3.text_input("Find player", placeholder="Name", key="pp_find")
    q = p[p.Pos == "G"] if stat == "sv" else p[p.Pos != "G"]
    if stat == "fow":
        q = q[q.fow >= 1]
    if teams:
        q = q[q.Team.isin(teams)]
    if pos and stat != "sv":
        q = q[q.Pos.isin(pos)]
    if search:
        q = q[q.Player.str.contains(search, case=False, na=False)]
    rows = []
    cm = C.class_map()
    for r in q.itertuples():
        lad = getattr(r, f"{stat}_lad")
        lad = json.loads(lad) if isinstance(lad, str) else lad
        mean = getattr(r, stat)
        if not isinstance(lad, list) or mean < 0.05:
            continue
        line = float(np.argmin([abs(x - 0.5) for x in lad]) + 0.5) if max(lad) >= 0.5 else 0.5
        po = ge(lad, int(line + 0.5))
        d = {" ": C.LOGO[r.Team], "Team": abbr(r.Team), "Pos": r.Pos, "Player": r.Player, "Class": cm.get(r.player, ""), "Vs": abbr(r.Opp), "Proj": mean,
             "Line": line, "Over": po, "Under": 1 - po}
        ks = {"pts": range(1, 9), "g": range(1, 7), "a": range(1, 6), "sh": range(2, 12), "sog": range(1, 9),
              "gb": range(1, 10), "ct": range(1, 4), "fow": range(4, 26, 2), "sv": range(6, 22, 2)}[stat]
        for k in ks:
            d[f"o{k - 0.5:g}"] = ge(lad, k)
        rows.append(d)
    if not rows:
        st.info("No players.")
        return
    t = pd.DataFrame(rows).sort_values("Proj", ascending=False)
    ladder = [c for c in t.columns if c.startswith("o") and c[1:2].isdigit()]
    t = t[[c for c in t.columns if c not in ladder] + [c for c in ladder if t[c].max() >= 0.01]]
    ladder = [c for c in t.columns if c.startswith("o") and c[1:2].isdigit()]
    t, cfg = pct_cols(t, ["Over", "Under"] + ladder)
    cfg |= {" ": st.column_config.ImageColumn(" ", width=32, pinned=True),
            "Proj": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Line": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Player": st.column_config.TextColumn(pinned=True, width=160)}
    st.dataframe(t, hide_index=True, width="stretch", height=min(800, ui.fit_height(len(t))), column_config=cfg)
    st.caption(f"{len(t)} players · Line = half-point line closest to 50/50 · oX.5 = true probability of the over "
               f"({LONG[stat].lower()}). Team goals, assists and shots are split over the active lineup, so props agree "
               "with the game lines.")
    st.download_button("Download (CSV)", t.drop(columns=" ").to_csv(index=False), f"ncaa_lax_props_{stat}_{day}.csv", "text/csv")


# ---------------------------------------------------------------- Player
@st.cache_data(show_spinner=False)
def _player_index(v: str) -> pd.DataFrame:
    T = C._tables(v)
    pl = T["players"].set_index("pid")
    ro = T["rosters"].drop_duplicates("pid").set_index("pid")
    idx = pd.DataFrame({"name": pl.name, "pos": pl.pos, "last_team": pl.team, "last_season": pl.last_season})
    new = ro[~ro.index.isin(idx.index)]
    idx = pd.concat([idx, pd.DataFrame({"name": new.name, "pos": new.pos, "last_team": new.team, "last_season": np.nan})])
    idx["team_now"] = ro.team.reindex(idx.index)
    for c in ["num", "year", "height", "hometown", "prev_school", "pos_listed"]:
        idx[c] = ro[c].reindex(idx.index) if c in ro else None
    return idx


def page_player():
    day = C.pick_day()
    sidebar_common(past=True)
    idx = _player_index(C.ver())
    prs = C.day_projections(day)
    slate = pd.concat([pr["players"].assign(home=r.home, away=r.away) for r, pr in prs], ignore_index=True) if prs else pd.DataFrame()
    on = [p for p in (slate.sort_values(["Team", "Pos"]).player if len(slate) else []) if p in idx.index]
    cur = idx[idx.team_now.notna() & ~idx.index.isin(on)].sort_values("name").index.tolist()
    rest = idx[idx.team_now.isna()].sort_values("name").index.tolist()
    opts = on + cur + rest
    lab = {p: f"{idx.name.get(p, p)} · {idx.pos.get(p, '')} · "
              + (team_name(idx.team_now.get(p)) if isinstance(idx.team_now.get(p), str) else f"{team_name(idx.last_team.get(p, ''))} (former)")
              + ("" if p in on else " · no game") for p in opts}
    default = st.session_state.get("pl_pid") or (slate[slate.Pos != "G"].sort_values("pts", ascending=False).player.iloc[0] if len(slate) else opts[0])
    pid = st.sidebar.selectbox("Player", opts, index=opts.index(default) if default in opts else 0, format_func=lab.get,
                               help="Players in the date's games first; type to search")
    st.session_state["pl_pid"] = pid
    T = C.tables()
    me = idx.loc[pid]
    pos = me.pos if isinstance(me.pos, str) else "M"
    h = T["player_games"][T["player_games"].pid == pid].sort_values("date")
    goalie = pos == "G" or (len(h) and (h.g_sec > 0).mean() > 0.5)
    hb = h[h.date < pd.Timestamp(day)]
    row = slate[slate.player == pid].iloc[0] if pid in on else None
    team = me.team_now if isinstance(me.team_now, str) else me.last_team
    bits = [f"#{me.num}" if isinstance(me.num, str) and me.num else None,
            team_name(team) if isinstance(me.team_now, str) else f"last played for {team_name(team)}",
            LONG_POS.get(pos, pos), {"Fr": "Freshman", "So": "Sophomore", "Jr": "Junior", "Sr": "Senior", "Gr": "Graduate"}.get(me.year or ""),
            me.height if isinstance(me.height, str) and me.height else None,
            me.hometown if isinstance(me.hometown, str) and me.hometown else None]
    tiles = [(f"{pd.Timestamp(day):%a %b %d}", (f"{'vs' if row.Team == row.home else '@'} {abbr(row.away if row.Team == row.home else row.home)}")
              if row is not None else "No game", "")]
    cs = h[h.season == C.CURRENT_SEASON]
    tiles.append(("D1 games (2013+)", str(len(h)), f"{len(cs)} this season"))
    c = C.ctx(day)
    if goalie:
        tiles.append(("Save % rating", f"{c.GR.sv.get(pid, c.lg - .015):.3f}", f"D1 {c.lg:.3f}"))
    elif pid in c.RR.index:
        rr = c.RR.loc[pid]
        tiles.append(("Model pts/G", f"{rr.pts:.2f}", f"{rr.g:.2f} G · {rr.a:.2f} A"))
        if pos == "FO" or rr.foa > 5:
            tiles.append(("FO win % rating", f"{rr.fo_pct:.1%}", f"{rr.foa:.1f} draws/G"))
    else:
        tiles.append(("Model pts/G", f"{c.pri_player(pos).pts:.2f}", "no D1 games yet: position prior"))
    ui.player_header(me["name"], " · ".join(b for b in bits if b), None, tiles,
                     badge=C.logo(team, 18) if isinstance(team, str) else "")
    if row is not None:
        st.markdown("#### Matchup projection")
        if goalie:
            k = st.columns(4)
            k[0].metric("Saves", f"{row.sv:.1f}")
            k[1].metric("Goals allowed", f"{row.ga:.1f}")
            k[2].metric("Shots on goal faced", f"{row.sf:.1f}")
            k[3].metric("Save % rating", f"{row.sv_pct:.3f}")
            lad = row.sv_lad if isinstance(row.sv_lad, list) else json.loads(row.sv_lad)
            ks = list(range(int(max(row.sv - 6, 1)), int(row.sv + 7)))
            lt = pd.DataFrame([{f"o{k - .5:g} SV": ge(lad, k) for k in ks}])
            lt, cfg = pct_cols(lt, list(lt.columns))
            st.dataframe(lt, hide_index=True, width="stretch", column_config=cfg)
        else:
            show_stats = ["pts", "g", "a", "sh", "gb", "ct"] + (["fow"] if row.fow >= 1 else [])
            k = st.columns(len(show_stats))
            for i, s in enumerate(show_stats):
                last10 = hb[s].tail(10).mean() if s in hb and len(hb) else (hb.g.tail(10) + hb.a.tail(10)).mean() if s == "pts" and len(hb) else np.nan
                k[i].metric(LONG[s], f"{row[s]:.2f}", delta=f"{row[s] - last10:+.2f} vs last 10" if pd.notna(last10) else None,
                            delta_color="off")
            rungs = {"pts": (1, 2, 3, 4, 5), "g": (1, 2, 3, 4), "a": (1, 2, 3), "sog": (1, 2, 3, 4, 5)}
            if row.fow >= 1:
                rungs["fow"] = (8, 10, 12, 14, 16)
            for col, (s_, ks) in zip(ui.flow(len(rungs), 200, key="pladder"), rungs.items()):
                t_ = pd.DataFrame({LONG[s_]: [f"o{k - .5:g}" for k in ks], "True chance": [ge(row[f"{s_}_lad"], k) for k in ks]})
                t_, cfg_ = pct_cols(t_, ["True chance"])
                col.dataframe(t_, hide_index=True, width="stretch", column_config=cfg_, height=ui.fit_height(len(t_)))
    if h.empty:
        st.info("No D1 box scores for this player yet (freshman, transfer from outside D1, or before 2013).")
        return
    h = h.assign(pts=h.g + h.a)
    stats = ["sv", "ga"] if goalie else ["pts", "g", "a", "sh", "sog", "gb", "ct", "to", "fow", "foa"]
    t1, t2, t3, t4 = st.tabs(["Game log", "Season by season", "Chart", "Splits"])
    g = T["games"].set_index("game_id")
    with t1:
        lg = h.sort_values("date", ascending=False).head(60).copy()
        lg["Opp"] = [team_name(g.away.get(x) if g.home.get(x) == tm else g.home.get(x)) for x, tm in zip(lg.game_id, lg.team)]
        lg["H/A"] = ["vs" if g.home.get(x) == tm else "@" for x, tm in zip(lg.game_id, lg.team)]
        lg["Result"] = [(lambda hg, ag, home: ("W " if (hg > ag) == home else "L ") + (f"{hg:.0f}-{ag:.0f}" if home else f"{ag:.0f}-{hg:.0f}"))(
            g.hg.get(x), g.ag.get(x), g.home.get(x) == tm) for x, tm in zip(lg.game_id, lg.team)]
        lg["Team"] = lg.team.map(abbr)
        cols = ["date", "Team", "H/A", "Opp", "Result"] + stats
        if goalie:
            lg["SV%"] = (lg.sv / (lg.sv + lg.ga).replace(0, np.nan)).round(3)
            lg["MIN"] = (lg.g_sec / 60).round(0)
            cols += ["SV%", "MIN"]
        out = lg[cols].rename(columns={"date": "Date", "foa": "FOA", **{s: SHORT.get(s, s.upper()) for s in stats}})
        out["Date"] = pd.to_datetime(out.Date).dt.strftime("%Y-%m-%d")
        st.dataframe(out, hide_index=True, width="stretch", height=min(700, ui.fit_height(len(out))))
    with t2:
        if goalie:
            ss = h.groupby("season").agg(Team=("team", "last"), GP=("game_id", "nunique"), SV=("sv", "sum"), GA=("ga", "sum"),
                                         MIN=("g_sec", lambda x: x.sum() / 60)).reset_index()
            ss["SV%"] = (ss.SV / (ss.SV + ss.GA)).round(3)
            ss["GAA"] = (ss.GA / ss.MIN * 60).round(2)
        else:
            ss = h.groupby("season").agg(Team=("team", "last"), GP=("game_id", "nunique"), G=("g", "sum"), A=("a", "sum"),
                                         PTS=("pts", "sum"), Shots=("sh", "sum"), SOG=("sog", "sum"), GB=("gb", "sum"),
                                         CT=("ct", "sum"), TO=("to", "sum"), FOW=("fow", "sum"), FOA=("foa", "sum")).reset_index()
            ss["PTS/G"] = (ss.PTS / ss.GP).round(2)
            ss["Sh%"] = (100 * ss.G / ss.Shots.replace(0, np.nan)).round(1)
            ss["FO%"] = (100 * ss.FOW / ss.FOA.replace(0, np.nan)).round(1)
        ss["Team"] = ss.Team.map(team_name)
        ss = ss.rename(columns={"season": "Season"}).iloc[::-1]
        st.dataframe(ss, hide_index=True, width="stretch")
    with t3:
        import altair as alt
        s = st.segmented_control("Stat", stats, format_func=lambda x: SHORT.get(x, x.upper()), default=stats[0], key="pl_chart") or stats[0]
        d = h.tail(30).reset_index(drop=True)
        d["game"] = d.date.dt.strftime("%b %d '%y")
        d["roll"] = d[s].rolling(5, min_periods=1).mean()
        base = alt.Chart(d).encode(x=alt.X("game:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)))
        bars = base.mark_bar(color=PROJ, opacity=.75).encode(y=alt.Y(f"{s}:Q", title=LONG.get(s, s)),
                                                             tooltip=["game", alt.Tooltip(f"{s}:Q", title=SHORT.get(s, s))])
        layers = bars + base.mark_line(color=ACT, strokeWidth=2.5).encode(y="roll:Q")
        if row is not None and s in row.index and pd.notna(row[s]):
            layers += alt.Chart(pd.DataFrame({"y": [row[s]]})).mark_rule(strokeDash=[5, 4], color=MUTED).encode(y="y:Q")
        st.altair_chart(layers.properties(height=300), width="stretch")
        st.caption("Last 30 games · orange = 5-game average · dashed = this game's projection")
    with t4:
        if goalie:
            st.info("Splits are for field players.")
        else:
            x = h.copy()
            x["home"] = [g.home.get(i) == t for i, t in zip(x.game_id, x.team)]
            x["win"] = [((g.hg.get(i) > g.ag.get(i)) == hm) for i, hm in zip(x.game_id, x.home)]
            x["conf"] = [bool(g.conf_game.get(i)) for i in x.game_id]
            sp = []
            for nm_, m in [("Home", x.home), ("Away", ~x.home), ("Team won", x.win), ("Team lost", ~x.win),
                           ("Conference games", x.conf), ("Non-conference", ~x.conf),
                           ("This season", x.season == C.CURRENT_SEASON), ("Last season", x.season == C.CURRENT_SEASON - 1),
                           ("Last 10", x.index.isin(x.tail(10).index))]:
                y = x[m]
                if len(y):
                    sp.append({"Split": nm_, "GP": len(y), **{SHORT[s]: y[s].mean() for s in ["pts", "g", "a", "sh", "gb", "ct"]}})
            st.dataframe(pd.DataFrame(sp), hide_index=True, width="stretch",
                         column_config={SHORT[s]: st.column_config.NumberColumn(format="%.2f") for s in ["pts", "g", "a", "sh", "gb", "ct"]})


# ================================================================ SEASON
@st.cache_data(max_entries=8, show_spinner="Simulating the rest of the season and the NCAA tournament (5,000 runs)…")
def _season(date: str, ovk: str, v: str):
    from ncaa.refresh import conferences
    c, lock = C._ctx(date, v)
    T = C._tables(v)
    d1 = sorted(T["rosters"].team.unique())
    with lock:
        ov = json.loads(ovk)
        sim = C.PJ.season_sim(c, T["schedule"], d1, conferences(), ov)
        ps, gs = C.PJ.player_season(c, sim, ov)
    sim = {k: v_ for k, v_ in sim.items() if k not in ("sides",)}
    return sim, ps, gs


def season():
    return _season(str(dt.date.today()), C.ov_key(), C.ver())


def season_header(title: str, sub: str):
    s = C.overrides().get("season", {})
    n = sum(len(s.get(k, {})) for k in ("team", "moves", "games", "gp", "year", "new", "pos"))
    meta = fresh() + (ui.pill(f"{n} season override{'s' * (n != 1)}", "amber") if n else "")
    ui.header(title, kicker=f"{C.CURRENT_SEASON} season", sub=sub, meta=meta)


def schedule_note(sim):
    m = C.meta()
    ph = int(m.get("placeholder_games", 0) or 0)
    if ph:
        st.caption(f"Schedule: {int(m.get('known_games', 0))} published D1 games (ESPN + school sites) plus {ph} placeholder "
                   "games for teams whose 2027 schedule isn't fully published: last season's matchups first (conference "
                   "games repeat almost every year), then games against similar-level teams, so each team plays about as many "
                   "D1 games as last season. Placeholders drop out as schools publish; the refresh picks up the real games.")


def season_metrics(T: pd.DataFrame, sim):
    a, b, c, d = st.columns(4)
    a.metric("Season played", f"{sim['frac_played']:.0%}", help="Share of the D1-vs-D1 schedule completed")
    fav = T.sort_values("champion").iloc[-1]
    b.metric("Title favourite", f"{team_name(fav.team)} {fav.champion:.0%}")
    top = T.sort_values("proj_w").iloc[-1]
    c.metric("Most projected wins", f"{team_name(top.team)} {top.proj_w:.1f}")
    d.metric("Team-strength uncertainty", f"±{sim['strength_sd']:.1f} goals",
             help="Each simulated season shifts every team's strength by a random amount of this size (sd of margin). "
                  "Larger before the season because preseason ratings are rougher.")


def team_table(T: pd.DataFrame, cols: list[str], pcts: list[str]):
    t = T[cols].copy()
    t.insert(0, " ", T.team.map(lambda x: C.LOGO[x]))
    t["team"] = T.team.map(team_name)
    t = t.rename(columns={"team": "Team"})
    t, cfg = pct_cols(t, pcts)
    cfg |= {" ": st.column_config.ImageColumn(" ", width=32, pinned=True), "Team": st.column_config.TextColumn(pinned=True, width=150)}
    return t, cfg


def page_standings():
    season_header("Standings & NCAA odds", "Current record plus 5,000 simulations of the rest of the D1 schedule and the "
                                           "NCAA tournament with current lineups.")
    C.odds_toggle()
    C.sidebar_status()
    sim, _, _ = season()
    T = sim["table"]
    season_metrics(T, sim)
    confs = ["All conferences"] + sorted({c for c in T.conf if c}, key=conf_name)
    cf = st.selectbox("Conference", confs, format_func=lambda c: c if c == "All conferences" else conf_name(c), key="st_conf")
    x = T if cf == "All conferences" else T[T.conf == cf]
    x = x.sort_values(["proj_cw", "proj_w"] if cf != "All conferences" else ["ncaa", "proj_w"], ascending=False)
    t = pd.DataFrame({"team": x.team, "Conf": x.conf.map(conf_name), "W-L": x.w.astype(str) + "-" + x.l.astype(str),
                      "Conf W-L": x.cw.astype(str) + "-" + x.cl.astype(str), "Proj W-L": x.proj_w.round(1).astype(str) + "-" + x.proj_l.round(1).astype(str),
                      "Proj conf": x.proj_cw.round(1).astype(str) + "-" + x.proj_cl.round(1).astype(str),
                      "Wins 80%": x.w_p10.round().astype(int).astype(str) + "–" + x.w_p90.round().astype(int).astype(str),
                      "Rating": x.rating, "Auto bid": x.auto_bid, "NCAA": x.ncaa, "Top-8 seed": x.seeded, "Champion": x.champion})
    t, cfg = team_table(t.assign(team=x.team.to_numpy()).reset_index(drop=True), list(t.columns), ["Auto bid", "NCAA", "Top-8 seed", "Champion"])
    cfg["Rating"] = st.column_config.NumberColumn(format="%+.1f", width="small", help="Goals per game vs an average D1 team, neutral field (incl. season overrides)")
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=min(900, ui.fit_height(len(t))))
    st.caption("Auto bid = wins its conference tournament (simulated: top four by conference record, semis and final at the "
               "higher seed). NCAA = makes the 18-team field. At-large picks and seeds use an RPI-style score from each "
               "simulated season (25% own win %, 50% opponents', 25% opponents' opponents'), like the selection committee.")
    schedule_note(sim)
    st.markdown("##### Remaining schedule")
    sch = sim["schedule"].copy()
    team = st.selectbox("Team", ["All teams"] + sorted(T.team), format_func=lambda t: t if t == "All teams" else team_name(t), key="st_team")
    if team != "All teams":
        sch = sch[(sch.home == team) | (sch.away == team)]
    sch = sch.sort_values("date")
    out = pd.DataFrame({"Date": pd.to_datetime(sch.date).dt.strftime("%a %b %d"),
                        "Game": sch.away.map(team_name) + np.where(sch.neutral, " vs ", " @ ") + sch.home.map(team_name),
                        "Proj": sch.xg_away.round(1).astype(str) + " – " + sch.xg_home.round(1).astype(str),
                        "Home win": sch.p_home, "Away win": 1 - sch.p_home,
                        "Source": np.where(sch.placeholder.fillna(False), "placeholder (last season)", sch.source)})
    out, cfg = pct_cols(out, ["Home win", "Away win"])
    st.dataframe(out, hide_index=True, width="stretch", height=min(600, ui.fit_height(len(out))), column_config=cfg)


def page_tournament():
    season_header("NCAA tournament", "18 teams: conference automatic bids plus at-large picks. Two play-in games, then 16: "
                                     "first round at the higher seed's campus, quarterfinals on, at neutral sites.")
    C.odds_toggle()
    C.sidebar_status()
    sim, _, _ = season()
    T = sim["table"].sort_values(["champion", "ncaa"], ascending=False)
    T = T[T.ncaa >= 0.005]
    season_metrics(sim["table"], sim)
    t = pd.DataFrame({"team": T.team, "Conf": T.conf.map(conf_name), "Proj W": T.proj_w, "NCAA": T.ncaa, "Top-8 seed": T.seeded,
                      "Quarterfinal": T.qf, "Final Four": T.semi, "Title game": T.final, "Champion": T.champion,
                      "Title odds": T.champion.map(american)})
    t, cfg = team_table(t.reset_index(drop=True), list(t.columns), ["NCAA", "Top-8 seed", "Quarterfinal", "Final Four", "Title game", "Champion"])
    cfg |= {"Proj W": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Title odds": st.column_config.TextColumn(help="True odds (no margin) to win the national title")}
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=min(900, ui.fit_height(len(t))))
    import altair as alt
    top = T.head(16)
    d = top.melt(id_vars="team", value_vars=["ncaa", "qf", "semi", "final", "champion"], var_name="Round", value_name="p")
    d["Round"] = d.Round.map({"ncaa": "1 NCAA field", "qf": "2 Quarterfinal", "semi": "3 Final Four", "final": "4 Title game",
                              "champion": "5 Champion"})
    d["Team"] = d.team.map(team_name)
    st.altair_chart(alt.Chart(d).mark_bar().encode(
        y=alt.Y("Team:N", sort=top.team.map(team_name).tolist(), title=None), x=alt.X("p:Q", title="Probability", axis=alt.Axis(format="%")),
        color=alt.Color("Round:N", scale=alt.Scale(scheme="blues"), legend=alt.Legend(orient="top", title=None)),
        xOffset="Round:N", tooltip=["Team", "Round", alt.Tooltip("p:Q", format=".1%")]).properties(height=56 * len(top)), width="stretch")
    st.caption("Tournament games use the same game model (home field for first-round hosts, neutral after) with each simulated "
               "season's team-strength shock. Format as in 2024-2026.")


def page_tewaaraton():
    season_header("Tewaaraton", "True odds for the Tewaaraton Award, college lacrosse's player of the year, from scoring, "
                                "the model's player rating and team success, as voters have weighed them since 2014.")
    C.odds_toggle()
    C.sidebar_status()
    from ncaa import awards as AW
    sim, ps, _ = season()
    c = C.ctx(str(dt.date.today()))
    frac = float(sim["frac_played"])
    x = AW.price(ps, sim["table"], c.RR, frac)
    top = x.head(40)
    a, b, d = st.columns(3)
    f0 = top.iloc[0]
    a.metric(f"Favourite · {team_name(f0.Team)}", f"{f0.Player} {f0.p:.0%}")
    b.metric("Season played", f"{frac:.0%}", help="Prices move from the opening-day model to the end-of-season model as games are played")
    d.metric("Field (anyone else)", f"{AW.FIELD:.0%}", help="Held back for winners box-score scoring can't see: in 2026 a "
             "defenseman (Shawn Lyght) won. One winner in twelve seasons came from outside the model's view.")
    cm = C.class_map()
    t = pd.DataFrame({"team": top.Team, "Player": top.Player, "Class": top.player.map(cm).fillna(""), "Pos": top.Pos, "GP": top.gp.astype(int),
                      "PTS": top.pts.astype(int), "Proj PTS": top.proj_pts.round(0).astype(int), "Pts/G": top.ppg.round(2),
                      "Rating pts/G": top.rate_pts.round(2), "Team win %": top.win_pct, "Win": top.p,
                      "True odds": top.p.map(american)})
    t, cfg = team_table(t.reset_index(drop=True), list(t.columns), ["Team win %", "Win"])
    cfg |= {"Player": st.column_config.TextColumn(pinned=True, width=160),
            "Pts/G": st.column_config.NumberColumn(format="%.2f", help="Points per game: actual so far plus projected rest of season "
                                                                        "(preseason: the rating)"),
            "Rating pts/G": st.column_config.NumberColumn(format="%.2f", help="The projection model's points-per-game rating"),
            "True odds": st.column_config.TextColumn(help="True odds (no margin) to win the award")}
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=min(900, ui.fit_height(len(t))))
    field_row = pd.DataFrame({"Player": ["Field (any other player)"], "Win": [AW.FIELD + max(0.0, 1 - AW.FIELD - x.p.sum())]})
    st.caption(f"Listed: top 40 of {len(x)} priced players. Rest of the list plus the field: "
               f"{1 - top.p.sum():.1%} (true odds {american(1 - top.p.sum())}).")
    st.download_button("Download all prices (CSV)", pd.concat([
        pd.DataFrame({"Player": x.Player, "Class": x.player.map(cm).fillna(""), "Team": x.Team.map(team_name), "Pos": x.Pos, "Win": x.p.round(5),
                      "True odds": x.p.map(american)}), field_row.assign(**{"True odds": american(field_row.Win.iat[0])})]).to_csv(index=False),
        "tewaaraton_prices.csv", "text/csv")
    with st.expander("How the prices work and how well they backtest", icon=":material/help:"):
        st.markdown(TEW_HELP)


TEW_HELP = """
**Model.** Voters pick the season's best scorer on a winning team, with very few exceptions. Each player's chance
is a vote-share model (conditional logit) over the season's field players on four things, each compared with the
rest of that season's players: points per game, the projection model's points-per-game rating, team win %, and
the team's rating. Fitted on the 12 award seasons since 2014 at three points (opening day, mid-season, end of the
regular season); prices move from one fit to the next as the season is played. Before the season, points per game
is the player's rating; once games are played, it's actual points so far plus the projected rest of the season.

**Does PAR help?** No. Once points and team success are in, PAR's weight fits to almost nothing and alone it does
worse (winner averaged 11% vs 15% for points per game). Voters reward points on good teams, not efficiency.

**Backtest** (each season priced by a model fitted without it):

| When | Avg chance on the winner | Winner in model's top 3 | Favourite won |
|---|---|---|---|
| Opening day | 4% | 2 of 11 (top 10: 8) | 2 of 11 |
| Mid-season | 11% | 6 of 12 | 4 of 12 |
| End of regular season | 29% | 11 of 13 | 5 of 12 |

Uniform odds would give the winner about 0.05%. Favourites priced 25%+ at the end of the season won about as often
as priced. **Field (8%)**: in 2026 a defenseman (Shawn Lyght, Notre Dame) won; no scoring model sees that, so one
season in twelve's worth of probability is held back for players outside the list.
"""


def page_season_players():
    season_header("Player totals", "Season totals: actual so far + projected rest of season (ratings × remaining games × "
                                   "chance of playing). Team scoring is scaled to each team's projected goals.")
    C.sidebar_status()
    sim, ps, gs = season()
    schedule_note(sim)
    view = st.segmented_control("View", ["Season totals", "Leaders", "Faceoffs", "Goalies"], default="Season totals", key="sp_view") or "Season totals"
    if view == "Goalies":
        g = gs.sort_values("proj_sv", ascending=False)
        st.dataframe(pd.DataFrame({"Goalie": g.Player, "Team": g.Team.map(team_name), "GP": g.gp.astype(int), "SV": g.sv.astype(int),
                                   "GA": g.ga.astype(int), "Games left": g.games_left.round(0), "Save % rating": g.sv_rate,
                                   "Proj SV": g.proj_sv.round(0), "Proj GA": g.proj_ga.round(0)}), hide_index=True, width="stretch",
                     column_config={"Save % rating": st.column_config.NumberColumn(format="%.3f")})
        st.caption("The projected starter plays every remaining game (change on Lineups or Season › Teams).")
        return
    c1, c2, c3 = st.columns([2, 1.4, 1.2])
    teams = c1.multiselect("Teams", sorted(ps.Team.unique()), placeholder="All teams", key="sp_teams", format_func=team_name)
    pos = c2.multiselect("Position", list(C.POS_ORDER)[:-1], placeholder="All", key="sp_pos")
    search = c3.text_input("Find player", placeholder="Name", key="sp_find")
    x = ps.copy()
    if teams:
        x = x[x.Team.isin(teams)]
    if pos:
        x = x[x.Pos.isin(pos)]
    if search:
        x = x[x.Player.str.contains(search, case=False, na=False)]
    if view == "Leaders":
        cols = ui.flow(3, 300, key="sleaders")
        for col, (s, lab) in zip(cols * 2, [("proj_pts", "Points"), ("proj_g", "Goals"), ("proj_a", "Assists"),
                                            ("proj_gb", "Ground balls"), ("proj_ct", "Caused turnovers"), ("proj_fow", "Faceoff wins")]):
            with col:
                st.markdown(f"##### {lab}")
                y = x.nlargest(10, s)
                st.dataframe(pd.DataFrame({"Player": y.Player, "Team": y.Team.map(abbr), "Now": y[s.replace("proj_", "")].astype(int),
                                           "Proj": y[s].round(0).astype(int)}), hide_index=True, width="stretch")
        return
    if view == "Faceoffs":
        x = x[x.foa_rate > 3].sort_values("proj_fow", ascending=False)
        out = pd.DataFrame({"Player": x.Player, "Team": x.Team.map(team_name), "GP": x.gp.astype(int), "FOW": x.fow.astype(int),
                            "FOA": x.foa.astype(int), "Games left": x.games_left.round(1), "Proj FOW": x.proj_fow.round(0),
                            "Proj FOA": x.proj_foa.round(0), "Proj FO%": (100 * x.proj_fow / x.proj_foa.clip(lower=1)).round(1),
                            "Proj GB": x.proj_gb.round(0)})
        st.dataframe(out, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(out))))
        return
    x = x.sort_values("proj_pts", ascending=False)
    out = pd.DataFrame({"Player": x.Player, "Class": x.player.map(C.class_map()).fillna(""), "Team": x.Team.map(team_name), "Pos": x.Pos,
                        "GP": x.gp.astype(int), "G": x.g.astype(int),
                        "A": x.a.astype(int), "PTS": x.pts.astype(int), "Games left": x.games_left.round(1), "Proj GP": x.proj_gp.round(1),
                        "Proj G": x.proj_g.round(1), "Proj A": x.proj_a.round(1), "Proj PTS": x.proj_pts.round(1),
                        "Proj shots": x.proj_sh.round(0), "Proj GB": x.proj_gb.round(0), "Proj CT": x.proj_ct.round(0)})
    st.dataframe(out, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(out))),
                 column_config={"Player": st.column_config.TextColumn(pinned=True, width=170)})
    st.caption("Points per game come from a season model by class year (last season's scoring, the season before and the "
               "player rating, fitted separately for sophomores, juniors, seniors and grad students: younger players tend to "
               "grow, grad students hold or dip), blended with this season's scoring as games are played. Games include the "
               "team's expected NCAA tournament games. Freshmen use the position-average newcomer rate.")
    st.download_button("Download (CSV)", out.to_csv(index=False), "ncaa_lax_player_season.csv", "text/csv")


# ---------------------------------------------------------------- Teams (season hub + season overrides)
SOV_HELP = """
**Season changes** feed Standings, NCAA tournament, Player totals, Tewaaraton and every game on the Today pages.
They're saved to the shared store (or this computer) and stay until you reset them.
- **Depth chart & games**: tick who is in the ~24-man game lineup, change a position or class year, set the games
  you expect a player to play this season, or games he'll miss. Starting goalie and his save % rating.
- **Player ratings**: per-game shots, shooting %, assists, ground balls, caused turnovers, faceoff win % and draws,
  in real units against an average opponent.
- **Add incoming players**: freshmen or transfers missing from the scraped roster (rated at the position average for
  a newcomer until you edit them).
- **Remove / transfer**: take off graduated or departed players; bring in a transfer with his D1 record.
- **Team strength**: goals per game for anything the player edits can't capture.
Single-game changes (one night's scratches) go on **Lineups**.
"""
TEAM_CSS = """<style>
.tbanner{display:flex;align-items:center;gap:16px;padding:10px 16px;margin:2px 0 10px;border:1px solid var(--line);
 border-radius:12px;background:var(--card)}
.tbn{font-size:1.45rem;font-weight:800}.tbs{color:var(--ink2);font-size:.85rem}
.sov-row{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:6px 0 14px}
@media (max-width:900px){.sov-row{grid-template-columns:repeat(2,1fr)}}
.sov-k{border:1px solid var(--line);border-radius:10px;padding:10px 14px;background:var(--card)}
.sov-k .l{font-size:.7rem;text-transform:uppercase;letter-spacing:.06em;color:var(--ink2)}
.sov-k .v{font-size:1.4rem;font-weight:700;color:var(--ink)} .sov-k .v.up{color:var(--green-ink)} .sov-k .v.dn{color:#c2410c}
.sov-k .d{font-size:.76rem;color:var(--ink2)}
</style>"""


def page_teams():
    season_header("Teams", "Team hub: projected lineup, roster and ratings, schedule, stats and season-long overrides")
    C.odds_toggle()
    C.sidebar_status()
    sim, ps, gs = season()
    T = sim["table"].set_index("team")
    teams = sorted(T.index, key=team_name)
    team = st.selectbox("Team", teams, format_func=team_name, key="tm_team")
    c = C.ctx(str(dt.date.today()))
    ov = json.loads(json.dumps(C.overrides()))
    sov = ov.setdefault("season", {})
    r = T.loc[team]
    lu = c.lineup(team, ov)
    gname = c.names.get(lu["goalie"], "?")
    ro_all = C.tables()["rosters"]
    src = ro_all[ro_all.team == team].source.iloc[0] if (ro_all.team == team).any() else "?"
    st.html(ui.CSS + TEAM_CSS + f"""<div class="tbanner" style="border-left:6px solid {COLOR.get(team, '#888')}">
      {C.logo(team, 64)}<div><div class="tbn">{esc(team_name(team))}</div>
      <div class="tbs">{esc(conf_name(r.conf))} · D1 rank by rating: {int((T.rating > r.rating).sum()) + 1} of {len(T)} · roster source: {esc(src)}</div></div></div>
      <div class="sov-row">
      <div class="sov-k" style="border-top:4px solid {COLOR.get(team, '#888')}"><div class="l">Record</div><div class="v">{int(r.w)}-{int(r.l)}</div>
        <div class="d">projected {r.proj_w:.1f}-{r.proj_l:.1f} · {r.w_p10:.0f}–{r.w_p90:.0f} wins in 8 of 10</div></div>
      <div class="sov-k"><div class="l">Team rating</div><div class="v {'up' if r.rating > 0 else 'dn'}">{r.rating:+.1f}</div>
        <div class="d">goals per game vs average · xGF {r.xg_for:.1f} · xGA {r.xg_against:.1f}</div></div>
      <div class="sov-k"><div class="l">NCAA · title</div><div class="v">{r.ncaa:.0%} · {r.champion:.1%}</div>
        <div class="d">auto bid {r.auto_bid:.0%} · title true odds {american(r.champion)}</div></div>
      <div class="sov-k"><div class="l">Goalie</div><div class="v" style="font-size:1.05rem">{esc(gname)}</div>
        <div class="d">save % rating {c.goalie_sv(lu['goalie'], ov):.3f}</div></div></div>""")
    tabs = st.tabs(["Depth chart", "Roster & ratings", "Schedule & results", "Team stats", "Edit team (season)"])
    with tabs[0]:
        rr = C.PJ.apply_player_overrides(c.player_table(lu["players"], sov.get("pos")), ov.get("players", {}))
        sp = ps[ps.Team == team].set_index("player")
        groups = [("Attack", ["A"]), ("Midfield", ["M"]), ("Faceoff", ["FO"]), ("Defensive midfield", ["SSDM", "LSM"]), ("Defence", ["D"])]
        cmap = C.class_map()
        cols = ui.flow(3, 300, key="depth")
        for i, (lab, poss) in enumerate(groups):
            with cols[i % 3]:
                x = rr[rr.pos.isin(poss)].sort_values("pts", ascending=False)
                x = x.assign(name=[f"{n} ({cmap[p]})" if isinstance(cmap.get(p), str) and cmap.get(p) else str(n)
                                   for n, p in zip(x["name"], x.index)])
                st.markdown(f"##### {lab} ({len(x)})")
                if lab == "Faceoff":
                    d = pd.DataFrame({"Player": x["name"], "FO %": (100 * x.fo_pct).round(1), "Draws/G": x.foa.round(1), "GB": x.gb.round(1)})
                elif lab in ("Defence", "Defensive midfield"):
                    d = pd.DataFrame({"Player": [f"{n} ({ps_})" if len(poss) > 1 else str(n) for n, ps_ in zip(x["name"], x.pos)], "GB": x.gb.round(1),
                                      "CT": x.ct.round(2), "Pts": x.pts.round(2)})
                else:
                    d = pd.DataFrame({"Player": x["name"], "Pts": x.pts.round(2), "G": x.g.round(2), "A": x.a.round(2),
                                      "Season": [sp.proj_pts.get(p, np.nan) for p in x.index]})
                st.dataframe(d, hide_index=True, width="stretch", height=ui.fit_height(len(d)),
                             column_config={"Player": st.column_config.TextColumn(width=150),
                                            "Season": st.column_config.NumberColumn(format="%.0f", help="Projected season points")})
        st.caption(f"Projected lineup ({C.LINEUP_SOURCE.get(lu['source'], lu['source'])}): {len(lu['players'])} field players + "
                   f"goalie {gname}. Ratings per game vs an average opponent. Change single games on Lineups; season moves "
                   "under Season overrides.")
    with tabs[1]:
        ro = c.roster(ov)
        ro = ro[ro.team == team]
        ids = list(ro[ro.pos != "G"].pid)
        rk = c.player_table(ids, sov.get("pos"))
        cur = C.tables()["player_games"]
        cur = cur[(cur.season == C.CURRENT_SEASON) & (cur.team == team)].groupby("pid").agg(GP=("game_id", "nunique"), G=("g", "sum"), A=("a", "sum"))
        rot = ro.set_index("pid")
        st.dataframe(pd.DataFrame({"#": [rot.num.get(p, "") if "num" in rot else "" for p in rk.index], "Player": rk["name"], "Pos": rk.pos,
                                   "Class": [C.class_map().get(p, "") for p in rk.index],
                                   "GP": [cur.GP.get(p, 0) for p in rk.index], "G": [cur.G.get(p, 0) for p in rk.index],
                                   "A": [cur.A.get(p, 0) for p in rk.index], "Model pts/G": rk.pts.round(2), "Shots/G": rk.sh.round(2),
                                   "Sh%": (100 * rk.shp).round(1), "GB/G": rk.gb.round(2), "CT/G": rk.ct.round(2),
                                   "FO%": np.where(rk.foa > 3, (100 * rk.fo_pct).round(1), np.nan),
                                   "D1 GP (3 yrs)": rk.gp.fillna(0).astype(int),
                                   "How matched": [rot.match.get(p, "") if "match" in rot else "" for p in rk.index]})
                     .sort_values("Model pts/G", ascending=False), hide_index=True, width="stretch", height=min(760, ui.fit_height(len(rk))),
                     column_config={"How matched": st.column_config.TextColumn(help="same team = returning; transfer = played for another "
                                                                                     "D1 team; new = no D1 box scores (rated at the position prior)")})
        gk = list(ro[ro.pos == "G"].pid)
        if gk:
            st.markdown("##### Goalies")
            st.dataframe(pd.DataFrame({"Goalie": [c.names.get(g) for g in gk], "Save % rating": [c.GR.sv.get(g, np.nan) for g in gk],
                                       "D1 GP (3 yrs)": [int(c.GR.gp.get(g, 0) or 0) for g in gk]}), hide_index=True,
                         column_config={"Save % rating": st.column_config.NumberColumn(format="%.3f")})
    with tabs[2]:
        s = C.schedule()
        s = s[(s.season == C.CURRENT_SEASON) & ((s.home == team) | (s.away == team))].copy()
        ph = sim["schedule"].assign(k=lambda x: pd.to_datetime(x.date).dt.strftime("%Y%m%d") + "-" + x.away + "-" + x.home).set_index("k").p_home
        s["Opp"] = np.where(s.home == team, s.away, s.home)
        s["H/A"] = np.where(s.neutral, "vs (N)", np.where(s.home == team, "vs", "@"))
        s["Result"] = [("W " if (hg > ag) == (h == team) else "L ") + (f"{int(hg)}-{int(ag)}" if h == team else f"{int(ag)}-{int(hg)}")
                       if f else "" for f, hg, ag, h in zip(s.final, s.hg, s.ag, s.home)]
        s["Win prob"] = [(ph.get(k) if h == team else 1 - ph.get(k)) if k in ph.index else np.nan for k, h in zip(s.key, s.home)]
        out = pd.DataFrame({"Date": s.date.dt.strftime("%a %b %d"), "": s["H/A"], "Opponent": s.Opp.map(team_name),
                            "Result": s.Result, "Win prob": s["Win prob"]})
        out, cfg = pct_cols(out, ["Win prob"])
        st.dataframe(out, hide_index=True, width="stretch", height=ui.fit_height(len(out)), column_config=cfg)
        st.caption("Published games only (placeholders for unpublished games are used in the season simulation but not listed here).")
    with tabs[3]:
        team_stats_tab(team)
    with tabs[4]:
        season_overrides(team, c, ov, sov)


def team_stats_tab(team):
    tg = C.tables()["team_games"]
    yrs = sorted(tg[tg.has_box].season.unique(), reverse=True)
    yr = st.selectbox("Season", yrs, key="tm_stats_yr")
    x = tg[(tg.season == yr) & tg.has_box]
    agg = x.groupby("team").agg(GP=("game_id", "nunique"), GF=("gf", "mean"), GA=("ga", "mean"), Sh=("sh", "mean"),
                                SA=("o_sh", "mean"), GB=("gb", "mean"), TO=("to", "mean"), CT=("ct", "mean"),
                                fow=("fow", "sum"), foa=("foa", "sum"), clr=("clr", "sum"), clra=("clr_att", "sum"),
                                emo=("emo_g", "sum"), emoa=("emo_att", "sum"), sv=("sv", "sum"), osog=("o_sog", "sum"))
    agg["FO%"] = 100 * agg.fow / agg.foa.clip(lower=1)
    agg["Clear%"] = 100 * agg.clr / agg.clra.clip(lower=1)
    agg["EMO%"] = 100 * agg.emo / agg.emoa.clip(lower=1)
    agg["Save%"] = agg.sv / agg.osog.clip(lower=1)
    if team not in agg.index:
        st.info("No box-score games that season.")
        return
    m = agg.loc[team]
    for row_ in [[("Goals/G", "GF", "{:.2f}", False), ("Allowed/G", "GA", "{:.2f}", True), ("Shots/G", "Sh", "{:.1f}", False),
                  ("Shots allowed/G", "SA", "{:.1f}", True), ("Save %", "Save%", "{:.3f}", False), ("Faceoff %", "FO%", "{:.1f}", False)],
                 [("Ground balls/G", "GB", "{:.1f}", False), ("Turnovers/G", "TO", "{:.1f}", True), ("Caused TO/G", "CT", "{:.1f}", False),
                  ("Clear %", "Clear%", "{:.1f}", False), ("Extra-man %", "EMO%", "{:.1f}", False), ("Games", "GP", "{:.0f}", False)]]:
        k = st.columns(6)
        for i, (lab, col, fmt, asc) in enumerate(row_):
            rk = int(agg[col].rank(ascending=asc, method="min")[team])
            k[i].metric(lab, fmt.format(m[col]), delta=f"#{rk} of {len(agg)} · D1 {fmt.format(agg[col].mean())}", delta_color="off")
    pg = C.tables()["player_games"]
    y = pg[(pg.team == team) & (pg.season == yr) & (pg.g_sec == 0)]
    top = y.groupby("pid").agg(Player=("name", "last"), Pos=("pos", "last"), GP=("game_id", "nunique"), G=("g", "sum"), A=("a", "sum"),
                               Shots=("sh", "sum"), GB=("gb", "sum"), CT=("ct", "sum"), TO=("to", "sum"), FOW=("fow", "sum"), FOA=("foa", "sum"))
    top["PTS"] = top.G + top.A
    top = top.sort_values("PTS", ascending=False)
    st.markdown("##### Player stats")
    st.dataframe(top[["Player", "Pos", "GP", "G", "A", "PTS", "Shots", "GB", "CT", "TO", "FOW", "FOA"]], hide_index=True, width="stretch",
                 height=min(700, ui.fit_height(len(top))))


def season_overrides(team, c, ov, sov):
    """Season-long team edits: everything feeds Standings, NCAA tournament, Player totals and every game."""
    with st.expander("How season changes work", icon=":material/help:"):
        st.markdown(SOV_HELP)
    ro = c.roster(ov)
    mine = ro[ro.team == team]
    tov = ov.setdefault("teams", {}).setdefault(team, {})
    pov = ov.setdefault("players", {})
    cmap = C.class_map()
    t_roster, t_rate, t_add, t_move, t_str = st.tabs(["Depth chart & games", "Player ratings", "Add incoming players",
                                                      "Remove / transfer", "Team strength"])
    # ---- depth chart: in the lineup / bench, position, class, expected games
    with t_roster:
        base = c.lineup(team, {"season": sov})
        lu = c.lineup(team, ov)
        inl = set(lu["players"])
        ids = list(mine[mine.pos != "G"].pid)
        r = c.player_table(ids, sov.get("pos"))
        t = pd.DataFrame({"Lineup": [p in inl for p in ids], "Player": r["name"].to_numpy(),
                          "Pos": [sov.get("pos", {}).get(p, c.pos.get(p, "M")) if isinstance(c.pos.get(p), str) or p in sov.get("pos", {})
                                  else r.loc[p, "pos"] for p in ids],
                          "Class": [sov.get("year", {}).get(p, cmap.get(p, "")) for p in ids],
                          "Model pts/G": r.pts.round(2).to_numpy(),
                          "Exp. GP": [float(sov.get("gp", {}).get(p, np.nan)) for p in ids],
                          "Games missed": [int(sov.get("games", {}).get(p, 0)) for p in ids],
                          "D1 GP (3 yrs)": r.gp.fillna(0).astype(int).to_numpy()}, index=ids)
        t = t.sort_values(["Lineup", "Pos", "Model pts/G"], ascending=[False, True, False],
                          key=lambda x: x.map(C.POS_ORDER) if x.name == "Pos" else x)
        st.caption("**Lineup** = the ~24 field players who play each game (the model picks the best-rated by position; "
                   "tick or untick to set your own depth chart). **Exp. GP** = games you expect him to play this season "
                   "(blank = model: every game if in the lineup); **Games missed** = remaining games he'll sit (injury). "
                   "Class drives the season scoring model (younger players grow more).")
        with st.form(f"sov_depth_{team}", border=False):
            ed = st.data_editor(t, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(t))),
                                disabled=["Player", "Model pts/G", "D1 GP (3 yrs)"],
                                column_config={"Lineup": st.column_config.CheckboxColumn(width=60, pinned=True),
                                               "Player": st.column_config.TextColumn(pinned=True, width=170),
                                               "Pos": st.column_config.SelectboxColumn(options=["A", "M", "FO", "SSDM", "LSM", "D"],
                                                                                       help=C.POS_HELP, width=70),
                                               "Class": st.column_config.SelectboxColumn(options=["Fr", "So", "Jr", "Sr", "Gr"], width=70),
                                               "Exp. GP": st.column_config.NumberColumn(min_value=0, max_value=22, step=1, format="%d"),
                                               "Games missed": st.column_config.NumberColumn(min_value=0, max_value=22, step=1)},
                                key=f"sov_depth_ed_{team}")
            go = st.form_submit_button("Save depth chart", type="primary", icon=":material/save:")
        st.caption(f"In the lineup: **{int(t.Lineup.sum())}** field players (typical 20-24).")
        if go:
            ed.index = t.index
            want, auto = set(ed.index[ed.Lineup]), set(base["players"])
            tov["inactive"], tov["active"] = sorted(auto - want), sorted(want - auto)
            pos_o, gm, gp_o, yr_o = (sov.setdefault(k, {}) for k in ("pos", "games", "gp", "year"))
            for p in ed.index:
                row = ed.loc[p]
                model_pos = c.pos.get(p) if isinstance(c.pos.get(p), str) else r.loc[p, "pos"]
                (pos_o.__setitem__(p, row.Pos) if row.Pos != model_pos else pos_o.pop(p, None))
                (yr_o.__setitem__(p, row.Class) if row.Class and row.Class != cmap.get(p, "") else yr_o.pop(p, None))
                (gm.__setitem__(p, int(row["Games missed"])) if int(row["Games missed"] or 0) else gm.pop(p, None))
                (gp_o.__setitem__(p, float(row["Exp. GP"])) if pd.notna(row["Exp. GP"]) else gp_o.pop(p, None))
            C.save_overrides(ov, f"{team_name(team)} depth chart saved")
            st.rerun()
        gks = list(mine[mine.pos == "G"].pid)
        if gks:
            dflt = c.lg - 0.015
            gv = ov.setdefault("goalie_sv", {})
            lab = {g: f"{c.names.get(g, g) if isinstance(c.names.get(g), str) else C.PJ.newcomer_name(g)} · rating "
                      f"{c.GR.sv.get(g, dflt):.3f} · {int(c.GR.gp.get(g, 0) or 0)} GP (3 yrs)" for g in gks}
            with st.form(f"sov_g_{team}", border=True):
                st.markdown("**Starting goalie**")
                gsel = st.selectbox("Starter", gks, index=gks.index(lu["goalie"]) if lu.get("goalie") in gks else 0, format_func=lab.get)
                v = st.number_input(f"Save % rating (D1 average {c.lg:.3f})", 0.300, 0.750,
                                    float(gv.get(gsel, c.GR.sv.get(gsel, dflt))), 0.001, format="%.3f")
                if st.form_submit_button("Save goalie", type="primary", icon=":material/save:"):
                    (tov.__setitem__("goalie", gsel) if gsel != base["goalie"] else tov.pop("goalie", None))
                    (gv.__setitem__(gsel, round(v, 3)) if abs(v - c.GR.sv.get(gsel, dflt)) > 5e-4 else gv.pop(gsel, None))
                    C.save_overrides(ov, "Goalie saved")
                    st.rerun()
    # ---- ratings (per-game, real units; the same edits as Lineups, season-wide)
    with t_rate:
        ids = list(mine[mine.pos != "G"].pid)
        r = c.player_table(ids, sov.get("pos"))
        grp = st.segmented_control("Ratings shown", ["Scoring", "Faceoffs", "Defence & possession"], default="Scoring",
                                   key=f"sov_rgrp_{team}") or "Scoring"
        cols = {"Scoring": ["Shots/G", "Shooting %", "Assists/G"], "Faceoffs": ["FO win %", "Draws/G"],
                "Defence & possession": ["GB/G", "CT/G"]}[grp]
        t = pd.DataFrame({"Player": r["name"].to_numpy(), "Pos": r.pos.to_numpy(), "Class": [cmap.get(p, "") for p in ids]}, index=ids)
        for col in cols:
            key, scale, *_ = RATING_COLS[col]
            t[col] = [round(scale * float(pov.get(p, {}).get(key, r.loc[p, key])), 1 if scale == 100 else 2) for p in ids]
        t["Model pts/G"] = r.pts.round(2).to_numpy()
        if grp == "Faceoffs":
            t = t[(t.Pos == "FO") | (t["Draws/G"] >= 3)]
        t = t.sort_values(["Pos", "Model pts/G"], ascending=[True, False], key=lambda x: x.map(C.POS_ORDER) if x.name == "Pos" else x)
        st.caption("Per-game ratings against an average opponent, in real units. Edit what you know better than the model "
                   "(a returning player coming off injury, a newcomer who will start). Scoring edits replace the season "
                   "scoring model for that player.")
        with st.form(f"sov_rate_{team}_{grp}", border=False):
            cfg = {"Player": st.column_config.TextColumn(pinned=True, width=170)}
            for col in cols:
                _, scale, lo, hi, _ = RATING_COLS[col]
                cfg[col] = st.column_config.NumberColumn(format="%.1f" if scale == 100 else "%.2f", min_value=lo, max_value=hi)
            ed = st.data_editor(t, hide_index=True, width="stretch", height=min(700, ui.fit_height(len(t))),
                                disabled=["Player", "Pos", "Class", "Model pts/G"], column_config=cfg, key=f"sov_rate_ed_{team}_{grp}")
            go = st.form_submit_button("Save ratings", type="primary", icon=":material/save:")
        if go:
            ed.index = t.index
            for p in ed.index:
                d = dict(pov.get(p, {}))
                for col in cols:
                    key, scale, *_ = RATING_COLS[col]
                    model = round(float(r.loc[p, key]) * scale, 1 if scale == 100 else 2)
                    v = float(ed.loc[p, col])
                    (d.__setitem__(key, v / scale) if abs(v - model) > 1e-6 else d.pop(key, None))
                (pov.__setitem__(p, d) if d else pov.pop(p, None))
            C.save_overrides(ov, "Ratings saved")
            st.rerun()
    # ---- incoming players not on the scraped roster
    with t_add:
        st.caption("Freshmen or transfers the roster scrape missed. A player with D1 box scores (a transfer) is better added "
                   "under **Remove / transfer** so his record comes with him; players added here start from the position "
                   "average for a newcomer, and you can set his ratings on **Player ratings** after saving.")
        with st.form(f"sov_new_{team}", border=True, clear_on_submit=True):
            a1, a2, a3 = st.columns([2.2, 1, 1])
            nm = a1.text_input("Name")
            ps_ = a2.selectbox("Position", ["A", "M", "FO", "SSDM", "LSM", "D", "G"])
            yr_ = a3.selectbox("Class", ["Fr", "So", "Jr", "Sr", "Gr"])
            if st.form_submit_button("Add player", type="primary", icon=":material/person_add:") and nm.strip():
                pid = C.PJ.newcomer_id(team, ps_, nm)
                sov.setdefault("new", {})[pid] = dict(team=team, name=nm.strip(), pos=ps_, year=yr_)
                C.save_overrides(ov, f"Added {nm.strip()}")
                st.rerun()
        added = {p: d for p, d in sov.get("new", {}).items() if d.get("team") == team}
        if added:
            st.markdown("**Added by you**")
            for p, d in added.items():
                k1, k2 = st.columns([5, 1])
                k1.write(f"{d['name']} · {d.get('pos', '')} · {d.get('year', '')}")
                if k2.button("Remove", key=f"sov_new_rm_{p}", icon=":material/delete:"):
                    sov["new"].pop(p, None)
                    for k in ("pos", "games", "gp", "year"):
                        sov.get(k, {}).pop(p, None)
                    pov.pop(p, None)
                    C.save_overrides(ov, "Removed")
                    st.rerun()
    # ---- departures and transfers
    with t_move:
        pg = C.tables()["player_games"]
        with st.form(f"sov_moves_{team}", border=True):
            out = st.multiselect("Remove from the roster (graduated, left the programme, out for the season)",
                                 [p for p in mine.pid if p not in sov.get("new", {})],
                                 format_func=lambda p: f"{c.names.get(p, p)} · {c.pos.get(p, '')} · {cmap.get(p, '')}",
                                 key=f"mv_out_{team}")
            recent = pg[pg.season >= C.CURRENT_SEASON - 3].drop_duplicates("pid", keep="last")
            others = recent[~recent.pid.isin(mine.pid)].sort_values("name")
            oth = others.set_index("pid").team
            add = st.multiselect("Add a player with D1 history (transfer in)", list(others.pid),
                                 format_func=lambda p: f"{c.names.get(p, p)} · {c.pos.get(p, '')} · last {team_name(oth.get(p, ''))}",
                                 key=f"mv_in_{team}")
            if st.form_submit_button("Save roster moves", type="primary", icon=":material/save:"):
                mv = sov.setdefault("moves", {})
                for p in out:
                    mv[p] = ""
                for p in add:
                    mv[p] = team
                C.save_overrides(ov, "Roster moves saved")
                st.rerun()
        base_ids = set(C.tables()["rosters"].query("team == @team").pid)
        mv = {p: t_ for p, t_ in sov.get("moves", {}).items() if t_ == team or p in base_ids}
        if mv:
            st.markdown("**Moves for this team**")
            for p, t_ in mv.items():
                k1, k2 = st.columns([5, 1])
                k1.write(f"{c.names.get(p, p)}: {'removed' if not t_ else ('added' if t_ == team else 'moved to ' + team_name(t_))}")
                if k2.button("Undo", key=f"sov_mv_undo_{p}", icon=":material/undo:"):
                    sov["moves"].pop(p, None)
                    C.save_overrides(ov, "Undone")
                    st.rerun()
    # ---- team strength
    with t_str:
        tadj = sov.setdefault("team", {}).setdefault(team, {})
        with st.form(f"sov_team_{team}", border=False):
            st.caption("Goals per game against an average team, on top of everything above. Use it for what player edits "
                       "can't capture (a coaching change, a new system).")
            a1, a2 = st.columns(2)
            att = a1.number_input("Attack", -6.0, 6.0, float(tadj.get("att", 0.0)), 0.1, format="%.1f")
            dfn = a2.number_input("Defence (negative = allows fewer)", -6.0, 6.0, float(tadj.get("def", 0.0)), 0.1, format="%.1f")
            if st.form_submit_button("Save team strength", type="primary", icon=":material/save:"):
                tadj["att"], tadj["def"] = att, dfn
                C.save_overrides(ov, f"{team_name(team)} strength saved")
                st.rerun()
    ids_all = set(mine.pid) | {p for p, t_ in sov.get("moves", {}).items() if p in set(C.tables()["rosters"].query("team == @team").pid)}
    if st.button(f"Reset all {team_name(team)} season changes", icon=":material/restart_alt:", key=f"sov_clear_{team}",
                 help="Removes this team's depth chart, positions, classes, expected games, ratings, added players, moves and strength"):
        ov.get("teams", {}).pop(team, None)
        sov.get("team", {}).pop(team, None)
        for k in ("pos", "games", "gp", "year", "moves"):
            for p in list(sov.get(k, {})):
                if p in ids_all:
                    sov[k].pop(p, None)
        for p in [p for p, d in sov.get("new", {}).items() if d.get("team") == team]:
            sov["new"].pop(p, None)
        for p in ids_all:
            pov.pop(p, None)
            ov.get("goalie_sv", {}).pop(p, None)
        C.save_overrides(ov, "Reset")
        st.rerun()


# ================================================================ LEAGUE
def page_results():
    ui.header("Results", kicker="League", sub="Every finished D1 game with the model's pre-game numbers (projected with only "
                                              "the games before it), box score one click away", meta=fresh())
    C.odds_toggle()
    C.sidebar_status()
    rg = C.lake("retro_games")
    g = C.tables()["games"]
    g = g[g.home.isin(C.d1()) | g.away.isin(C.d1())]
    yrs = sorted(g.season.unique(), reverse=True)
    c1, c2, c3, c4 = st.columns([1, 1.6, 1.4, 1.2])
    yr = c1.selectbox("Season", yrs, key="rs_yr")
    teams = c2.multiselect("Teams", sorted(set(g[g.season == yr].home) | set(g[g.season == yr].away), key=team_name),
                           placeholder="All teams", key="rs_teams", format_func=team_name)
    mode = c3.segmented_control("Projection lineups", ["Players who played", "Projected lineup"], default="Players who played",
                                key="rs_mode") or "Players who played"
    phase = c4.segmented_control("Games", ["All", "Regular season", "NCAA tournament"], default="All", key="rs_ph") or "All"
    x = g[g.season == yr].copy()
    if teams:
        x = x[x.home.isin(teams) | x.away.isin(teams)]
    if phase != "All":
        x = x[x.postseason == (phase == "NCAA tournament")]
    x = x.sort_values("date", ascending=False)
    r = rg[(rg["mode"] == ("actual" if mode.startswith("Players") else "projected"))].drop_duplicates("game_id").set_index("game_id") if len(rg) else pd.DataFrame()
    has = x.game_id.isin(r.index) if len(r) else pd.Series(False, index=x.index)
    if has.any():
        y = x[has].copy()
        rr = r.loc[y.game_id]
        y["p_home"], y["et"] = rr.p_home.to_numpy(), rr.exp_total.to_numpy()
        hw = (y.hg > y.ag).astype(int)
        a, b, c, d = st.columns(4)
        a.metric("Games with projections", len(y))
        b.metric("Winner picked", f"{((y.p_home > .5) == (hw == 1)).mean():.0%}")
        c.metric("Win-prob score", f"{((y.p_home - hw) ** 2).mean():.3f}", help="Brier score: 0.250 = coin flip; lower is better")
        d.metric("Avg miss on total", f"{((y.hg + y.ag) - y.et).abs().mean():.1f} goals")
    out = pd.DataFrame({"Date": x.date.dt.strftime("%a %b %d").to_numpy(), "A": x.away.map(lambda t: C.LOGO[t]).to_numpy(),
                        "H": x.home.map(lambda t: C.LOGO[t]).to_numpy(),
                        "Game": (x.away.map(team_name) + np.where(x.neutral, " vs ", " @ ") + x.home.map(team_name)).to_numpy(),
                        "Final": (x.ag.astype(int).astype(str) + " – " + x.hg.astype(int).astype(str)).to_numpy() + np.where(x.ot, " OT", ""),
                        "Round": np.where(x.postseason, x.ncaa_round.map({1: "Play-in", 2: "First round", 3: "Quarterfinal", 4: "Semifinal", 5: "Final"}), "")},
                       index=x.game_id.to_numpy())
    if has.any():
        out["Proj"] = [f"{r.xg_away[i]:.1f} – {r.xg_home[i]:.1f}" if i in r.index else "" for i in x.game_id]
        out["Home win %"] = [r.p_home[i] if i in r.index else np.nan for i in x.game_id]
        out["Model pick"] = [("✓ " if (r.p_home[i] > .5) == (hg > ag) else "✗ ") + abbr(h if r.p_home[i] > .5 else a_)
                             if i in r.index else "" for i, h, a_, hg, ag in zip(x.game_id, x.home, x.away, x.hg, x.ag)]
        out["Proj total"] = [r.exp_total[i] if i in r.index else np.nan for i in x.game_id]
        out["Total"] = (x.hg + x.ag).to_numpy()
    out, cfg = pct_cols(out, [c for c in ["Home win %"] if c in out])
    cfg["Proj total"] = st.column_config.NumberColumn(format="%.1f")
    if not x.postseason.any():
        out = out.drop(columns="Round")
    cfg["A"] = st.column_config.ImageColumn("", width=32, help="Away")
    cfg["H"] = st.column_config.ImageColumn("", width=32, help="Home")
    ev = st.dataframe(out, hide_index=True, width="stretch", height=min(700, ui.fit_height(len(out))), column_config=cfg,
                      on_select="rerun", selection_mode="single-row", key=f"rs_tbl_{yr}")
    st.caption("Select a row for its box score and projected vs actual. Projections are a backtest: today's model code with "
               "only each game's prior data. Box scores exist from 2013 (school sites) and 2022 (ncaa.com); earlier seasons list results only.")
    sel = ev.selection.rows if ev and ev.selection else []
    if sel:
        gid = int(out.index[sel[0]])
        gm = x.set_index("game_id").loc[gid]
        st.markdown(f"#### {team_name(gm.away)} {int(gm.ag)} {'vs' if gm.neutral else '@'} {team_name(gm.home)} {int(gm.hg)}"
                    f"{' (OT)' if gm.ot else ''} · {gm.date:%b %d, %Y}")
        if not len(actual_box(gid)):
            st.info("No box score for this game.")
            return
        t1, t2 = st.tabs(["Box score", "Projected vs actual"])
        with t1:
            box_score(gid, gm.home, gm.away)
        with t2:
            rp = C.lake("retro_players")
            rp = rp[(rp.game_id == gid) & (rp["mode"] == ("actual" if mode.startswith("Players") else "projected"))] if len(rp) else rp
            if rp.empty:
                st.info("No projection stored for this game.")
            else:
                a_ = actual_box(gid).drop_duplicates("pid").set_index("pid").assign(pts=lambda d: d.g + d.a)
                sk = rp[rp.Pos != "G"].copy()
                stats = ["pts", "g", "a", "sog", "gb", "fow"]
                for s in stats:
                    sk[f"{SHORT[s]} act"] = sk.player.map(a_[s])
                st.dataframe(pd.DataFrame({"Team": sk.Team.map(abbr), "Pos": sk.Pos, "Player": sk.Player,
                                           **{k: v for s in stats for k, v in
                                              ((f"{SHORT[s]} proj", sk[s].round(2)), (f"{SHORT[s]} act", sk[f"{SHORT[s]} act"]))}}),
                             hide_index=True, width="stretch", height=ui.fit_height(len(sk)))


def page_leaders():
    ui.header("Leaders", kicker="League", sub="Season leaders from D1 box scores (per game and totals)", meta=fresh())
    C.sidebar_status()
    pg = C.tables()["player_games"]
    yrs = sorted(pg.season.unique(), reverse=True)
    c1, c2, c3 = st.columns([1, 1.4, 1.2])
    yr = c1.selectbox("Season", yrs, key="ld_yr")
    basis = c2.segmented_control("Show", ["Totals", "Per game"], default="Totals", key="ld_basis") or "Totals"
    mingp = c3.number_input("Min games", 1, 20, 5 if basis == "Per game" else 1, key="ld_min")
    x = pg[(pg.season == yr)]
    fp = x[x.g_sec == 0].groupby("pid").agg(Player=("name", "last"), Team=("team", "last"), Pos=("pos", "last"), GP=("game_id", "nunique"),
                                             G=("g", "sum"), A=("a", "sum"), Shots=("sh", "sum"), SOG=("sog", "sum"), GB=("gb", "sum"),
                                             CT=("ct", "sum"), TO=("to", "sum"), FOW=("fow", "sum"), FOA=("foa", "sum"))
    fp["PTS"] = fp.G + fp.A
    fp = fp[fp.GP >= mingp]
    cls_yr = C.class_table()
    cols = ui.flow(3, 300, key="leaders")
    boards = [("Points", "PTS"), ("Goals", "G"), ("Assists", "A"), ("Ground balls", "GB"), ("Caused turnovers", "CT"), ("Faceoff wins", "FOW")]
    for i, (lab, col) in enumerate(boards):
        with cols[i % 3]:
            y = fp.assign(v=fp[col] / (fp.GP if basis == "Per game" else 1)).nlargest(10, "v")
            st.markdown(f"##### {lab}{' per game' if basis == 'Per game' else ''}")
            st.dataframe(pd.DataFrame({" ": y.Team.map(lambda t: C.LOGO[t]), "Player": y.Player, "Class": [cls_yr.get((p, yr), "") for p in y.index],
                                       "Team": y.Team.map(abbr), "GP": y.GP,
                                       lab: y.v.round(2 if basis == "Per game" else 0)}), hide_index=True, width="stretch",
                         column_config={" ": st.column_config.ImageColumn(" ", width=28)})
    fo = fp[fp.FOA >= 60].assign(pct=lambda d: d.FOW / d.FOA).nlargest(10, "pct")
    gk = x[x.g_sec > 0].groupby("pid").agg(Player=("name", "last"), Team=("team", "last"), GP=("game_id", "nunique"), SV=("sv", "sum"),
                                           GA=("ga", "sum"), MIN=("g_sec", lambda s: s.sum() / 60))
    gk = gk[gk.MIN >= 300].assign(pct=lambda d: d.SV / (d.SV + d.GA).clip(lower=1)).nlargest(10, "pct")
    c1, c2 = ui.flow(2, 400, key="leaders2")
    with c1:
        st.markdown("##### Faceoff % (60+ draws)")
        st.dataframe(pd.DataFrame({"Player": fo.Player, "Team": fo.Team.map(abbr), "FOW-FOA": fo.FOW.astype(int).astype(str) + "-" + fo.FOA.astype(int).astype(str),
                                   "FO%": (100 * fo.pct).round(1)}), hide_index=True, width="stretch")
    with c2:
        st.markdown("##### Save % (300+ minutes)")
        st.dataframe(pd.DataFrame({"Goalie": gk.Player, "Team": gk.Team.map(abbr), "GP": gk.GP, "SV": gk.SV, "GA": gk.GA,
                                   "SV%": gk.pct.round(3)}), hide_index=True, width="stretch")


def page_team_ratings():
    ui.header("Team ratings", kicker="League", sub="Model team strength today: goals per game vs an average D1 team on a "
                                                   "neutral field, split into attack and defence, with faceoff and clearing rates",
              meta=fresh())
    C.sidebar_status()
    tr = C.lake("ratings_teams")
    if tr.empty:
        st.info("Run the refresh to build team ratings.")
        return
    tr = tr[tr.team.isin(C.d1())].copy()
    from ncaa.refresh import conferences
    cf = conferences()
    e = float(np.exp(C.ctx(str(dt.date.today())).TR["base"]))
    tr["Attack"] = e * np.exp(tr.att) - e
    tr["Defence"] = e - e * np.exp(-tr.dfn)
    tr = tr.sort_values("margin", ascending=False).reset_index(drop=True)
    t = pd.DataFrame({"Rank": tr.index + 1, " ": tr.team.map(lambda x: C.LOGO[x]), "Team": tr.team.map(team_name),
                      "Conf": tr.team.map(cf).map(conf_name), "Rating": tr.margin, "Attack": tr.Attack, "Defence": tr.Defence,
                      "Faceoff %": 100 * tr.fo, "Clear %": 100 * tr.clr})
    st.dataframe(t, hide_index=True, width="stretch", height=min(900, ui.fit_height(len(t))),
                 column_config={" ": st.column_config.ImageColumn(" ", width=30),
                                "Rating": st.column_config.NumberColumn(format="%+.2f", help="Expected margin vs an average D1 team, neutral field"),
                                "Attack": st.column_config.NumberColumn(format="%+.2f", help="Goals scored above an average team"),
                                "Defence": st.column_config.NumberColumn(format="%+.2f", help="Goals prevented vs an average team"),
                                "Faceoff %": st.column_config.NumberColumn(format="%.1f"), "Clear %": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Team strength = a Poisson fit of every D1 score (opponent-adjusted, home field removed), recent games weighted "
               "more and earlier seasons regressed. Before the season it's last season's strength, pulled toward average.")


# ================================================================ RESEARCH
def page_history():
    ui.header("History", kicker="Research", sub="How the model has done: walk-forward backtest of game lines, prop "
                                                "calibration from retro projections, and the frozen live record", meta=fresh())
    C.sidebar_status()
    bt = C.lake("backtest_summary")
    t1, t2, t3 = st.tabs(["Game lines", "Player props", "Live record"])
    with t1:
        if bt.empty:
            st.info("Run `python -m ncaa.backtest` then `python -m ncaa.fit`.")
        else:
            st.dataframe(bt, hide_index=True, width="stretch")
            st.caption("Walk-forward: every game projected with only earlier games, coefficients fitted on earlier seasons. "
                       "'Team ratings only' = the score-based team model alone; 'Full model' adds the lineup that played, "
                       "both goalies and the faceoff matchup. Brier 0.250 = coin flip.")
    with t2:
        rp = C.lake("retro_players")
        if rp.empty:
            st.info("No retro projections yet (`python -m ncaa.retro 2025 2026`).")
        else:
            mode = st.segmented_control("Lineups", ["actual", "projected"], default="actual",
                                        format_func=lambda m: "Players who played" if m == "actual" else "Projected lineup", key="hp_mode") or "actual"
            pg = C.tables()["player_games"].assign(pts=lambda d: d.g + d.a).drop_duplicates(["game_id", "pid"])
            x = rp[(rp["mode"] == mode) & (rp.Pos != "G")].merge(pg[["game_id", "pid", "pts", "g", "a", "sog", "gb", "fow"]],
                                                                  left_on=["game_id", "player"], right_on=["game_id", "pid"], suffixes=("_p", ""))
            rows = []
            for s in ["pts", "g", "a", "sog", "gb", "fow"]:
                if f"{s}_line" not in x:
                    continue
                q = x.dropna(subset=[f"{s}_line", f"{s}_pline"])
                if s == "fow":
                    q = q[q.fow_p >= 3]
                if not len(q):
                    continue
                over = (q[s] > q[f"{s}_line"]).astype(int)
                p = q[f"{s}_pline"].astype(float)
                rows.append({"Stat": LONG[s], "Player-games": len(q), "Avg projected over %": p.mean(), "Actual over %": over.mean(),
                             "Brier": ((p - over) ** 2).mean(), "Coin-flip Brier": ((0.5 - over) ** 2).mean(),
                             "MAE (mean)": (q[s] - q[f"{s}_p"]).abs().mean()})
            t = pd.DataFrame(rows)
            t, cfg = pct_cols(t, ["Avg projected over %", "Actual over %"])
            cfg |= {"Brier": st.column_config.NumberColumn(format="%.4f"), "Coin-flip Brier": st.column_config.NumberColumn(format="%.4f"),
                    "MAE (mean)": st.column_config.NumberColumn(format="%.2f")}
            st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
            st.caption("Balanced line per player per game (the half-point line closest to 50/50). Calibrated = projected over % "
                       "close to actual over %; Brier below coin-flip = the model sorts overs from unders.")
            s = st.segmented_control("Calibration chart", ["pts", "g", "a", "sog", "gb"], format_func=lambda v: LONG[v], default="pts", key="hp_cal") or "pts"
            rungs = [c for c in x.columns if c.startswith(f"{s}_") and c.split("_")[1].isdigit()]
            cal = []
            for c_ in rungs:
                k = int(c_.split("_")[1])
                q = x[[c_, s]].dropna()
                q["bin"] = (q[c_] * 10).clip(0, 9.99).astype(int)
                for b, y in q.groupby("bin"):
                    if len(y) >= 30:
                        cal.append({"Projected": y[c_].mean(), "Actual": (y[s] >= k).mean(), "n": len(y), "Rung": f"{k}+"})
            if cal:
                import altair as alt
                cd = pd.DataFrame(cal)
                ln = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(color=MUTED, strokeDash=[4, 4]).encode(x="x:Q", y="x:Q")
                pts = alt.Chart(cd).mark_circle().encode(x=alt.X("Projected:Q", axis=alt.Axis(format="%")), y=alt.Y("Actual:Q", axis=alt.Axis(format="%")),
                                                         size="n:Q", color="Rung:N", tooltip=["Rung", alt.Tooltip("Projected:Q", format=".1%"),
                                                                                              alt.Tooltip("Actual:Q", format=".1%"), "n"])
                st.altair_chart((ln + pts).properties(height=360), width="stretch")
    with t3:
        pm = sorted(C.LAKE.parent.joinpath("prematch").glob("*.json"))
        if not pm:
            st.info("Frozen pre-game projections start with the 2027 season: the refresh job saves each game's projection on game "
                    "day so it can be graded against the result.")
        else:
            rows = [json.loads(p.read_text()) for p in pm]
            fz = pd.DataFrame(rows)
            s = C.schedule()
            fz = fz.merge(s[["key", "hg", "ag", "final"]], on="key", how="left")
            done = fz[fz.final.fillna(False)]
            if done.empty:
                st.info(f"{len(fz)} games frozen, none final yet.")
            else:
                hw = (done.hg > done.ag).astype(int)
                a, b, c = st.columns(3)
                a.metric("Graded games", len(done))
                b.metric("Winner picked", f"{((done.p_home > .5) == (hw == 1)).mean():.0%}")
                c.metric("Brier", f"{((done.p_home - hw) ** 2).mean():.3f}")
                st.dataframe(done[["key", "p_home", "exp_total", "hg", "ag"]], hide_index=True, width="stretch")


HOW = """
### What this is
Game lines, player props and season / NCAA tournament projections for **NCAA Division I men's lacrosse**, built only
from game data (no betting lines). Every price is a **true** probability (no margin), shown as a percentage or American odds.

### Data
- **Results** from ncaa.com scoreboards (every D1 game since 2013) through the open `ncaa-api` proxy.
- **Box scores and play-by-play** from ncaa.com (2022 on): goals, assists, shots, shots on goal, ground balls,
  turnovers, caused turnovers, saves, penalties. **Faceoffs** and **clears** come from the play-by-play (the box
  score's faceoff columns are empty), matched to players by name.
- **School box scores (2013 on)** from about 70 schools' athletics sites, archived once in `archive/`. They add player
  stats for 2013-2021, every game's **starters and starting positions**, **exact goalie minutes**, team clears /
  extra-man, and games ncaa.com does not list. Season rosters give listed positions (incl. LSM / SSDM / FO).
- **Rosters** from each school's athletics site (most run Sidearm), for the current season. When a site still shows
  last season's roster, graduating seniors are removed; teams without a readable roster use last season's box-score
  players. The Teams page shows each team's roster source.
- **Schedule** from ncaa.com, ESPN and school schedule pages, merged. Before every school has published, the season
  simulation fills a team's missing games with last season's matchups (marked as placeholders).
- **No player ids** exist in the public data, so a player is identified by name and team; transfers are linked when a
  name appears on one D1 team one season and another the next.

### Model
1. **Team strength:** a Poisson fit of every D1 score (attack and defence per team, home field), recent games weighted
   more and each earlier season regressed (college rosters turn over).
2. **Player ratings** per game vs an average opponent: shots, shooting %, assists, ground balls, caused turnovers,
   turnovers, faceoff win % and draws. Each is shrunk toward the position average by how much it repeats
   (shooting % heavily, shot volume lightly). Players with no D1 games start at a fraction of the position average.
3. **Goalies:** save % shrunk toward the D1 average.
4. **Expected goals per team** = team-strength goals × lineup quality (the active players' goal ratings vs the team's
   usual lineup) × opposing goalie × faceoff matchup × home field, with coefficients fitted walk-forward.
5. **Simulation** (10,000 games): scores, overtime (sudden death), then team goals, assists, shots, ground balls and
   faceoff wins shared out over the active players, so props add up to the game lines.
6. **Season:** the remaining schedule simulated with a per-season team-strength shock (larger before the season), then
   conference automatic bids, at-large selection, seeding and the 18-team NCAA bracket.

### What it can't see
- Line changes / minutes: college box scores have no time on field for field players.
- Incoming freshmen and transfers from outside D1 have no stats: they start at the position prior.
- Conference tournaments are approximated (the best conference record gets the automatic bid), and the selection
  committee is approximated by win % plus strength.

### Overrides
Change the model's **inputs**: who is active, the starting goalie and his save %, player ratings in real units, and
team attack / defence in goals. Season-long: transfers, positions, games missed, team strength.
"""


def page_model():
    ui.header("How it works", kicker="Research", sub="Data, model, limits", meta=fresh())
    C.sidebar_status()
    st.markdown(HOW)
    co = C.M.coef()
    st.markdown("##### Fitted game-model coefficients")
    st.json(co, expanded=False)


# ================================================================ NAVIGATION
_start = os.environ.get("APP_PAGE", "slate")
SECTIONS = {
    "Today": [("slate", page_slate, "Slate", ":material/view_agenda:"), ("game", page_game, "Game", ":material/sports:"),
              ("props", page_props, "Props", ":material/list_alt:"), ("lineups", page_lineups, "Lineups", ":material/groups:"),
              ("player", page_player, "Player", ":material/person:")],
    "Season": [("standings", page_standings, "Standings & NCAA odds", ":material/leaderboard:"),
               ("tournament", page_tournament, "NCAA tournament", ":material/emoji_events:"),
               ("tewaaraton", page_tewaaraton, "Tewaaraton", ":material/military_tech:"),
               ("season_players", page_season_players, "Player totals", ":material/format_list_numbered:"),
               ("teams", page_teams, "Teams", ":material/shield:")],
    "League": [("results", page_results, "Results", ":material/scoreboard:"), ("leaders", page_leaders, "Leaders", ":material/star:"),
               ("team_ratings", page_team_ratings, "Team ratings", ":material/insights:")],
    "Research": [("history", page_history, "History", ":material/history:"), ("model", page_model, "How it works", ":material/menu_book:")],
}
PAGES = {k: st.Page(f, title=t, icon=ic, url_path=k, default=_start == k)
         for items in SECTIONS.values() for k, f, t, ic in items}
st.navigation({sec: [PAGES[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
