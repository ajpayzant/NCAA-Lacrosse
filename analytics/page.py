"""Page setup shared by every Analytics page: design system, sidebar, cross-page selection, small widgets."""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "projections"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import ui  # noqa: E402  (projections/ui.py: the same design system as the PLL tools)
from analytics import data as D  # noqa: E402
from ncaa.brand import COLOR, LEAGUE_LOGO, LOGO, TEAM_NAME, abbr, conf_name, logo, name as team_name, team_chip  # noqa: E402,F401

PAGES: dict = {}          # filled by analytics_app.py: key -> st.Page

EXTRA_CSS = """
<style>
.stat-card {border:1px solid var(--line); border-radius:10px; padding:10px 14px; background:var(--card); min-height:86px;
  margin-bottom:10px;}
.stat-label {font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; color:var(--ink2); font-weight:600;}
.stat-value {font-size:1.4rem; font-weight:700; color:var(--ink); line-height:1.2; display:flex; align-items:center; gap:8px;}
.stat-sub {font-size:.78rem; color:var(--ink2); margin-top:2px;}
.mini-card {border:1px solid var(--line); border-radius:10px; padding:10px 12px; background:var(--card); margin-bottom:10px;}
.mini-title {font-weight:700; font-size:.95rem; margin-bottom:6px; color:var(--ink);}
.mini-line {font-size:.84rem; line-height:1.6; color:var(--ink); display:flex; align-items:center; gap:6px;}
.mini-line b {margin-left:auto; font-variant-numeric:tabular-nums;}
.mini-line .m {color:var(--ink2); font-size:.76rem;}
.nav-card {border:1px solid var(--line); border-radius:10px; padding:11px 13px; background:var(--card); min-height:96px;
  margin-bottom:6px;}
.nav-q {font-weight:700; font-size:.95rem; margin-bottom:4px; color:var(--ink);}
.nav-b {font-size:.82rem; color:var(--ink2);}
.sec-note {font-size:.85rem; color:var(--ink2); margin:-6px 0 10px;}
.sb {display:flex; align-items:center; justify-content:space-between; gap:18px; border:1px solid var(--line);
  border-radius:12px; padding:14px 22px; background:var(--card); margin-bottom:14px;}
.sb .tm {flex:1; display:flex; align-items:center; gap:14px;} .sb .tm.h {justify-content:flex-end; text-align:right;}
.sb .nm {font-size:1.08rem; font-weight:700; color:var(--ink); text-wrap:balance;}
.sb {container-type:inline-size;}
@container (max-width: 700px) {.sb .nm {font-size:.9rem;} .sb .sc {font-size:1.7rem;} .sb .mid {min-width:96px; font-size:.72rem;}
  .sb .tm img, .sb .tm > span[title] {width:38px !important; height:38px !important; flex-basis:38px !important;}} .sb .rec {font-size:.8rem; color:var(--ink2);}
.sb .sc {font-size:2.3rem; font-weight:800; color:var(--ink); line-height:1; min-width:46px; text-align:center;}
.sb .sc.l {color:var(--ink2); font-weight:600;}
.sb .mid {text-align:center; color:var(--ink2); font-size:.82rem; min-width:150px;}
.thdr {display:flex; align-items:center; gap:18px; border-bottom:1px solid var(--line); padding-bottom:12px; margin-bottom:14px;}
.thdr .who {flex:1;} .thdr .kicker {font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:var(--acc); font-weight:650;}
.thdr .ttl {font-size:1.8rem; font-weight:700; color:var(--ink); line-height:1.15;} .thdr .sub {font-size:.9rem; color:var(--ink2);}
</style>
"""


def init_page(title: str, sub: str = "", kicker: str = ""):
    ui.setup()
    st.markdown(EXTRA_CSS, unsafe_allow_html=True)
    if title:
        ui.header(title, sub=sub, kicker=kicker, meta=fresh())
    _sidebar_footer()


def fresh() -> str:
    b = D.meta().get("built_at")
    if not b:
        return ""
    import datetime as dt
    t = pd.Timestamp(b)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return ui.fresh(t.tz_convert(dt.datetime.now().astimezone().tzinfo).tz_localize(None).isoformat())


def _sidebar_footer():
    m = D.meta()
    with st.sidebar:
        st.caption("NCAA D1 men's lacrosse · ncaa.com scores (2014+), box scores and play-by-play (2022+) · "
                   "stats only, no projections")


def section(title: str, note: str = ""):
    st.markdown(f"#### {title}")
    if note:
        st.markdown(f"<div class='sec-note'>{escape(note)}</div>", unsafe_allow_html=True)


def stat_card(label: str, value: str, sub: str | None = None, team: str | None = None, html_value: bool = False):
    v = value if html_value else escape(str(value))
    lg = logo(team, 26) if team else ""
    st.markdown(f"<div class='stat-card'><div class='stat-label'>{escape(label)}</div>"
                f"<div class='stat-value'>{lg}{v}</div>"
                f"{f'<div class=stat-sub>{escape(str(sub))}</div>' if sub else ''}</div>", unsafe_allow_html=True)


def nav_card(q: str, body: str):
    st.markdown(f"<div class='nav-card'><div class='nav-q'>{escape(q)}</div><div class='nav-b'>{escape(body)}</div></div>",
                unsafe_allow_html=True)


def team_header(team: str, sub: str = "", kicker: str = "Team"):
    st.markdown(f"<div class='thdr'>{logo(team, 72)}<div class='who'><div class='kicker'>{escape(kicker)}</div>"
                f"<div class='ttl'>{escape(team_name(team))}</div><div class='sub'>{escape(sub)}</div></div></div>",
                unsafe_allow_html=True)


def scoreboard(away: str, ag, home: str, hg, mid: str = "", away_sub: str = "", home_sub: str = ""):
    aw, hw = (ag > hg), (hg > ag)
    st.markdown(
        f"<div class='sb'><div class='tm'>{logo(away, 56)}<div><div class='nm'>{escape(team_name(away))}</div>"
        f"<div class='rec'>{escape(away_sub)}</div></div><div class='sc{'' if aw else ' l'}' style='margin-left:auto'>{int(ag)}</div></div>"
        f"<div class='mid'>{mid}</div>"
        f"<div class='tm h'><div class='sc{'' if hw else ' l'}' style='margin-right:auto'>{int(hg)}</div><div><div class='nm'>"
        f"{escape(team_name(home))}</div><div class='rec'>{escape(home_sub)}</div></div>{logo(home, 56)}</div></div>",
        unsafe_allow_html=True)


def leader_card(title: str, rows: list[tuple[str, str, str]]):
    """rows: (team, name, value)."""
    lines = "".join(f"<div class='mini-line'>{i + 1}. {logo(t, 16)} {escape(n)} <b>{escape(v)}</b></div>"
                    for i, (t, n, v) in enumerate(rows))
    st.markdown(f"<div class='mini-card'><div class='mini-title'>{escape(title)}</div>{lines}</div>", unsafe_allow_html=True)


# ---- selection shared between pages (session state + query params) --------------------------------------
def _qp(key, value):
    try:
        if value is None:
            st.query_params.pop(key, None)
        else:
            st.query_params[key] = str(value)
    except Exception:
        pass


def select(kind: str, value):
    st.session_state[f"sel_{kind}"] = value


def selected(kind: str, default=None):
    v = st.session_state.get(f"sel_{kind}")
    if v is None:
        v = st.query_params.get(kind)
    return v if v is not None else default


def link_to(page_key: str, label: str, **sel):
    """Page link that carries a selection (player=, team=, game=) to the target page."""
    for k, v in sel.items():
        if v is not None:
            st.session_state[f"sel_{k}"] = v
    if page_key in PAGES:
        st.page_link(PAGES[page_key], label=label, icon=":material/arrow_forward:")


def index_of(options, value, fallback: int = 0) -> int:
    try:
        return list(options).index(value)
    except ValueError:
        return fallback


def season_picker(label="Season", key="season", options=None, container=st):
    opts = options or D.seasons()
    cur = selected("season")
    try:
        cur = int(cur) if cur is not None else None
    except ValueError:
        cur = None
    s = container.selectbox(label, opts, index=index_of(opts, cur), format_func=D.season_label, key=key)
    select("season", s)
    return s


def team_picker(season: int | None = None, label="Team", key="team", container=st, teams=None):
    opts = teams or (D.teams_in(season) if season else sorted(D.d1(), key=team_name))
    t = container.selectbox(label, opts, index=index_of(opts, selected("team")), format_func=team_name,
                            key=key)
    select("team", t)
    return t


def scope_picker(key="scope", container=st):
    """All games (None), regular season (False) or NCAA tournament (True)."""
    v = container.segmented_control("Games", ["All", "Regular season", "NCAA tournament"], default="All", key=key)
    return None if v in (None, "All") else v == "NCAA tournament"


LOGO_CFG = st.column_config.ImageColumn(" ", width=40)
PCT = st.column_config.NumberColumn(format="percent")


def table(df: pd.DataFrame, cfg: dict | None = None, height: int | None = None, logo_team: str | None = None, **kw):
    """st.dataframe with an optional team-logo column first."""
    cfg = dict(cfg or {})
    df = df.copy()
    for c, v in cfg.items():      # percent columns: one decimal (82.1%, not 82.13%)
        if v is PCT and c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(3)
    if logo_team and logo_team in df:
        df = D.logo_col(df, logo_team)
        cfg[" "] = LOGO_CFG
        cfg.setdefault(logo_team, None)      # hide the raw slug column
    h = height if height is not None else min(620, ui.fit_height(len(df)))
    return st.dataframe(df, hide_index=True, width="stretch", height=h, column_config=cfg, **kw)
