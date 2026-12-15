"""Where user overrides live (same design as the PLL tool).

On Streamlit Cloud the disk is wiped on redeploy, so overrides go to a secret GitHub gist (one shared set for every
visitor), configured in Streamlit secrets:
    gist_id      = "<id of a secret gist with a file named ncaa_overrides.json>"
    github_token = "<fine-grained token with Gists: read and write>"
Without them (running locally) overrides are data/overrides/overrides.json.

Layout: {"players": {pid: {...}}, "goalie_sv": {pid: sv}, "teams": {TEAM: {...}}, "season": {...},
         "updated": iso}
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
FILE = Path(os.environ.get("NCAA_OVERRIDES_FILE", ROOT / "data" / "overrides" / "overrides.json"))
GIST_FILE = "ncaa_overrides.json"
CACHE_SECS = 10
_cache: dict = {"at": 0.0, "data": None}


def _secret(name: str) -> str | None:
    v = os.environ.get(name.upper())
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def backend() -> str:
    return "gist" if _secret("gist_id") and _secret("github_token") else "file"


def on_cloud() -> bool:
    return str(ROOT).startswith("/mount/src")


def _headers() -> dict:
    return {"Authorization": f"Bearer {_secret('github_token')}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}


def load() -> dict:
    if backend() == "file":
        return json.loads(FILE.read_text()) if FILE.exists() else {}
    if _cache["data"] is not None and time.time() - _cache["at"] < CACHE_SECS:
        return json.loads(json.dumps(_cache["data"]))
    r = requests.get(f"https://api.github.com/gists/{_secret('gist_id')}", headers=_headers(), timeout=20)
    r.raise_for_status()
    f = r.json().get("files", {}).get(GIST_FILE) or {}
    content = f.get("content") or "{}"
    if f.get("truncated") and f.get("raw_url"):
        content = requests.get(f["raw_url"], headers=_headers(), timeout=20).text
    data = json.loads(content or "{}")
    _cache.update(at=time.time(), data=data)
    return json.loads(json.dumps(data))


def save(data: dict) -> None:
    data = clean(data)
    data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if backend() == "file":
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(data, indent=1))
        return
    body = {"files": {GIST_FILE: {"content": json.dumps(data, indent=1)}}}
    r = requests.patch(f"https://api.github.com/gists/{_secret('gist_id')}", headers=_headers(), json=body, timeout=20)
    r.raise_for_status()
    _cache.update(at=time.time(), data=data)


def clean(d: dict) -> dict:
    """Drop empty entries so 'no overrides' really is {}."""
    def prune(x):
        if isinstance(x, dict):
            y = {k: prune(v) for k, v in x.items()}
            return {k: v for k, v in y.items() if v not in ({}, [], None, "", 0, 0.0)}
        return x
    return prune({k: v for k, v in (d or {}).items() if k != "updated"})


def count(d: dict) -> int:
    d = clean(d)
    n = len(d.get("players", {})) + len(d.get("goalie_sv", {}))
    for t in d.get("teams", {}).values():
        n += len(t.get("scratch", [])) + len(t.get("add", [])) + bool(t.get("goalie")) + bool(t.get("att")) + bool(t.get("def"))
    s = d.get("season", {})
    n += sum(len(s.get(k, {})) for k in ("team", "moves", "games", "gp", "year", "new", "pos"))
    return n
