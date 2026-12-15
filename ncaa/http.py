"""Polite HTTP: one session, retries, global rate limit (the ncaa-api proxy allows 5 req/s per IP; we stay under)."""
import threading
import time

import requests

UA = {"User-Agent": "Mozilla/5.0 (ncaa-lacrosse research)"}
_s = requests.Session()
_s.headers.update(UA)
_s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8))
_lock = threading.Lock()
_next = [0.0]
MIN_GAP = 0.25          # seconds between request starts, all threads together (<= 4 req/s)


def _slot():
    with _lock:
        now = time.time()
        t = max(now, _next[0])
        _next[0] = t + MIN_GAP
    if t > now:
        time.sleep(t - now)


def get(url, params=None, timeout=60, tries=3, ok=(200,)):
    """GET with retries. Returns the Response for a status in `ok`, None for a clean 404/422, raises otherwise."""
    for i in range(tries):
        _slot()
        try:
            r = _s.get(url, params=params, timeout=timeout)
            if r.status_code in ok:
                return r
            if r.status_code in (404, 422):
                return None
            if r.status_code == 429:
                time.sleep(10)
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET failed: {url}")
