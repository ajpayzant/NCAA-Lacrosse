"""Download every D1 men's scoreboard 2013-2026 and every box score + pbp from 2022. Resumable (cached)."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
from ncaa import sources as S
from ncaa.paths import FIRST_BOX_SEASON


def one(gid):
    return S.game_json(gid, "boxscore") is not None and S.game_json(gid, "play-by-play") is not None


seasons = [int(a) for a in sys.argv[1:]] or list(range(2013, 2027))
for s in seasons:
    days = list(S.season_dates(s))
    with ThreadPoolExecutor(4) as ex:
        boards = list(ex.map(S.scoreboard, days))
    ids = [g["game"]["url"].split("/")[-1] for b in boards for g in b if g["game"].get("gameState") == "final"]
    print(s, "final games", len(ids), flush=True)
    if s >= FIRST_BOX_SEASON:
        t = time.time()
        with ThreadPoolExecutor(4) as ex:
            ok = sum(ex.map(one, ids))
        print(s, "box+pbp", ok, "of", len(ids), f"{time.time()-t:.0f}s", flush=True)
