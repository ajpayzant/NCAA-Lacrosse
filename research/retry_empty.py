"""Re-fetch games whose box/pbp got cached empty (transient 5xx)."""
import sys, json, glob, os
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
from ncaa import sources as S
for kind in ("boxscore", "play-by-play"):
    ids = [os.path.basename(f)[:-5] for f in glob.glob(f"data/raw/{kind}/*.json")
           if os.path.getsize(f) <= 4]
    with ThreadPoolExecutor(3) as ex:
        ok = sum(x is not None for x in ex.map(lambda g: S.game_json(g, kind, refresh=True), ids))
    print(kind, "retried", len(ids), "now ok", ok)
