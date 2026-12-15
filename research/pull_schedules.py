import sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
import pandas as pd
from ncaa import sources as S
from ncaa.paths import CURRENT_SEASON, LAKE
G = pd.read_parquet(LAKE / "schedule_ncaa.parquet")
cnt = pd.concat([G[G.season >= 2025].home, G[G.season >= 2025].away]).value_counts()
teams = sorted(cnt[cnt >= 10].index)
with ThreadPoolExecutor(3) as ex:
    res = dict(zip(teams, ex.map(lambda t: S.school_schedule(t, CURRENT_SEASON), teams)))
ok = {t: len(r) for t, r in res.items() if r}
print(len(ok), "of", len(teams), "schedules; missing", [t for t in teams if t not in ok])
