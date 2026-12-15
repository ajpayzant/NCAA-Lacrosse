"""Fetch 2027 rosters for every D1 team seen in 2025-26 (cached). Prints coverage."""
import sys, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
import pandas as pd
from ncaa import sources as S
from ncaa.paths import CURRENT_SEASON, LAKE

G = pd.read_parquet(LAKE / "schedule_ncaa.parquet")
teams = sorted(set(G[G.season >= 2025].home) | set(G[G.season >= 2025].away))
# only D1 programmes: teams with 5+ games in a season (drops D2/D3 guests)
cnt = pd.concat([G[G.season >= 2025].home, G[G.season >= 2025].away]).value_counts()
teams = sorted(cnt[cnt >= 10].index)
with ThreadPoolExecutor(3) as ex:
    res = dict(zip(teams, ex.map(lambda t: S.roster(t, CURRENT_SEASON), teams)))
ok = {t: len(r) for t, r in res.items() if r}
miss = [t for t, r in res.items() if not r]
labs = {t: r[0].get("season_label") for t, r in res.items() if r}
print(len(teams), "teams;", len(ok), "with rosters; missing:", miss)
print("season labels:", pd.Series(labs).value_counts().to_dict())
