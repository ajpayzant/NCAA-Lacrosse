"""Score season_backtest variants: python research/season_eval.py  (imports season_backtest.run)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research"); import season_backtest as B
from ncaa import project as PJ

def score(D):
    out = {}
    for f, x in D.groupby("frac"):
        base = x.groupby("season").made.transform("mean")
        C = x[x.champion]
        hi = x.p_ncaa > 0.9
        out[f] = dict(wMAE=np.abs(x.proj_w - x.actual_w).mean(), cover=((x.actual_w >= x.w_p10) & (x.actual_w <= x.w_p90)).mean(),
                      ncaa_brier=((x.p_ncaa - x.made) ** 2).mean(), base=((base - x.made) ** 2).mean(),
                      hi90=f"{x[hi].made.mean():.2f}/{x[hi].p_ncaa.mean():.2f} n{hi.sum()}",
                      ff=((x.p_ff - x.made_ff) ** 2).mean(), champ_ll=-np.log(C.p_champ.clip(1e-4)).mean(),
                      top15=f"{C.p_champ[C.p_champ > .15].size}:{x[x.p_champ > .15].p_champ.sum():.1f}/{x[x.p_champ > .15].champion.sum()}")
    return pd.DataFrame(out).T

if __name__ == "__main__":
    T = PJ.load()
    for tsd in [float(a) for a in sys.argv[1:]] or [0.0]:
        D = pd.concat([B.run(T, s, f, tourney_sd=tsd) for f in (0.0, 0.5) for s in B.SEASONS])
        D.to_parquet(f"research/results/season_bt_tsd{tsd}.parquet")
        print(f"\n### tourney_sd {tsd}\n", score(D).round(4).to_string(), flush=True)
