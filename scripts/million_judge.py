"""Judge the million-strategy search by the pre-registered rules (reports/million_prereg.md)."""
import os
import numpy as np, pandas as pd
from scipy import stats as st
OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
N_TRIED = 1_083_600
df = pd.read_parquet("/tmp/million.parquet")
df["p"] = 2 * st.norm.sf(np.abs(df.tr_t))
df = df.sort_values("p").reset_index(drop=True)
df["bh_pass"] = df.p <= 0.05 * (np.arange(1, len(df) + 1)) / N_TRIED
df.loc[df.index > df[df.bh_pass].index.max() if df.bh_pass.any() else -1, "bh_pass"] = False
df.loc[df.tr_t <= 0, "bh_pass"] = False  # only strategies that made money in training
sv = df[df.bh_pass]
print(f"strategies tried: {N_TRIED:,}; enough activity: {len(df):,}")
print(f"positive in training after the multiple-testing correction: {len(sv):,}")
print("by market:", sv.market.value_counts().to_dict())
fin = sv[(sv.ho_sharpe > 0.5) & (sv.ho_sharpe > sv.bh_hold)]
print(f"...and Sharpe > 0.5 AND beat buy-and-hold on 2023-2026: {len(fin):,}")
print("by market:", fin.market.value_counts().to_dict())
pd.set_option("display.width", 250)
cols = ["market","sig1","flip1","sig2","flip2","hold","mode","tr_sharpe","tr_t","ho_sharpe","bh_train","bh_hold"]
print("\nholdout check of survivors (median): train Sharpe", round(sv.tr_sharpe.median(),2), "-> holdout", round(sv.ho_sharpe.median(),2))
print("share of survivors still positive on holdout:", round((sv.ho_sharpe>0).mean(),2))
print("\nall final passers (top 40 by holdout Sharpe):")
print(fin.sort_values("ho_sharpe", ascending=False)[cols].head(40).round(2).to_string(index=False))
# signal families among final passers
fam = lambda s: ''.join(ch for ch in s if not ch.isdigit()).rstrip('_')
fin = fin.assign(f1=fin.sig1.map(fam), f2=fin.sig2.map(fam))
print("\nsignal families among passers:", pd.concat([fin.f1, fin.f2[fin.f2!='']]).value_counts().head(12).to_dict())
sv.to_csv(os.path.join(OUT, "million_train_survivors.csv.gz"), index=False, compression="gzip")
fin.to_csv(os.path.join(OUT, "million_final.csv"), index=False)
# what top-by-training looks like with no correction
top = df.sort_values("tr_sharpe", ascending=False).head(1000)
print(f"\nNaive top 1,000 by training Sharpe: train {top.tr_sharpe.median():.2f} -> holdout {top.ho_sharpe.median():.2f}")
