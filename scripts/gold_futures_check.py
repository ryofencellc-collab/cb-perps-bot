"""Micro gold futures (MGC, Yahoo 5-minute, last ~60 days) vs spot gold (Dukascopy): do the IFVG setups,
outcomes and volume match? 15-minute IFVG, all five session starts, body stop, 1:1, MGC costs (points)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold
from scripts import gold_lab as G
OUT = os.path.join(os.path.dirname(__file__), "..", "reports")

def from_yahoo(path):
    d = pd.read_csv(path); t = pd.to_datetime(d.time, utc=True)
    m = pd.DataFrame({"o": d.Open.to_numpy(float), "h": d.High.to_numpy(float), "l": d.Low.to_numpy(float),
                      "c": d.Close.to_numpy(float), "v": d.Volume.to_numpy(float)})
    m["utc"] = t.to_numpy(); m["et"] = t.dt.tz_convert(gold.ET).dt.tz_localize(None).to_numpy()
    m = m[(m.h >= m.l) & (m.l > 0)].reset_index(drop=True)
    return m

fut = from_yahoo("fut/2026-12-26/MGC_5m.csv")
spot = gold.load_m1()
t0, t1 = fut.utc.iloc[0], fut.utc.iloc[-1]
sp = spot[(spot.utc >= t0) & (spot.utc <= t1)].reset_index(drop=True)
# spot to 5-minute rows so both engines see identical bar resolution
k = pd.DatetimeIndex(sp.utc).floor("5min")
sp5 = sp.groupby(k).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum")).reset_index(names="utc")
sp5["et"] = pd.DatetimeIndex(sp5.utc).tz_convert(gold.ET).tz_localize(None)
rows = []
for name, m in (("MGC futures", fut), ("spot", sp5)):
    lab = gold.Lab(m)
    for s, smin in G.SESSIONS.items():
        sig = lab.signals(smin, 15, 540, 0)
        tr = lab.run(sig, 1.0, 0.0)
        for r in tr.itertuples():
            rows.append(dict(src=name, session=s, day=r.session.date(), entry_time=r.entry_time, dir=r.dir, R=r.R,
                             win=r.R > 0))
T = pd.DataFrame(rows)
a = T[T.src == "MGC futures"].set_index(["session", "day"]); b = T[T.src == "spot"].set_index(["session", "day"])
j = a.join(b, lsuffix="_fut", rsuffix="_spot", how="outer")
both = j.dropna(subset=["dir_fut", "dir_spot"])
same_dir = (both.dir_fut == both.dir_spot)
close_time = (both.entry_time_fut - both.entry_time_spot).abs() <= pd.Timedelta("15min")
print(f"overlap {t0.date()} -> {t1.date()}")
print(f"session-days with a setup: futures {a.shape[0]}, spot {b.shape[0]}, both {len(both)}")
print(f"same direction: {same_dir.mean():.0%}; same direction AND entry within 15 min: {(same_dir & close_time).mean():.0%}")
sm = both[same_dir & close_time]
print(f"for matching trades, same outcome (win/loss): {(sm.win_fut == sm.win_spot).mean():.0%}; "
      f"avg R futures {sm.R_fut.mean():.3f} vs spot {sm.R_spot.mean():.3f}")
print(f"all trades avg R: futures {a.R.mean():.3f} ({len(a)}) vs spot {b.R.mean():.3f} ({len(b)})")
# volume
vf = fut.set_index(pd.DatetimeIndex(fut.utc)).v.resample("15min").sum()
vs = sp5.set_index(pd.DatetimeIndex(sp5.utc)).v.resample("15min").sum()
jj = pd.concat([vf.rename("fut"), vs.rename("spot")], axis=1, sort=True).dropna()
jj = jj[(jj.fut > 0) & (jj.spot > 0)]
print(f"15-minute volume correlation (futures exchange volume vs spot tick volume): {jj.corr(method='spearman').iloc[0,1]:.2f}")
rf = np.log(fut.set_index(pd.DatetimeIndex(fut.utc)).c.resample("15min").last()).diff()
rs = np.log(sp5.set_index(pd.DatetimeIndex(sp5.utc)).c.resample("15min").last()).diff()
print(f"15-minute return correlation: {pd.concat([rf, rs], axis=1, sort=True).dropna().corr().iloc[0,1]:.3f}")
T.to_csv(os.path.join(OUT, "gold_futures_vs_spot_trades.csv"), index=False)
