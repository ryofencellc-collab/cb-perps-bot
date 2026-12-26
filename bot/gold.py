"""Gold IFVG engine: 1-minute XAUUSD data, ET-clock bars, FVG/IFVG signals, minute-level exits.

All prices in points (USD per ounce). MGC = $10 per point, GC = $100 per point.
"""
import glob
import gzip
import os

import numpy as np
import pandas as pd
from numba import njit

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "gold")
ET = "America/New_York"

# cost model (points), MGC basis
ENTRY_SLIP = 0.10
COMMISSION = 0.15
STOP_SLIP = 0.20
TICK = 0.10


def load_m1(data_dir=DATA_DIR, pattern="xauusd_m1_*.csv.gz"):
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"no gold files in {data_dir}")
    parts = []
    for f in files:
        with gzip.open(f, "rt") as fh:
            parts.append(pd.read_csv(fh))
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns=str.lower)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df = df[(df["high"] >= df["low"]) & (df["low"] > 0)]
    ts = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    loc = ts.dt.tz_convert(ET)
    out = pd.DataFrame({
        "o": df["open"].to_numpy(float), "h": df["high"].to_numpy(float),
        "l": df["low"].to_numpy(float), "c": df["close"].to_numpy(float),
        "v": df["volume"].to_numpy(float) if "volume" in df else np.zeros(len(df)),
    })
    out["utc"] = ts.to_numpy()
    out["et"] = loc.dt.tz_localize(None).to_numpy()  # naive ET wall clock
    return out.reset_index(drop=True)


def make_bars(m1, tf):
    """Aggregate 1-minute rows into tf-minute bars on the ET clock.
    Returns dict of arrays incl. start/end row index into m1 (end exclusive)."""
    key = m1["et"].dt.floor(f"{tf}min")
    # break groups when key changes (handles DST duplicate hour as separate runs)
    chg = np.r_[True, key.to_numpy()[1:] != key.to_numpy()[:-1]]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], len(m1)]
    o = m1["o"].to_numpy(); h = m1["h"].to_numpy(); l = m1["l"].to_numpy(); c = m1["c"].to_numpy()
    bo = o[starts]
    bc = c[ends - 1]
    bh = np.maximum.reduceat(h, starts)
    bl = np.minimum.reduceat(l, starts)
    bt = key.to_numpy()[starts]
    bv = np.add.reduceat(m1["v"].to_numpy(), starts) if "v" in m1 else np.zeros(len(starts))
    tr = np.maximum(bh - bl, np.maximum(np.abs(bh - np.r_[bc[0], bc[:-1]]), np.abs(bl - np.r_[bc[0], bc[:-1]])))
    atr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy()
    return {"t": bt, "o": bo, "h": bh, "l": bl, "c": bc, "s": starts, "e": ends, "atr": atr, "v": bv}


def daily_trend(m1, n=50):
    """+1/-1 per ET calendar date: prior completed 17:00-ET session close vs its n-session SMA."""
    et = m1["et"]
    sess = (et - pd.Timedelta(hours=18)).dt.normalize() + pd.Timedelta(days=1)  # session dated by its end day
    closes = m1.groupby(sess.to_numpy())["c"].last()
    sma = closes.rolling(n, min_periods=n).mean()
    sign = np.sign(closes - sma).shift(1)  # known before the session starts
    return sign  # index: session end date


def daily_regimes(m1):
    """Per session-end date, known before the session: 20d realized vol rank and |60d return| rank,
    each ranked against the prior 252 sessions (0..1)."""
    et = m1["et"]
    sess = (et - pd.Timedelta(hours=18)).dt.normalize() + pd.Timedelta(days=1)
    closes = m1.groupby(sess.to_numpy())["c"].last()
    lr = np.log(closes).diff()
    vol = lr.rolling(20).std()
    tr60 = np.log(closes).diff(60).abs()
    rank = lambda x: x.rolling(252, min_periods=120).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)
    return pd.DataFrame({"volrank": rank(vol).shift(1), "trendrank": rank(tr60).shift(1)})


def session_ids(times, start_min):
    """Session id = ET date of the session start for each bar time."""
    t = pd.DatetimeIndex(times)
    shifted = t - pd.Timedelta(minutes=start_min)
    return shifted.normalize().to_numpy(), ((t - shifted.normalize()).total_seconds() / 60 - start_min).to_numpy()


@njit(cache=True)
def _signals(bo, bh, bl, bc, batr, sid_code, mins_in, window_min, creator_mid, stop_mode,
             min_fvg_atr):
    """One signal per session: first inversion of an FVG formed after session start.
    Returns arrays (bar index, direction, entry, stop) with bar=-1 for no-signal sessions."""
    n = len(bo)
    nsess = sid_code.max() + 1
    out_bar = np.full(nsess, -1, np.int64)
    out_dir = np.zeros(nsess, np.int64)
    out_entry = np.zeros(nsess)
    out_stop = np.zeros(nsess)
    MAXF = 64
    f_dir = np.zeros(MAXF, np.int64); f_lo = np.zeros(MAXF); f_hi = np.zeros(MAXF); f_first = np.zeros(MAXF, np.int64)
    cur = -1; nf = 0; done = False
    for b in range(n):
        s = sid_code[b]
        if s != cur:
            cur = s; nf = 0; done = False
        if done:
            continue
        if mins_in[b] < 0 or mins_in[b] >= window_min:
            continue
        # 1) inversions of FVGs formed on earlier bars
        hit = -1
        for k in range(nf):
            if f_dir[k] == 1 and bc[b] < f_lo[k]:
                hit = k; break
            if f_dir[k] == -1 and bc[b] > f_hi[k]:
                hit = k; break
        if hit >= 0:
            d = -f_dir[hit]
            entry = bc[b]
            a = f_first[hit]
            if stop_mode == 0:   # body extreme
                ext = bo[a]
                for j in range(a, b + 1):
                    v = max(bo[j], bc[j]) if d == -1 else min(bo[j], bc[j])
                    if (d == -1 and v > ext) or (d == 1 and v < ext) or j == a:
                        ext = v
                stop = ext + 0.1 if d == -1 else ext - 0.1
            elif stop_mode == 1:  # wick extreme
                ext = bh[a] if d == -1 else bl[a]
                for j in range(a, b + 1):
                    if d == -1:
                        ext = max(ext, bh[j])
                    else:
                        ext = min(ext, bl[j])
                stop = ext + 0.1 if d == -1 else ext - 0.1
            elif stop_mode == 2:  # far edge of the inverted gap
                stop = (f_hi[hit] + 0.1) if d == -1 else (f_lo[hit] - 0.1)
            else:  # 1 ATR
                at = batr[b]
                if not at > 0:
                    done = True; continue
                stop = entry + at if d == -1 else entry - at
            done = True
            if (d == -1 and stop <= entry + 0.3) or (d == 1 and stop >= entry - 0.3):
                continue  # degenerate risk -> no trade this session
            out_bar[s] = b; out_dir[s] = d; out_entry[s] = entry; out_stop[s] = stop
            continue
        # 2) new FVG completed at b (needs b-2 >= 0)
        if b >= 2 and nf < MAXF:
            ok_creator = True
            if creator_mid == 1 and (sid_code[b - 1] != s or mins_in[b - 1] >= window_min):
                ok_creator = False
            if ok_creator:
                at = batr[b]
                if bl[b] > bh[b - 2]:
                    gap = bl[b] - bh[b - 2]
                    if not (min_fvg_atr > 0 and at > 0 and gap < min_fvg_atr * at):
                        f_dir[nf] = 1; f_lo[nf] = bh[b - 2]; f_hi[nf] = bl[b]; f_first[nf] = b - 2; nf += 1
                elif bh[b] < bl[b - 2]:
                    gap = bl[b - 2] - bh[b]
                    if not (min_fvg_atr > 0 and at > 0 and gap < min_fvg_atr * at):
                        f_dir[nf] = -1; f_lo[nf] = bh[b]; f_hi[nf] = bl[b - 2]; f_first[nf] = b - 2; nf += 1
    return out_bar, out_dir, out_entry, out_stop


@njit(cache=True)
def _simulate(mo, mh, ml, mc, entry_idx, deadline_idx, d, entry, stop, rr, be_frac):
    """Walk 1-minute rows. Returns (R after costs, exit_idx, outcome code 1=target,-1=stop,0=time,2=BE)."""
    risk = abs(entry - stop)
    fill = entry + d * ENTRY_SLIP_C
    target = entry + d * rr * risk
    trig = entry + d * be_frac * rr * risk
    cur_stop = stop
    be_on = False
    j = entry_idx
    while j < len(mo):
        if j >= deadline_idx:
            px = mo[j]
            r = (d * (px - fill) - COMM_C) / risk
            return r, j, 0
        if d == 1:
            if ml[j] <= cur_stop:
                px = min(cur_stop, mo[j]) - STOP_SLIP_C
                r = (px - fill - COMM_C) / risk
                return r, j, (2 if be_on else -1)
            if mh[j] >= target:
                r = (target - fill - COMM_C) / risk
                return r, j, 1
            if be_frac > 0 and (not be_on) and mh[j] >= trig:
                cur_stop = entry; be_on = True
        else:
            if mh[j] >= cur_stop:
                px = max(cur_stop, mo[j]) + STOP_SLIP_C
                r = (fill - px - COMM_C) / risk
                return r, j, (2 if be_on else -1)
            if ml[j] <= target:
                r = (fill - target - COMM_C) / risk
                return r, j, 1
            if be_frac > 0 and (not be_on) and ml[j] <= trig:
                cur_stop = entry; be_on = True
        j += 1
    return 0.0, len(mo) - 1, 0


@njit(cache=True)
def _simulate_all(mo, mh, ml, mc, ei, dl, dd, en, st, rr, be_frac):
    n = len(ei)
    R = np.zeros(n); ex = np.zeros(n, np.int64); oc = np.zeros(n, np.int64)
    for i in range(n):
        R[i], ex[i], oc[i] = _simulate(mo, mh, ml, mc, ei[i], dl[i], dd[i], en[i], st[i], rr, be_frac)
    return R, ex, oc


ENTRY_SLIP_C = ENTRY_SLIP
COMM_C = COMMISSION
STOP_SLIP_C = STOP_SLIP


class Lab:
    """Caches bars and signals so thousands of exit variants are cheap."""

    def __init__(self, m1):
        self.m1 = m1
        self.mo = m1["o"].to_numpy(); self.mh = m1["h"].to_numpy()
        self.ml = m1["l"].to_numpy(); self.mc = m1["c"].to_numpy()
        self.et = pd.DatetimeIndex(m1["et"]).as_unit("ns")
        self._bars = {}
        self._sig = {}
        self.trend = daily_trend(m1)
        self.regime = daily_regimes(m1)
        # deadline: next 16:55 ET at or after each minute
        etv = self.et
        day = etv.normalize()
        cut = day + pd.Timedelta(hours=16, minutes=55)
        cut = cut.where(etv < cut, cut + pd.Timedelta(days=1))
        cut_utc = cut.tz_localize(ET, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")
        self.cut_ns = cut_utc.as_unit("ns").asi8
        self.utc_ns = pd.DatetimeIndex(m1["utc"]).as_unit("ns").asi8
        self.et_ns = etv.asi8

    def bars(self, tf):
        if tf not in self._bars:
            self._bars[tf] = make_bars(self.m1, tf)
        return self._bars[tf]

    def signals(self, start_min, tf, window_min, stop_mode, creator_mid=0, min_fvg_atr=0.0):
        key = (start_min, tf, window_min, stop_mode, creator_mid, min_fvg_atr)
        if key in self._sig:
            return self._sig[key]
        B = self.bars(tf)
        sid, mins_in = session_ids(B["t"], start_min)
        codes, uniq = pd.factorize(sid, sort=True)
        bar, d, entry, stop = _signals(B["o"], B["h"], B["l"], B["c"], B["atr"], codes.astype(np.int64),
                                       mins_in.astype(np.float64), float(window_min), creator_mid,
                                       stop_mode, float(min_fvg_atr))
        m = bar >= 0
        bar = bar[m]
        res = pd.DataFrame({
            "session": pd.DatetimeIndex(uniq)[m], "bar": bar, "dir": d[m], "entry": entry[m], "stop": stop[m],
            "entry_idx": B["e"][bar],  # first minute after the inversion bar closes
        })
        res = res[res["entry_idx"] < len(self.mo)].reset_index(drop=True)
        # forced exit: next 16:55 ET after entry
        ent_ns = self.et_ns[res["entry_idx"].to_numpy()]
        dl_ns = self.cut_ns[res["entry_idx"].to_numpy()]
        res["deadline_idx"] = np.searchsorted(self.utc_ns, dl_ns)
        res["entry_time"] = self.et[res["entry_idx"].to_numpy()]
        # trend sign known before the session (indexed by session end date)
        tkey = (pd.DatetimeIndex(res["entry_time"]) - pd.Timedelta(hours=18)).normalize() + pd.Timedelta(days=1)
        res["trend"] = self.trend.reindex(tkey).to_numpy()
        reg = self.regime.reindex(tkey)
        res["volrank"] = reg["volrank"].to_numpy(); res["trendrank"] = reg["trendrank"].to_numpy()
        self._sig[key] = res
        return res

    def run(self, sig, rr, be_frac, trend_mode=0, max_hold_min=0, min_risk_bps=0.0):
        s = sig
        if min_risk_bps > 0:
            s = s[(s["stop"] - s["entry"]).abs() / s["entry"] * 1e4 >= min_risk_bps]
        if trend_mode == 1:
            s = s[s["dir"] == s["trend"]]
        elif trend_mode == 2:
            s = s[s["dir"] == -s["trend"]]
        n = len(s)
        R = np.zeros(n); ex = np.zeros(n, np.int64); oc = np.zeros(n, np.int64)
        ei = s["entry_idx"].to_numpy(); dl = s["deadline_idx"].to_numpy()
        if max_hold_min:
            dl = np.minimum(dl, ei + max_hold_min)
        dd = s["dir"].to_numpy(); en = s["entry"].to_numpy(); st = s["stop"].to_numpy()
        if n:
            R, ex, oc = _simulate_all(self.mo, self.mh, self.ml, self.mc, ei.astype(np.int64), dl.astype(np.int64),
                                      dd.astype(np.int64), en.astype(float), st.astype(float), float(rr),
                                      float(be_frac))
        out = s[["session", "entry_time", "dir", "entry", "stop", "volrank", "trendrank"]].copy()
        out["R"] = R; out["outcome"] = oc
        out["risk"] = np.abs(en - st)
        out["exit_time"] = self.et[ex] if n else pd.DatetimeIndex([])
        return out.reset_index(drop=True)


def stats(tr, years=None):
    if len(tr) == 0:
        return {"trades": 0}
    R = tr["R"].to_numpy()
    wins = R[R > 0].sum(); losses = -R[R < 0].sum()
    eq = np.cumsum(R)
    dd = (np.maximum.accumulate(np.r_[0, eq])[1:] - eq).max()
    yrs = pd.DatetimeIndex(tr["entry_time"]).year
    by = pd.Series(R).groupby(yrs).sum()
    span = (tr["entry_time"].iloc[-1] - tr["entry_time"].iloc[0]).days / 365.25
    tpy = len(R) / max(span, 0.25)
    sh = R.mean() / R.std(ddof=1) * np.sqrt(tpy) if len(R) > 2 and R.std() > 0 else 0
    return {
        "trades": len(R), "win": (R > 0).mean(), "avgR": R.mean(), "totR": R.sum(),
        "pf": wins / losses if losses > 0 else np.inf, "sharpe": sh, "maxddR": dd,
        "t": R.mean() / R.std(ddof=1) * np.sqrt(len(R)) if len(R) > 2 else 0,
        "pos_years": (by > 0).mean(), "worst_year": by.min(),
    }
