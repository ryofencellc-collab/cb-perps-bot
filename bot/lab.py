"""Research lab v2: continuous position sizing, many strategy families, portfolio-level
walk-forward, multiple-testing control (deflated Sharpe) and an untouched holdout year.

Signals are in [-1, 1], computed from data up to a bar's close and executed at the next
bar's open. Daily signals are stamped on the last hourly bar of each UTC day.
"""
import math

import numpy as np
import pandas as pd
from numba import njit

from bot import config as C

# ----------------------------------------------------------------------------- engine


@njit(cache=True)
def _engine(o, c, frac, decide, cs, eq0, side_cost, fund_bar, band, max_lev):
    n = len(o)
    eq = np.empty(n)
    eq[0] = eq0
    cash = eq0
    pos = 0
    avg = 0.0
    seg = 0.0
    segs = np.zeros(n)
    nseg = 0
    turnover = 0.0
    for i in range(1, n):
        if decide[i]:
            px = o[i]
            e = cash + pos * cs * (px - avg)
            tgt = 0
            per = px * cs
            f = frac[i - 1]
            if e > 0 and f == f and f != 0.0:
                raw = f * e / per
                k = int(round(abs(raw)))
                if k == 0 and abs(raw) >= 0.35:
                    k = 1
                cap = int(max_lev * e // per)
                if k > cap:
                    k = cap
                tgt = k if raw > 0 else -k
            d = tgt - pos
            flip = (tgt > 0 and pos <= 0) or (tgt < 0 and pos >= 0) or (tgt == 0 and pos != 0)
            big = abs(d) >= max(1.0, band * abs(pos))
            if d != 0 and (flip or big):
                realized = pos * cs * (px - avg)
                cost = abs(d) * per * side_cost
                cash += realized - cost
                turnover += abs(d) * per
                closing = pos != 0 and (tgt == 0 or (tgt > 0) != (pos > 0))
                if closing:
                    seg += realized - abs(pos) * per * side_cost
                    segs[nseg] = seg
                    nseg += 1
                    seg = -abs(tgt) * per * side_cost
                else:
                    seg += realized - cost
                pos = tgt
                avg = px
        if pos != 0:
            fc = abs(pos) * cs * c[i] * fund_bar
            cash -= fc
            seg -= fc
        eq[i] = cash + pos * cs * (c[i] - avg)
        if eq[i] <= 0:
            for j in range(i, n):
                eq[j] = 0.0
            segs[nseg] = seg
            nseg += 1
            pos = 0
            break
    if pos != 0:
        segs[nseg] = seg + pos * cs * (c[n - 1] - avg) - abs(pos) * cs * c[n - 1] * side_cost
        nseg += 1
    return eq, segs[:nseg], turnover


def simulate(df, signal, cs, eq0, cost_mult=1.0, target_vol=None, max_lev=None, band=0.5, decide=None):
    """Run one market. signal: Series in [-1,1]. Returns (equity Series, segment pnls, turnover)."""
    target_vol = C.TARGET_ANNUAL_VOL if target_vol is None else target_vol
    max_lev = C.MAX_LEVERAGE if max_lev is None else max_lev
    vol = df.close.pct_change().rolling(24 * 30, min_periods=24 * 10).std() * math.sqrt(8760)
    frac = (signal.reindex(df.index).fillna(0) * np.minimum(max_lev, target_vol / vol)).values
    if decide is None:
        decide = np.ones(len(df), dtype=np.bool_)
    eq, segs, to = _engine(df.open.values, df.close.values, frac.astype(np.float64), decide, float(cs),
                           float(eq0), (C.FEE_PER_SIDE + C.SLIPPAGE_PER_SIDE) * cost_mult,
                           C.FUNDING_APR * cost_mult / 8760, float(band), float(max_lev))
    return pd.Series(eq, index=df.index), segs, to


def metrics(eq, segs, turnover=0.0):
    d = eq.resample("1D").last().dropna()
    r = d.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    sd = r.std()
    gw, gl = segs[segs > 0].sum(), -segs[segs < 0].sum()
    return {
        "return": float(eq.iloc[-1] / eq.iloc[0] - 1),
        "cagr": float((max(eq.iloc[-1], 1e-9) / eq.iloc[0]) ** (1 / years) - 1),
        "sharpe": float(r.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0,
        "max_drawdown": float(-(eq / eq.cummax() - 1).min()),
        "trades": int(len(segs)),
        "win_rate": float((segs > 0).mean()) if len(segs) else 0.0,
        "profit_factor": float(gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0),
        "skew": float(r.skew()) if len(r) > 3 else 0.0,
        "kurt": float(r.kurt() + 3) if len(r) > 3 else 3.0,
        "days": int(len(r)),
        "turnover_x": float(turnover / eq.iloc[0] / years),
    }

# ----------------------------------------------------------------------------- features


def daily(df):
    """Daily bars stamped at the last hourly bar of each UTC day (so values are known then)."""
    g = df.groupby(df.index.floor("1D"))
    d = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                      "close": g.close.last(), "stamp": g.apply(lambda x: x.index[-1])})
    return d.set_index("stamp")


def to_hourly(sig_daily, idx):
    return sig_daily.reindex(idx).ffill().fillna(0).clip(-1, 1)


def daily_decide(idx):
    """Only rebalance at the first bar of each UTC day."""
    h = idx.hour
    return np.asarray(h == 0)

# ----------------------------------------------------------------------------- strategies


def s_tsmom(df, d, lookback_days=7):
    return to_hourly(np.sign(d.close.pct_change(lookback_days)), df.index)


def s_tsmom_ens(df, d, horizons=(7, 14, 30, 60, 90, 180)):
    sig = sum(np.sign(d.close.pct_change(h)).fillna(0) for h in horizons) / len(horizons)
    return to_hourly(sig, df.index)


def _ewmac(d, pairs):
    px_vol = d.close.diff().ewm(span=36, min_periods=20).std()
    out = 0
    for s, l in pairs:
        x = (d.close.ewm(span=s).mean() - d.close.ewm(span=l).mean()) / px_vol
        z = x / x.abs().ewm(span=365, min_periods=60).mean()   # unit average magnitude
        out = out + np.tanh(z)
    return (out / len(pairs)).clip(-1, 1)


def s_ewmac(df, d, speed="slow"):
    pairs = {"slow": [(8, 24), (16, 48), (32, 96)], "fast": [(2, 8), (4, 16), (8, 32)],
             "all": [(2, 8), (4, 16), (8, 32), (16, 48), (32, 96)]}[speed]
    return to_hourly(_ewmac(d, pairs), df.index)


def s_ma_ens(df, d, mas=(10, 20, 50, 100, 200)):
    above = sum((d.close > d.close.rolling(m).mean()).astype(float) for m in mas) / len(mas)
    sig = 2 * above - 1
    sig[d.close.rolling(max(mas)).mean().isna()] = 0
    return to_hourly(sig, df.index)


def s_donchian_6h(df, d, n=40):
    h6 = df.resample("6h", label="right", closed="left").agg(
        {"high": "max", "low": "min", "close": "last"}).dropna()
    h6.index = h6.index - pd.Timedelta(hours=1)  # stamp at the last hourly bar inside the block
    hi, lo = h6.high.rolling(n).max().shift(1), h6.low.rolling(n).min().shift(1)
    pos, out = 0.0, np.zeros(len(h6))
    cl = h6.close.values
    for i in range(len(h6)):
        if not np.isnan(hi.iat[i]):
            if cl[i] > hi.iat[i]:
                pos = 1.0
            elif cl[i] < lo.iat[i]:
                pos = -1.0
        out[i] = pos
    return pd.Series(out, index=h6.index).reindex(df.index).ffill().fillna(0)

# ----------------------------------------------------------------------------- overlays


def o_long_bias(sig, short_weight=0.3):
    return sig.where(sig > 0, sig * short_weight)


def o_atr_stop(df, sig, mult=2.5, atr_hours=24 * 14):
    """Trailing stop: once price retraces mult*ATR from the best price since entry, go flat
    until the base signal changes sign (fresh trend)."""
    tr = pd.concat([df.high - df.low, (df.high - df.close.shift()).abs(), (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    atr = (tr.rolling(atr_hours).mean() * math.sqrt(24)).values  # ~daily ATR scale
    s, c = sig.values, df.close.values
    out = np.zeros(len(s))
    best, stopped, side = 0.0, False, 0
    for i in range(len(s)):
        cur = 0 if s[i] == 0 else (1 if s[i] > 0 else -1)
        if cur != side:
            side, stopped, best = cur, False, c[i]
        if side == 0 or np.isnan(atr[i]):
            out[i] = s[i]
            continue
        best = max(best, c[i]) if side > 0 else min(best, c[i])
        if not stopped and ((side > 0 and c[i] < best - mult * atr[i]) or (side < 0 and c[i] > best + mult * atr[i])):
            stopped = True
        out[i] = 0.0 if stopped else s[i]
    return pd.Series(out, index=sig.index)


def o_agree(sig, ref):
    """Only hold a position when the reference signal (e.g. BTC trend) points the same way."""
    ref = ref.reindex(sig.index).ffill().fillna(0)
    return sig.where(np.sign(sig) == np.sign(ref), 0.0)

# ----------------------------------------------------------------------------- deflated Sharpe


def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _norm_ppf(p):
    # Acklam approximation is plenty here
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def deflated_sharpe(sr_ann, n_trials, sr_ann_std, days, skew, kurt):
    """Probability the true Sharpe > 0 after accounting for n_trials strategies tried
    (Bailey & Lopez de Prado 2014). Inputs annualized; converted to daily internally."""
    if n_trials < 2 or days < 30:
        return float("nan")
    sr = sr_ann / math.sqrt(365)
    sd = max(sr_ann_std / math.sqrt(365), 1e-9)
    g = 0.5772156649
    sr0 = sd * ((1 - g) * _norm_ppf(1 - 1 / n_trials) + g * _norm_ppf(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-9))
    return _norm_cdf((sr - sr0) * math.sqrt(days - 1) / denom)


# ----------------------------------------------------------------------------- leveraged engine with liquidation

@njit(cache=True)
def _engine_liq(o, h, lo, c, frac, decide, cs, eq0, side_cost, fund_bar, band, max_lev, maint):
    """Like _engine, but checks intrabar worst case (low for longs, high for shorts) and liquidates
    the account when equity falls below maint x notional, as an exchange would."""
    n = len(o)
    eq = np.empty(n)
    eq[0] = eq0
    cash = eq0
    pos = 0
    avg = 0.0
    liquidated = False
    for i in range(1, n):
        if liquidated:
            eq[i] = 0.0
            continue
        if decide[i]:
            px = o[i]
            e = cash + pos * cs * (px - avg)
            tgt = 0
            per = px * cs
            f = frac[i - 1]
            if e > 0 and f == f and f != 0.0:
                raw = f * e / per
                k = int(round(abs(raw)))
                if k == 0 and abs(raw) >= 0.35:
                    k = 1
                cap = int(max_lev * e // per)
                if k > cap:
                    k = cap
                tgt = k if raw > 0 else -k
            d = tgt - pos
            flip = (tgt > 0 and pos <= 0) or (tgt < 0 and pos >= 0) or (tgt == 0 and pos != 0)
            big = abs(d) >= max(1.0, band * abs(pos))
            if d != 0 and (flip or big):
                cash += pos * cs * (px - avg) - abs(d) * per * side_cost
                pos = tgt
                avg = px
        if pos != 0:
            worst = lo[i] if pos > 0 else h[i]
            e_worst = cash + pos * cs * (worst - avg)
            if e_worst <= maint * abs(pos) * cs * worst:
                liquidated = True
                eq[i] = 0.0
                continue
            cash -= abs(pos) * cs * c[i] * fund_bar
        eq[i] = cash + pos * cs * (c[i] - avg)
    return eq


def simulate_liq(df, signal, cs, eq0, target_vol, max_lev, cost_mult=1.0, band=0.5, decide=None, maint=0.05):
    vol = df.close.pct_change().rolling(24 * 30, min_periods=24 * 10).std() * math.sqrt(8760)
    frac = (signal.reindex(df.index).fillna(0) * np.minimum(max_lev, target_vol / vol)).values
    if decide is None:
        decide = np.ones(len(df), dtype=np.bool_)
    eq = _engine_liq(df.open.values, df.high.values, df.low.values, df.close.values, frac.astype(np.float64),
                     decide, float(cs), float(eq0), (C.FEE_PER_SIDE + C.SLIPPAGE_PER_SIDE) * cost_mult,
                     C.FUNDING_APR * cost_mult / 8760, float(band), float(max_lev), float(maint))
    return pd.Series(eq, index=df.index)
