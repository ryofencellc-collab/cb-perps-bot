"""Candidate strategies. Each returns a target direction per bar in [-1, 1],
computed only from data up to and including that bar's close.
The backtester trades it on the NEXT bar's open, so there is no lookahead."""
import numpy as np
import pandas as pd


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def donchian_breakout(df, entry=72, exit=24, allow_short=True):
    """Trend: go long on a new N-bar high, short on a new N-bar low, exit on shorter channel."""
    hi_e = df.high.rolling(entry).max().shift(1)
    lo_e = df.low.rolling(entry).min().shift(1)
    hi_x = df.high.rolling(exit).max().shift(1)
    lo_x = df.low.rolling(exit).min().shift(1)
    pos, out = 0, np.zeros(len(df))
    c = df.close.values
    for i in range(len(df)):
        if np.isnan(hi_e.iat[i]):
            continue
        if pos == 0:
            if c[i] > hi_e.iat[i]:
                pos = 1
            elif allow_short and c[i] < lo_e.iat[i]:
                pos = -1
        elif pos == 1 and c[i] < lo_x.iat[i]:
            pos = 0
        elif pos == -1 and c[i] > hi_x.iat[i]:
            pos = 0
        out[i] = pos
    return pd.Series(out, index=df.index)


def ema_trend(df, fast=24, slow=120, allow_short=True):
    """Trend: long when fast EMA above slow EMA, short when below."""
    f, s = ema(df.close, fast), ema(df.close, slow)
    sig = np.where(f > s, 1.0, -1.0 if allow_short else 0.0)
    sig[: slow] = 0
    return pd.Series(sig, index=df.index)


def tsmom(df, lookback=168, allow_short=True):
    """Time-series momentum: sign of the trailing N-bar return, reviewed every 24 bars."""
    ret = df.close.pct_change(lookback)
    sig = np.sign(ret).fillna(0)
    if not allow_short:
        sig = sig.clip(lower=0)
    held = sig.copy()
    held[:] = np.nan
    held.iloc[::24] = sig.iloc[::24]
    return held.ffill().fillna(0)


def rsi_reversion(df, low=25, high=75, exit_level=50, trend=200):
    """Mean reversion with the trend: buy oversold dips in uptrends, short overbought pops in downtrends."""
    r = rsi(df.close)
    t = ema(df.close, trend)
    pos, out = 0, np.zeros(len(df))
    for i in range(trend, len(df)):
        up = df.close.iat[i] > t.iat[i]
        if pos == 0:
            if up and r.iat[i] < low:
                pos = 1
            elif not up and r.iat[i] > high:
                pos = -1
        elif pos == 1 and (r.iat[i] > exit_level or not up):
            pos = 0
        elif pos == -1 and (r.iat[i] < exit_level or up):
            pos = 0
        out[i] = pos
    return pd.Series(out, index=df.index)


# name -> (function, parameter grid searched in-sample during walk-forward)
STRATEGIES = {
    "donchian": (donchian_breakout, [
        {"entry": e, "exit": x} for e in (48, 72, 120, 168) for x in (12, 24, 48) if x < e
    ]),
    "ema_trend": (ema_trend, [
        {"fast": f, "slow": s} for f in (12, 24, 48) for s in (96, 168, 336) if f < s
    ]),
    "tsmom": (tsmom, [{"lookback": n} for n in (72, 168, 336, 720)]),
    "rsi_reversion": (rsi_reversion, [
        {"low": lo, "high": 100 - lo, "trend": t} for lo in (20, 25, 30) for t in (100, 200, 400)
    ]),
}
