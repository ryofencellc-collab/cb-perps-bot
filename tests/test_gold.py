import numpy as np
import pandas as pd

from bot import gold


def _m1(rows, start="2022-01-10 23:00"):
    idx = pd.date_range(start, periods=len(rows), freq="15min", tz="UTC")
    a = np.array(rows, float)
    return pd.DataFrame({"o": a[:, 0], "h": a[:, 1], "l": a[:, 2], "c": a[:, 3], "utc": idx.to_numpy(),
                         "et": idx.tz_convert(gold.ET).tz_localize(None).to_numpy()})


ROWS = [
    (100, 101, 99, 100.5),      # 18:00 ET
    (100.5, 105, 100.4, 104.8),  # displacement up
    (104.8, 106, 103, 105.5),   # completes bullish FVG 101-103
    (105.5, 105.6, 102, 102.5),  # trades into gap, no close below
    (102.5, 102.6, 99.5, 100),  # closes below 101 -> short IFVG
    (100, 100.2, 94, 95),       # hits target
    (95, 96, 94, 95),
]


def test_ifvg_short_body_stop_and_target():
    lab = gold.Lab(_m1(ROWS))
    sig = lab.signals(18 * 60, 15, 540, 0)
    assert len(sig) == 1
    s = sig.iloc[0]
    assert s["dir"] == -1 and s["entry"] == 100
    assert abs(s["stop"] - 105.6) < 1e-9          # body extreme 105.5 + 0.1
    tr = lab.run(sig, 1.0, 0.0)
    risk = 5.6
    expect = (100 - gold.ENTRY_SLIP - (100 - risk) - gold.COMMISSION) / risk
    assert tr.iloc[0]["outcome"] == 1
    assert abs(tr.iloc[0]["R"] - expect) < 1e-9


def test_wick_and_zone_stops():
    lab = gold.Lab(_m1(ROWS))
    assert abs(lab.signals(18 * 60, 15, 540, 1).iloc[0]["stop"] - 106.1) < 1e-9
    assert abs(lab.signals(18 * 60, 15, 540, 2).iloc[0]["stop"] - 103.1) < 1e-9


def test_stop_first_when_both_hit_same_minute():
    rows = ROWS[:5] + [(100, 106, 94, 95), (95, 96, 94, 95)]
    lab = gold.Lab(_m1(rows))
    tr = lab.run(lab.signals(18 * 60, 15, 540, 0), 1.0, 0.0)
    assert tr.iloc[0]["outcome"] == -1 and tr.iloc[0]["R"] < -1


def test_no_signal_outside_window():
    lab = gold.Lab(_m1(ROWS))
    assert len(lab.signals(18 * 60, 15, 30, 0)) == 0
