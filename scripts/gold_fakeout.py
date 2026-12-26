"""Fakeout test on the Reddit gold IFVG: is the first setup of the session a fake and the next one real?

All IFVG signals per session (15-minute, body stop, 1:1, from 18:00 ET), in time order. Policies:
  first          : first signal only (his rule)
  second_only    : skip the first, take the second
  second_chance  : take the first; only if it stops out, take the next signal after the exit
  up_to_N        : take signals one at a time (never overlapping), up to N per session
  fade_fakeout   : take the first; if it stops out, enter the opposite way at the stop-out price,
                   same risk distance, 1R target (betting the first move was the fake)
  fade_only      : don't take the first; only the opposite trade after the first would have stopped out
Costs on an MGC basis (bot/gold.py). Exit by 16:55 ET.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
SPLIT = pd.Timestamp("2023-01-01")
MAXS = 8


@njit(cache=True)
def all_signals(bo, bh, bl, bc, sid, mins_in, window_min):
    n = len(bo)
    out = np.full((n, 5), -1.0)   # session, bar, dir, entry, stop
    k = 0
    MAXF = 64
    fd = np.zeros(MAXF, np.int64); flo = np.zeros(MAXF); fhi = np.zeros(MAXF); ff = np.zeros(MAXF, np.int64)
    alive = np.zeros(MAXF, np.bool_)
    cur = -1; nf = 0; cnt = 0
    for b in range(n):
        s = sid[b]
        if s != cur:
            cur = s; nf = 0; cnt = 0
        if mins_in[b] < 0 or mins_in[b] >= window_min or cnt >= MAXS:
            continue
        for q in range(nf):
            if not alive[q]:
                continue
            hit = (fd[q] == 1 and bc[b] < flo[q]) or (fd[q] == -1 and bc[b] > fhi[q])
            if hit:
                alive[q] = False
                d = -fd[q]; a = ff[q]
                ext = max(bo[a], bc[a]) if d == -1 else min(bo[a], bc[a])
                for j in range(a, b + 1):
                    v = max(bo[j], bc[j]) if d == -1 else min(bo[j], bc[j])
                    if (d == -1 and v > ext) or (d == 1 and v < ext):
                        ext = v
                stop = ext + 0.1 if d == -1 else ext - 0.1
                if (d == -1 and stop > bc[b] + 0.3) or (d == 1 and stop < bc[b] - 0.3):
                    out[k, 0] = s; out[k, 1] = b; out[k, 2] = d; out[k, 3] = bc[b]; out[k, 4] = stop
                    k += 1; cnt += 1
                break
        if b >= 2 and nf < MAXF:
            if bl[b] > bh[b - 2]:
                fd[nf] = 1; flo[nf] = bh[b - 2]; fhi[nf] = bl[b]; ff[nf] = b - 2; alive[nf] = True; nf += 1
            elif bh[b] < bl[b - 2]:
                fd[nf] = -1; flo[nf] = bh[b]; fhi[nf] = bl[b - 2]; ff[nf] = b - 2; alive[nf] = True; nf += 1
    return out[:k]


def main():
    lab = gold.Lab(gold.load_m1())
    B = lab.bars(15)
    sid, mins_in = gold.session_ids(B["t"], 18 * 60)
    codes, uniq = pd.factorize(sid, sort=True)
    S = pd.DataFrame(all_signals(B["o"], B["h"], B["l"], B["c"], codes.astype(np.int64),
                                 mins_in.astype(np.float64), 540.0), columns=["sess", "bar", "dir", "entry", "stop"])
    S = S.astype({"sess": int, "bar": int, "dir": int})
    S["ei"] = B["e"][S["bar"].to_numpy()]
    S = S[S.ei < len(lab.mo)].reset_index(drop=True)
    MINRISK = float(os.environ.get("MINRISK_BPS", "0"))
    if MINRISK > 0:
        S = S[(S.entry - S.stop).abs() / S.entry * 1e4 >= MINRISK].reset_index(drop=True)
    S["dl"] = np.searchsorted(lab.utc_ns, lab.cut_ns[S.ei.to_numpy()])
    S["time"] = lab.et[S.ei.to_numpy()]
    S["k"] = S.groupby("sess").cumcount()

    def sim(ei, dl, d, en, st):
        R, ex, oc = gold._simulate_all(lab.mo, lab.mh, lab.ml, lab.mc, np.array([ei], np.int64), np.array([dl], np.int64),
                                       np.array([d], np.int64), np.array([en], float), np.array([st], float), 1.0, 0.0)
        return R[0], int(ex[0]), int(oc[0])

    rows = []
    for sess, g in S.groupby("sess"):
        g = g.sort_values("ei")
        sigs = list(g.itertuples())
        t0 = sigs[0].time
        first = sim(sigs[0].ei, sigs[0].dl, sigs[0].dir, sigs[0].entry, sigs[0].stop)
        rec = dict(time=t0, first=first[0])
        # second only
        rec["second_only"] = sim(sigs[1].ei, sigs[1].dl, sigs[1].dir, sigs[1].entry, sigs[1].stop)[0] if len(sigs) > 1 else np.nan
        # second chance: after first stops out, next signal entering after exit
        sc = first[0]
        if first[2] == -1:
            nxt = [s for s in sigs[1:] if s.ei > first[1]]
            if nxt:
                sc += sim(nxt[0].ei, nxt[0].dl, nxt[0].dir, nxt[0].entry, nxt[0].stop)[0]
        rec["second_chance"] = sc
        # up to N sequential
        for N in (2, 3, 8):
            tot, last_exit, taken = 0.0, -1, 0
            for s in sigs:
                if taken >= N:
                    break
                if s.ei <= last_exit:
                    continue
                r, ex, oc = sim(s.ei, s.dl, s.dir, s.entry, s.stop)
                tot += r; last_exit = ex; taken += 1
            rec[f"up_to_{N if N < 8 else 'all'}"] = tot
        # fade the fakeout
        fade = np.nan
        if first[2] == -1 and first[1] + 1 < sigs[0].dl:
            s0 = sigs[0]; risk = abs(s0.entry - s0.stop); px = s0.stop
            fade = sim(first[1] + 1, s0.dl, -s0.dir, lab.mo[first[1] + 1], lab.mo[first[1] + 1] + s0.dir * risk)[0]
        rec["fade_only"] = fade if not np.isnan(fade) else 0.0
        rec["fade_fakeout"] = first[0] + (fade if not np.isnan(fade) else 0.0)
        rec["n_signals"] = len(sigs)
        rows.append(rec)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "gold_fakeout_sessions.csv"), index=False)
    pols = ["first", "second_only", "second_chance", "up_to_2", "up_to_3", "up_to_all", "fade_fakeout", "fade_only"]
    tr = D.time < SPLIT
    out = []
    for p in pols:
        for part, m in (("2015-2022", tr), ("2023-2026", ~tr), ("all years", tr | ~tr)):
            x = D.loc[m, p].dropna()
            by = D.loc[m].groupby(D.loc[m].time.dt.year)[p].sum()
            out.append(dict(policy=p, period=part, days=len(x), avg_R_per_day=x.mean(), total_R=x.sum(),
                            t=x.mean() / x.std() * np.sqrt(len(x)), positive_years=f"{(by > 0).sum()}/{len(by)}"))
    O = pd.DataFrame(out); O.to_csv(os.path.join(OUT, f"gold_fakeout{os.environ.get('MINRISK_BPS', '')}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(f"sessions: {len(D)}, avg setups per session: {D.n_signals.mean():.2f}, sessions with 2+: {(D.n_signals > 1).mean():.0%}")
    print(f"first trade stopped out: {(D['first'] < 0).mean():.0%}")
    print(O.round(3).to_string(index=False))
    yr = D.groupby(D.time.dt.year)[pols].sum().round(1)
    print("\nTotal R by year:\n", yr.to_string())


if __name__ == "__main__":
    main()
