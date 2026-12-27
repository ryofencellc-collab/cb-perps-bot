# Gold East-West sessions (written Dec 26 before any run)
Reason: Asian physical/central-bank buying in Asian hours, Western paper selling in US hours. Sources: Blose et al 2018
(overnight up, day down), Wei SSRN 7257240 (Jul 2024 - Aug 7 2026), World Gold Council mid-2026 session split.
Hours are taken from Wei, not from our data: Asia 00:00-08:00 UTC, Europe 08:00-14:30, US 14:30 -> 16:55 ET.
Costs: 0.35 points per round trip (MGC), also stressed at 0.70 points.
PRIMARY P1: long Asia every weekday, short US every weekday (2 trades a day, both sides, flat otherwise).
Secondary:
 S1 long Asia only. S2 short US only.
 S3 Asia follows the sign of the previous US session (cross-session momentum).
 S4 Elite Trader "Golden System" on gold: if 09:30->15:40 ET was up, long 15:40->09:30 next day, then short 09:30->15:40.
 S5 P1 with 60-day trend: Asia longs only when trend is up, US shorts only when trend is down.
Clean out-of-sample for Wei's claim: 2015 - Jul 21 2024, and Aug 8 - Dec 24 2026.
Pass = positive after costs before AND after the published sample, t-stat above 2 over all years, survives 0.70 cost.
Also re-run: prior-session high/low sweep, which never traded in the earlier script because of a date bug.

## Result of round 1 and round 2 plan (written before round 2 ran)
Round 1: P1, S1, S2, S3, S5 fail on the pre-registered pass rule. S4 (posted publicly Oct 2015) has gross t 2.7, fails net before mid-2024.
Round 2:
 G. Golden System split into legs, by year, times nudged, signal shuffled (is the US-up-day signal doing anything?).
 H. Session trend: each session (Asia, Europe, US) traded in the direction of that session's own sum of moves over the last 60 days
    (20 and 120 as robustness). Rides a session's bias until it fades. Long and short.
 I. Blended trend: average of sign over 20/60/120/250 days, sized to 15% yearly swings, max 2x. Compared to 60-day alone.
 J. Combination of what passes, on $10k with 1-ounce contracts.

## Round 3 plan (written before it ran)
Round 2: H failed. I: trend sized to swings is steadier than fixed 1x. G: only the overnight LONG leg after a US-up day is worth anything;
the day-short leg fails and is dropped (this choice was made after seeing the data, so it is weaker evidence).
Round 3: overnight leg (N) and 60-day trend sized to 15% swings, cap 2x (T), equal notional sizing rule for both (same leverage formula),
charging futures carry (Fed funds rate: longs pay, shorts receive), 6 rolls a year, and 1.0 point round trip on 1-ounce contracts.
Fixed combo = T + N at the same sizing. No weights are optimised.

## Round 4 plan: real GLD prices (written before it ran)
At 1.0 point cost on 1-ounce futures the overnight leg dies, so test it where it is cheap: GLD.
Rule N-GLD: if GLD close > open today, buy at the close, sell at the next open. Otherwise no overnight trade.
Rule T-GLD: 60-day trend on closes, long or short, sized 15%/30-day EWM volatility, cap 2x, signal lagged one day.
Combo: N + T, same sizing, no fitted weights. Costs: 1 bp per round trip, stress 2 and 3 bp; shorts pay 1% a year borrow;
any net long above 1x pays Fed funds + 1.5%. Years before 2015 were not used to design any of this session's choices.
Caveat: signal uses the closing price itself; a live order must use about 15:50 ET. Checked separately with 15:50 spot.

## Round 5 plan (written before it ran)
Round 4: the after-up-day signal is no better than random nights (43%). The effect is all nights. Combo N+T does not beat holding gold.
RULE "NIGHT/DAY" (ND): trend = close vs close 60 trading days ago.
 Trend up: long GLD from the close to the next open, flat in the day. Trend down: short GLD from open to close, flat at night.
 Same sizing (15% / 30-day vol, cap 2x). 1 bp per round trip, stress 2 and 3. Trend lengths 40/90/120/250 shown as robustness, not for picking.
Pass = Sharpe above sized buy-and-hold overall and in 2023-2026, both sides positive, positive in all three periods.
Also shown: all nights long; trend long nights only; the opposite rule (should lose).

## Round 6 plan (written before it ran) - last round
Round 5: Night/Day rule failed the pass rule (Sharpe 0.46 vs 0.67 for sized buy-and-hold; short side negative before 2023).
Six rounds in, any new winner is increasingly likely to be luck, so only published formulas are used, unmodified:
 B  = average sign of the 21, 63 and 252-day return (standard managed-futures blend), long/short, sized 15%, cap 2x.
 BT = B, but only when bonds agree (IEF 252-day adj. return up for longs, down for shorts), else half size.
Bar: positive in all three periods, both sides >= 0 in 2023-26, beats sized buy-and-hold on Sharpe or cuts its worst drop by a third.
