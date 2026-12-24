"""Strategy D: Hourly Range, 3-leg reverse  (the Bitcoin strategy, adapted to NSE) - back-test only.
Original (BTC): take one hour's high / low, round low DOWN and high UP to 250; trade only if the size is 500-1000.
  Leg 1 = first break of either edge: enter at that edge, stop at the OPPOSITE edge, TP = edge + size + 250.
  Leg 2 = if stopped, reverse at the opposite edge, TP = size + 500.   Leg 3 = if stopped again, reverse, TP = size + 750.
  After a TP or a leg-3 stop the next range starts at the next full hour.
Adapted to Nifty 50 stocks and the Nifty 50 index (5-minute candles); my choices where the rules were open:
  * "250 points" -> STEP = 0.15 % of the price.  Valid size = 2 to 4 steps (0.30 % - 0.60 %), like 500-1000 = 2-4 x 250.
    TP of leg k = size + k steps (like +250/+500/+750).  An invalid range moves on to the next hour.
  * NSE hours start at 9:15: ranges are 9:15-10:15, 10:15-11:15 ... 13:15-14:15.  A range waits for its first break
    until 15:10; everything still open is squared off at the close of the 15:10 candle (15:15).  After a finished
    sequence the next range is the next hour block.  So a day has at most a few sequences per stock.
  * Entry at the edge when a candle trades through it (a gap beyond it fills at the open); stop first if a candle
    touches both stop and TP; after a reversal the rest of that candle is ignored (cautious).
  * Every leg = Rs 1000 (equal risk per leg, because every leg's stop is one 'size' away).  Variant: Rs 1000/2000/4000 (doubling).
  * Cost 0.10 % per leg.  The index is only a test (cash index cannot be traded; futures would be needed).
Run:  python hrr.py [--adays 365] [--dry]
"""
import sys
from datetime import time as dtime, timedelta

import numpy as np
import pandas as pd

import backtest as bt
import ew_scan
from universe import NIFTY50

BASE = dict(step_pct=0.15, min_steps=2, max_steps=4, legs=3, sizing=(1, 1, 1), first_hour=9, last_block=13)
VARIANTS = [
    ("आधार (बराबर ₹)", {}),
    ("दोगुना 1-2-4", dict(sizing=(1, 2, 4))),
    ("सिर्फ़ 2 leg", dict(legs=2)),
    ("सिर्फ़ leg 1", dict(legs=1)),
    ("step 0.10%", dict(step_pct=0.10)),
    ("step 0.25%", dict(step_pct=0.25)),
    ("size 1-6 step", dict(min_steps=1, max_steps=6)),
]
COST = bt.COST
PER = bt.PER_TRADE
LBL = {"TP": "TP पर", "SL": "stop", "TIME": "3:15 पर"}


def leg_net(side, entry, exit_):
    g = (exit_ / entry - 1) * 100 if side == "LONG" else (entry / exit_ - 1) * 100
    return g - COST


def run_leg(idx, O, H, L, C, k0, side, entry, stop, tp, end, first_candle_skip):
    """Walk candles from k0 (k0 itself only when first_candle_skip is False). -> (why, exit, k)"""
    long_ = side == "LONG"
    for k in range(k0 + (1 if first_candle_skip else 0), end + 1):
        o = O[k]
        if k > k0 or first_candle_skip:                       # gap through stop / TP at the open
            if (long_ and o <= stop) or (not long_ and o >= stop):
                return "SL", o, k
            if (long_ and o >= tp) or (not long_ and o <= tp):
                return "TP", o, k
        if long_:
            if L[k] <= stop: return "SL", stop, k
            if H[k] >= tp: return "TP", tp, k
        else:
            if H[k] >= stop: return "SL", stop, k
            if L[k] <= tp: return "TP", tp, k
        if k == end:
            return "TIME", C[k], k
    return "TIME", C[end], end


def day_sequences(idx, O, H, L, C, p):
    """All sequences of one stock-day -> list of dicts(legs=[...])."""
    times = [t.time() for t in idx]
    end = max(i for i, t in enumerate(times) if t <= dtime(15, 10))
    seqs, hour = [], p["first_hour"]
    while hour <= p["last_block"]:
        b0 = next((i for i, t in enumerate(times) if t >= dtime(hour, 15)), None)
        b1 = next((i for i, t in enumerate(times) if t >= dtime(hour + 1, 15)), None)
        if b0 is None or b1 is None or b1 > end:
            break
        step = p["step_pct"] / 100 * O[b0]
        hi = np.ceil(H[b0:b1].max() / step - 1e-9) * step
        lo = np.floor(L[b0:b1].min() / step + 1e-9) * step
        size = hi - lo
        n_steps = int(round(size / step))
        if not (p["min_steps"] <= n_steps <= p["max_steps"]):
            hour += 1; continue
        # first break of either edge
        j = next((k for k in range(b1, end + 1) if H[k] > hi or L[k] < lo), None)
        if j is None:
            break                                              # no break all day
        both = H[j] > hi and L[j] < lo
        up = (H[j] > hi) if not both else (abs(O[j] - hi) <= abs(O[j] - lo))
        side = "LONG" if up else "SHORT"
        entry = max(O[j], hi) if up else min(O[j], lo)
        legs, k0, first = [], j, False
        for n in range(1, p["legs"] + 1):
            long_ = side == "LONG"
            stop = lo if long_ else hi
            tp = (hi if long_ else lo) + (1 if long_ else -1) * (size + n * step)
            why, ex, k = run_leg(idx, O, H, L, C, k0, side, entry, stop, tp, end, first)
            legs.append({"n": n, "side": side, "entry": float(entry), "exit": float(ex), "why": why,
                         "net": leg_net(side, entry, ex), "t_in": idx[k0], "t_out": idx[k],
                         "w": p["sizing"][min(n, len(p["sizing"])) - 1]})
            if why != "SL" or n == p["legs"] or k >= end:
                break
            side, entry, k0, first = ("SHORT" if long_ else "LONG"), ex, k, True   # reverse at the exit price
        seqs.append({"legs": legs, "t_in": legs[0]["t_in"], "t_out": legs[-1]["t_out"]})
        last = legs[-1]
        if last["why"] == "TIME" or k >= end:
            break
        t = idx[k]                                              # next block = first hh:15 after the exit candle
        hour = t.hour if t.minute < 15 else t.hour + 1
    return seqs


def scan(prep, p):
    p = {**BASE, **p}
    out = []
    for name, days in prep.items():
        for d, (idx, O, H, L, C, V, *_rest) in days.items():
            if len(idx) < 60:
                continue
            for s in day_sequences(idx, O, H, L, C, p):
                pnl = sum(PER * lg["w"] * lg["net"] / 100 for lg in s["legs"])
                inv = sum(PER * lg["w"] for lg in s["legs"])
                s.update(name=name, day=d, pnl=pnl, invested=inv, n_legs=len(s["legs"]), idx_=name == "NIFTY 50")
                out.append(s)
    return out


def stats(seqs):
    n = len(seqs)
    w = sum(s["pnl"] > 0 for s in seqs)
    pnl = sum(s["pnl"] for s in seqs)
    legs = [lg for s in seqs for lg in s["legs"]]
    return {"n": n, "legs": len(legs), "win": 100 * w / n if n else 0.0, "pnl": pnl,
            "avg": pnl / n if n else 0.0,
            "avg_pct": (100 * pnl / sum(s["invested"] for s in seqs)) if n else 0.0,
            "end": {k: sum(1 for s in seqs if s["legs"][-1]["why"] == k) for k in ("TP", "SL", "TIME")},
            "by_leg": [sum(1 for s in seqs if s["legs"][-1]["why"] == "TP" and s["n_legs"] == i) for i in (1, 2, 3)]}


def block_text(title, s):
    if not s["n"]:
        return f"*{title}*\n```\nकोई sequence नहीं बना\n```"
    return (f"*{title}* (हर leg ₹{PER:,.0f})\n```\n"
            f"sequence (trade)  : {s['n']}  ({s['legs']} leg)\n"
            f"Win % / Loss %    : {s['win']:.1f}% / {100 - s['win']:.1f}%\n"
            f"कुल लाभ/हानि      : ₹{s['pnl']:+,.0f}\n"
            f"प्रति sequence    : ₹{s['avg']:+.1f}  (लगे पैसे पर {s['avg_pct']:+.2f}%)\n"
            f"TP leg1/2/3 पर    : {s['by_leg'][0]} / {s['by_leg'][1]} / {s['by_leg'][2]}\n"
            f"तीनों stop        : {s['end']['SL']}\n"
            f"3:15 पर बंद       : {s['end']['TIME']}\n```")


def halves(seqs):
    days = sorted({s["day"] for s in seqs})
    cut = days[len(days) // 2] if days else None
    return cut, [s for s in seqs if s["day"] < cut], [s for s in seqs if s["day"] >= cut]


def year_text(seqs):
    rows = []
    for y in sorted({s["day"].year for s in seqs}):
        ys = [s for s in seqs if s["day"].year == y]
        w = sum(s["pnl"] > 0 for s in ys)
        rows.append(f"{y} {len(ys):6d} {100 * w / len(ys):5.1f}% {sum(s['pnl'] for s in ys):+9,.0f}")
    return "*साल-वार (आधार, शेयर)*\n```\nसाल  sequence  Win%     ₹ P&L\n" + "\n".join(rows) + "\n```" if rows else ""


def report(data5):
    keep = {k: v for k, v in data5.items() if k in set(NIFTY50) or k == "NIFTY 50"}
    import orb
    prep = orb.prepare(keep)
    first = min(df.index[0] for df in keep.values()); last = max(df.index[-1] for df in keep.values())
    rows, base = [], None
    for label, ch in VARIANTS:
        sq = scan(prep, ch)
        st_ = [s for s in sq if not s["idx_"]]
        if base is None:
            base = sq
        cut, a, b = halves(st_)
        fa, fb = stats(a), stats(b)
        rows.append(f"{label:<14}{fa['n']:5d}{fa['avg_pct']:+7.2f}|{fb['n']:5d}{fb['avg_pct']:+7.2f}")
    stocks = [s for s in base if not s["idx_"]]
    index = [s for s in base if s["idx_"]]
    msgs = [f"*D: Hourly Range 3-leg (BTC strategy का NSE रूप)* — आधार नियम\n_{first:%d %b %Y} – {last:%d %b %Y}; "
            f"step 0.15%, size 2–4 step, लागत 0.10% प्रति leg_\n\n"
            + block_text("Nifty 50 शेयर", stats(stocks)) + "\n" + block_text("Nifty 50 index (सिर्फ़ परख)", stats(index)),
            year_text(stocks),
            "*वेरिएंट: लगे पैसे पर औसत % प्रति sequence* (शेयर)\n```\n"
            + f"{'':14}ट्रेन n  avg%|टेस्ट n  avg%\n" + "\n".join(rows) + "\n```\n"
            "_पहला हिस्सा चुनने के लिए, दूसरा जाँचने के लिए (तारीख़ के बीच से बँटा)। 'दोगुना' में leg 2 और 3 में 2x और 4x रकम लगती है। "
            "औसत% > 0 दोनों हिस्सों में हो तभी रुचिकर, और वह भी पक्का सबूत नहीं। केवल जानकारी, निवेश सलाह नहीं।_"]
    return [m for m in msgs if m]


def main():
    adays, dry = 365, "--dry" in sys.argv
    if "--adays" in sys.argv:
        adays = max(30, min(1200, int(sys.argv[sys.argv.index("--adays") + 1])))
    data5 = bt.load_history5(adays)
    if len(data5) < 40:
        msg = "⚠️ Strategy D का टेस्ट नहीं हो पाया (5-मिनट का डेटा कम मिला)।"
        print(msg) if dry else ew_scan.send_text(msg)
        return
    for m in report(data5):
        print(m, "\n") if dry else ew_scan.send_text(m)


if __name__ == "__main__":
    main()
