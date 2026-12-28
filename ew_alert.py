"""Hourly job (10:20-15:20 IST): follows the open paper trades of strategy A (stop / target / 3:15 exit)
and sends a message only when a paper trade closes, plus the full summary on the last run of the day.
Strategy B (Elliott Wave) has been removed from live alerts and paper trading.
Run:   python ew_alert.py [--dry] [--force]
"""
import sys
from datetime import datetime

import pandas as pd

import paper
from ew_scan import IST, send_text


def paper_run(now, dry=False):
    """Settle open A paper trades on 5-minute candles and report. Never crashes the job."""
    try:
        st = paper.load(now)
        five = {}
        a_open = paper.open_names(st, "A")
        if a_open:
            import candles
            oldest = min(pd.Timestamp(p["sig_time"]).date() for m in paper.MODES
                         for p in st["books"][paper.key("A", m)]["open"])
            span = min(55, max(7, (now.date() - oldest).days + 3))   # reach back to the oldest open trade
            five = candles.load({n: n + ".NS" for n in a_open}, span, 2, now, interval="5m")
        lines = paper.settle(st, {}, five, now)
        if not dry:
            paper.save(st)
        text = "\n".join(lines)
        if now.hour >= 15:                                   # last run of the day: full summary
            text = (text + "\n\n" if text else "") + paper.summary(st)
        if text:
            print(text) if dry else send_text(text)
        else:
            print("no paper trade closed this hour")
    except Exception as e:
        print(f"paper trading step failed: {e!r}", file=sys.stderr)


def main():
    now = datetime.now(IST)
    if now.weekday() >= 5 and "--force" not in sys.argv:
        print("Weekend - market closed."); return
    paper_run(now, dry="--dry" in sys.argv)


if __name__ == "__main__":
    main()
