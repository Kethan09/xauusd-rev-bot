import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

TELEGRAM_BOT_TOKEN = ""   # Optional: paste your bot token
TELEGRAM_CHAT_ID = ""     # Optional: paste your chat ID

MIN_SCORE, MAX_SCORE = 65, 75
BAD_HOURS_UTC = {0, 3, 5, 8, 20}
SL_MULT, RR_RATIO = 1.5, 2.0

def send_telegram(msg):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        data={"chat_id": TELEGRAM_CHAT_ID, "text": msg},
        timeout=15
    )

last_alert_time = None
print("🚀 Live REV Support 1m Scanner started (checks every 60s)...")

while True:
    try:
        now_utc = datetime.now(timezone.utc)
        if now_utc.hour in BAD_HOURS_UTC:
            print(f"[{now_utc.strftime('%H:%M UTC')}] Bad hour — skipping.")
        else:
            df = yf.download("GC=F", period="2d", interval="1m", progress=False, auto_adjust=True)
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
            df = compute_rev_signals(df)  # uses the function from earlier
            r = df.iloc[-2]               # last closed 1m candle
            ts = df.index[-2]

            sig, tag = 0, ""
            if MIN_SCORE <= r["bull_score"] <= MAX_SCORE and r["bull_reject"] and (r["bull_sweep"] or r["bull_climax"]):
                sig, tag = 1, "SWEEP BUY ▲" if r["bull_sweep"] else "REV BUY ▲"
            elif MIN_SCORE <= r["bear_score"] <= MAX_SCORE and r["bear_reject"] and (r["bear_sweep"] or r["bear_climax"]):
                sig, tag = -1, "SWEEP SELL ▼" if r["bear_sweep"] else "REV SELL ▼"

            if sig != 0 and ts != last_alert_time:
                last_alert_time = ts
                entry = float(r["Close"])
                risk = float(r["atr"]) * SL_MULT
                sl = (float(r["Low"]) - risk) if sig == 1 else (float(r["High"]) + risk)
                tp = (entry + risk * RR_RATIO) if sig == 1 else (entry - risk * RR_RATIO)
                score = int(r["bull_score"] if sig == 1 else r["bear_score"])

                msg = (
                    f"🚨 XAU/USD {tag} | Score: {score}/100\n"
                    f"Entry: {entry:.2f} | SL: {sl:.2f} | TP (1:2): {tp:.2f}"
                )
                print(msg)
                send_telegram(msg)
            else:
                print(f"[{now_utc.strftime('%H:%M UTC')}] Scanning... Price: {r['Close']:.2f} | Bull: {int(r['bull_score'])} | Bear: {int(r['bear_score'])}")
    except Exception as e:
        print(f"Error: {e}")
    time.sleep(60)
