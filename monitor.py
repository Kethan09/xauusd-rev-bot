import os
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

MIN_SCORE = 65
MAX_SCORE = 75
BAD_HOURS_UTC = {0, 3, 5, 8, 20}
SL_MULT = 1.5
RR_RATIO = 2.0
COOLDOWN_BARS = 4


def send_telegram(msg: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing. Message:\n", msg)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": msg}, timeout=15)
    r.raise_for_status()


def compute_rev_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna().copy()
    df["ema10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["ema30"] = df["Close"].ewm(span=30, adjust=False).mean()
    df["ema100"] = df["Close"].ewm(span=100, adjust=False).mean()

    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ),
    )
    df["atr"] = tr.rolling(14).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3
    esa = hlc3.ewm(span=9, adjust=False).mean()
    d = (hlc3 - esa).abs().ewm(span=9, adjust=False).mean()
    ci = (hlc3 - esa) / (0.015 * d.clip(lower=0.01))
    df["wt1"] = ci.ewm(span=12, adjust=False).mean()
    df["wt2"] = df["wt1"].rolling(3).mean()

    rmf = hlc3 * df["Volume"].replace(0, 1)
    pos_mf = np.where(hlc3 > hlc3.shift(1), rmf, 0.0)
    neg_mf = np.where(hlc3 < hlc3.shift(1), rmf, 0.0)
    mfr = (
        pd.Series(pos_mf, index=df.index).rolling(14).sum()
        / pd.Series(neg_mf, index=df.index).rolling(14).sum().replace(0, np.nan)
    )
    df["mfi"] = 100 - (100 / (1 + mfr))

    df["prev_high"] = df["High"].shift(1).rolling(15).max()
    df["prev_low"] = df["Low"].shift(1).rolling(15).min()
    df["bull_sweep"] = (df["Low"] < df["prev_low"]) & (df["Close"] > df["prev_low"])
    df["bear_sweep"] = (df["High"] > df["prev_high"]) & (df["Close"] < df["prev_high"])

    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["bb_upper"] = bb_mid + 2.2 * bb_std
    df["bb_lower"] = bb_mid - 2.2 * bb_std
    df["bull_climax"] = (df["Low"] <= df["bb_lower"]) & (df["Close"] > df["bb_lower"])
    df["bear_climax"] = (df["High"] >= df["bb_upper"]) & (df["Close"] < df["bb_upper"])

    rng = (df["High"] - df["Low"]).clip(lower=0.01)
    lw = np.minimum(df["Open"], df["Close"]) - df["Low"]
    uw = df["High"] - np.maximum(df["Open"], df["Close"])
    df["bull_reject"] = (
        (df["Close"] > df["Open"]) & ((df["Close"] - df["Low"]) / rng >= 0.6)
    ) | (lw / rng >= 0.45)
    df["bear_reject"] = (
        (df["Close"] < df["Open"]) & ((df["High"] - df["Close"]) / rng >= 0.6)
    ) | (uw / rng >= 0.45)

    stretch = (df["Close"] - df["ema30"]).abs() / df["atr"].clip(lower=0.01)
    df["over_bull"] = (df["Close"] < df["ema30"]) & (stretch >= 1.6)
    df["over_bear"] = (df["Close"] > df["ema30"]) & (stretch >= 1.6)

    wt_bull_turn = (
        ((df["wt1"] > df["wt2"]) & (df["wt1"].shift(1) <= df["wt2"].shift(1)))
        | (df["wt1"] > df["wt1"].shift(1))
    ) & (df["wt1"] <= -55 * 0.75)
    wt_bear_turn = (
        ((df["wt1"] < df["wt2"]) & (df["wt1"].shift(1) >= df["wt2"].shift(1)))
        | (df["wt1"] < df["wt1"].shift(1))
    ) & (df["wt1"] >= 55 * 0.75)

    ext_os = (df["wt1"] <= -55) | (df["rsi"] <= 28) | (df["mfi"] <= 22)
    ext_ob = (df["wt1"] >= 55) | (df["rsi"] >= 72) | (df["mfi"] >= 78)

    df["bull_score"] = np.clip(
        np.where(ext_os, 25, np.where(df["wt1"] <= -35, 15, 0))
        + df["bull_sweep"].astype(int) * 25
        + wt_bull_turn.astype(int) * 20
        + df["bull_climax"].astype(int) * 15
        + df["bull_reject"].astype(int) * 10
        + df["over_bull"].astype(int) * 10,
        0,
        100,
    )
    df["bear_score"] = np.clip(
        np.where(ext_ob, 25, np.where(df["wt1"] >= 35, 15, 0))
        + df["bear_sweep"].astype(int) * 25
        + wt_bear_turn.astype(int) * 20
        + df["bear_climax"].astype(int) * 15
        + df["bear_reject"].astype(int) * 10
        + df["over_bear"].astype(int) * 10,
        0,
        100,
    )

    df["hour_utc"] = (
        df.index.tz_convert("UTC").hour if df.index.tz is not None else df.index.hour
    )
    return df


def main():
    now_utc = datetime.now(timezone.utc)
    if now_utc.hour in BAD_HOURS_UTC:
        print(f"Skipping bad UTC hour: {now_utc.hour:02d}:00 UTC")
        return

    df = yf.download("GC=F", period="2d", interval="1m", progress=False, auto_adjust=True)
    if df.empty or len(df) < 120:
        print("Not enough 1m data returned.")
        return
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = compute_rev_signals(df)

    last_b, last_s = -999, -999
    recent_alerts = []
    start_check = max(110, len(df) - 6)

    for i in range(110, len(df) - 1):
        r = df.iloc[i]
        if r["hour_utc"] in BAD_HOURS_UTC:
            continue

        sig, score, tag = 0, 0, ""
        if (
            MIN_SCORE <= r["bull_score"] <= MAX_SCORE
            and r["bull_reject"]
            and (r["bull_sweep"] or r["bull_climax"])
            and (i - last_b >= COOLDOWN_BARS)
        ):
            sig, score, last_b = 1, int(r["bull_score"]), i
            tag = "SWEEP BUY ▲" if r["bull_sweep"] else "REV BUY ▲"
        elif (
            MIN_SCORE <= r["bear_score"] <= MAX_SCORE
            and r["bear_reject"]
            and (r["bear_sweep"] or r["bear_climax"])
            and (i - last_s >= COOLDOWN_BARS)
        ):
            sig, score, last_s = -1, int(r["bear_score"]), i
            tag = "SWEEP SELL ▼" if r["bear_sweep"] else "REV SELL ▼"

        if sig != 0 and i >= start_check:
            entry = float(r["Close"])
            risk = float(r["atr"]) * SL_MULT
            if sig == 1:
                sl = float(r["Low"]) - risk
                tp = entry + risk * RR_RATIO
            else:
                sl = float(r["High"]) + risk
                tp = entry - risk * RR_RATIO

            ts = df.index[i].tz_convert("UTC").strftime("%H:%M UTC") if df.index.tz else str(df.index[i])
            recent_alerts.append(
                f"🚨 XAU/USD {tag}\n"
                f"Time: {ts} | Score: {score}/100\n"
                f"Entry: {entry:.2f}\n"
                f"SL (1.5 ATR): {sl:.2f}\n"
                f"TP (1:2 R:R): {tp:.2f}\n"
                f"WT: {r['wt1']:.1f} | RSI: {r['rsi']:.1f} | MFI: {r['mfi']:.1f}"
            )

    if recent_alerts:
        msg = "\n\n---\n\n".join(recent_alerts)
        print(msg)
        send_telegram(msg)
    else:
        print(f"No qualifying REV 65-75 setup in last 5m ({now_utc.strftime('%H:%M UTC')}).")


if __name__ == "__main__":
    main()
