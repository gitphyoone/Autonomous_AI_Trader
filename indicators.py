"""Deterministic indicator features. Only closed candles are passed in."""
import math

import pandas as pd


def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, float("nan"))
    out = 100 - (100 / (1 + rs))
    # No losses in the window -> RSI 100
    return out.where(~(loss == 0), 100.0)


def atr(df, period=14):
    high, low, close = (df[c].astype(float) for c in ("high", "low", "close"))
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def trend_label(e20, e50, e200):
    if e20 > e50 > e200:
        return "BULLISH"
    if e20 < e50 < e200:
        return "BEARISH"
    return "SIDEWAYS"


def features(df, digits):
    """Compact per-timeframe summary for the AI and the risk engine."""
    if len(df) < 210:
        raise ValueError(f"Need >= 210 candles, got {len(df)}")
    close = df["close"].astype(float)
    e20, e50, e200 = ema(close, 20), ema(close, 50), ema(close, 200)
    r = rsi(close)
    a = atr(df)
    last = {
        "close": float(close.iloc[-1]),
        "ema20": float(e20.iloc[-1]),
        "ema50": float(e50.iloc[-1]),
        "ema200": float(e200.iloc[-1]),
        "rsi14": float(r.iloc[-1]),
        "atr14": float(a.iloc[-1]),
    }
    if not all(math.isfinite(v) for v in last.values()) or last["atr14"] <= 0:
        raise ValueError("Invalid indicator values")

    window = df.tail(20)
    hi, lo = float(window["high"].max()), float(window["low"].min())
    rnd = lambda v: round(v, digits)
    return {
        "close": rnd(last["close"]),
        "trend": trend_label(last["ema20"], last["ema50"], last["ema200"]),
        "ema20": rnd(last["ema20"]),
        "ema50": rnd(last["ema50"]),
        "ema200": rnd(last["ema200"]),
        "ema20_slope_atr": round((float(e20.iloc[-1]) - float(e20.iloc[-6])) / last["atr14"], 2),
        "dist_from_ema20_atr": round((last["close"] - last["ema20"]) / last["atr14"], 2),
        "rsi14": round(last["rsi14"], 1),
        "rsi14_prev3": [round(float(v), 1) for v in r.iloc[-4:-1]],
        "atr14": rnd(last["atr14"]),
        "range20_high": rnd(hi),
        "range20_low": rnd(lo),
        "pos_in_range20_pct": round((last["close"] - lo) / (hi - lo) * 100, 1) if hi > lo else 50.0,
        "last5_closes": [rnd(float(v)) for v in close.tail(5)],
    }
