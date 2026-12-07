"""テクニカル指標計算モジュール（pandas / numpy のみで完結）"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_float(val: Any, digits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # 連続上昇で avg_loss == 0 の場合は 100、値動きゼロの場合は 50 とする
    rsi = rsi.where(avg_loss != 0, np.where(avg_gain > 0, 100.0, 50.0))
    return rsi


def compute_macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def compute_bollinger_bands(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def compute_vwap(df: pd.DataFrame, lookback: int = 20) -> float | None:
    if df.empty or "Volume" not in df.columns:
        return None
    sub = df.tail(lookback)
    vol = sub["Volume"].fillna(0)
    total_vol = vol.sum()
    if total_vol <= 0:
        return None
    typical_price = (sub["High"] + sub["Low"] + sub["Close"]) / 3.0
    return _safe_float((typical_price * vol).sum() / total_vol, 4)


def resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """1時間足OHLCVから4時間足OHLCVへリサンプリングする。"""
    if df_1h is None or df_1h.empty:
        return pd.DataFrame()
    if not isinstance(df_1h.index, pd.DatetimeIndex):
        return pd.DataFrame()
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    available_agg = {k: v for k, v in agg.items() if k in df_1h.columns}
    resampled = df_1h.resample("4h").agg(available_agg).dropna(subset=["Close"])
    return resampled


def analyze_timeframe(df: pd.DataFrame, timeframe_label: str) -> dict[str, Any]:
    """任意のOHLCVデータフレームから主要テクニカル指標を計算する。"""
    if df is None or df.empty or "Close" not in df.columns:
        return {
            "timeframe": timeframe_label,
            "available": False,
            "bars": 0,
        }

    close = df["Close"].dropna()
    bars = len(close)
    if bars < 5:
        return {
            "timeframe": timeframe_label,
            "available": False,
            "bars": bars,
        }

    digits = 4 if float(close.iloc[-1]) < 10 else 2
    latest_close = _safe_float(close.iloc[-1], digits)
    prev_close = _safe_float(close.iloc[-2], digits) if bars >= 2 else None
    change_pct = (
        _safe_float(((close.iloc[-1] / close.iloc[-2]) - 1.0) * 100.0, 2)
        if bars >= 2 and close.iloc[-2] != 0
        else None
    )

    sma_values = {}
    for w in (5, 25, 75, 200):
        if bars >= w:
            sma_val = close.rolling(w).mean().iloc[-1]
            sma_values[f"sma_{w}"] = _safe_float(sma_val, digits)
            if sma_val and sma_val != 0:
                sma_values[f"deviation_from_sma_{w}_pct"] = _safe_float(
                    ((close.iloc[-1] / sma_val) - 1.0) * 100.0, 2
                )
        else:
            sma_values[f"sma_{w}"] = None

    rsi_14 = _safe_float(compute_rsi(close, 14).iloc[-1], 2) if bars >= 15 else None

    macd_val = macd_sig = macd_hist = None
    if bars >= 35:
        m, s, h = compute_macd(close)
        macd_val = _safe_float(m.iloc[-1], digits)
        macd_sig = _safe_float(s.iloc[-1], digits)
        macd_hist = _safe_float(h.iloc[-1], digits)

    bb_upper = bb_mid = bb_lower = bb_pct_b = None
    if bars >= 20:
        u, mid, lo = compute_bollinger_bands(close, 20, 2.0)
        bb_upper = _safe_float(u.iloc[-1], digits)
        bb_mid = _safe_float(mid.iloc[-1], digits)
        bb_lower = _safe_float(lo.iloc[-1], digits)
        if u.iloc[-1] != lo.iloc[-1] and not np.isnan(u.iloc[-1]):
            bb_pct_b = _safe_float((close.iloc[-1] - lo.iloc[-1]) / (u.iloc[-1] - lo.iloc[-1]), 2)

    vol_latest = None
    vol_ratio_20 = None
    if "Volume" in df.columns:
        vol = df["Volume"].dropna()
        if len(vol) >= 1:
            vol_latest = int(vol.iloc[-1])
        if len(vol) >= 20:
            avg_v = vol.tail(20).mean()
            if avg_v > 0:
                vol_ratio_20 = _safe_float(vol.iloc[-1] / avg_v, 2)

    recent_20 = df.tail(min(20, bars))
    recent_60 = df.tail(min(60, bars))
    support_20 = _safe_float(recent_20["Low"].min(), digits) if "Low" in df.columns else None
    resistance_20 = _safe_float(recent_20["High"].max(), digits) if "High" in df.columns else None
    support_60 = _safe_float(recent_60["Low"].min(), digits) if "Low" in df.columns else None
    resistance_60 = _safe_float(recent_60["High"].max(), digits) if "High" in df.columns else None

    vwap_20 = compute_vwap(df, lookback=min(20, bars))

    # 簡易トレンド判定
    trend_hint = "調整/レンジ"
    s25 = sma_values.get("sma_25")
    s75 = sma_values.get("sma_75")
    if latest_close is not None and s25 is not None and s75 is not None:
        if latest_close > s25 > s75:
            trend_hint = "上昇トレンド優勢"
        elif latest_close < s25 < s75:
            trend_hint = "下降トレンド優勢"

    return {
        "timeframe": timeframe_label,
        "available": True,
        "bars": bars,
        "latest_bar_time": str(df.index[-1]),
        "latest_close": latest_close,
        "prev_close": prev_close,
        "change_pct": change_pct,
        "moving_averages": sma_values,
        "rsi_14": rsi_14,
        "macd": {
            "line": macd_val,
            "signal": macd_sig,
            "histogram": macd_hist,
        },
        "bollinger_bands_20_2": {
            "upper": bb_upper,
            "middle": bb_mid,
            "lower": bb_lower,
            "percent_b": bb_pct_b,
        },
        "vwap_20bars": vwap_20,
        "volume": {
            "latest": vol_latest,
            "ratio_vs_20bar_avg": vol_ratio_20,
        },
        "support_resistance": {
            "support_20bars": support_20,
            "resistance_20bars": resistance_20,
            "support_60bars": support_60,
            "resistance_60bars": resistance_60,
        },
        "trend_hint": trend_hint,
    }
