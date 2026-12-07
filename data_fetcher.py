"""市場データ・ファンダメンタルズ・マクロ指標・欠損項目取得モジュール"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Any

import pandas as pd
import yfinance as yf

from config import MACRO_TICKERS
from technicals import analyze_timeframe, resample_to_4h

JST = timezone(timedelta(hours=9))


def now_jst_iso() -> str:
    return datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S JST")


def _clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"])


def _safe_num(val: Any, digits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if pd.isna(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def fetch_macro_indicators() -> dict[str, Any]:
    """マクロ経済分析に必要な主要市場指標を取得する。"""
    fetched_at = now_jst_iso()
    indicators: dict[str, Any] = {}
    missing: list[str] = []

    for label, ticker in MACRO_TICKERS.items():
        try:
            hist = _clean_yf_df(yf.Ticker(ticker).history(period="1mo", interval="1d"))
            if len(hist) >= 2:
                latest = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2])
                chg_pct = ((latest / prev) - 1.0) * 100.0 if prev != 0 else 0.0
                indicators[label] = {
                    "ticker": ticker,
                    "latest": round(latest, 4 if latest < 10 else 2),
                    "prev_close": round(prev, 4 if prev < 10 else 2),
                    "change_pct": round(chg_pct, 2),
                    "as_of": str(hist.index[-1]),
                }
            else:
                missing.append(f"{label} ({ticker})")
        except Exception as e:
            missing.append(f"{label} ({ticker}): {e}")

    # 無料API(yfinance)で直接取得できないマクロ項目を明記
    missing.extend(
        [
            "最新の米国・日本CPIおよびPCE発表詳細（自動API未連携）",
            "最新の米国雇用統計（非農業部門雇用者数・失業率）詳細（自動API未連携）",
            "ハイイールド債・投資適格債の信用スプレッド詳細（FRED未連携）",
            "株式市場の最新資金フロー（機関・個人・海外投資家別売買動向）",
            "最新の政治・選挙・地政学イベント詳細（ニュース検索またはWeb Groundingで補完が必要）",
        ]
    )

    usdjpy = 150.0
    if "ドル円 (USD/JPY)" in indicators:
        usdjpy = float(indicators["ドル円 (USD/JPY)"]["latest"])

    return {
        "fetched_at": fetched_at,
        "usdjpy_rate": usdjpy,
        "indicators": indicators,
        "missing_macro_fields": missing,
    }


def fetch_screening_snapshot(tickers: list[str], asset_class: str) -> pd.DataFrame:
    """Stage 1: 定量スクリーニング用に複数銘柄のサマリーを高速取得する。"""
    rows: list[dict[str, Any]] = []
    fetched_at = now_jst_iso()

    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        if not ticker:
            continue
        try:
            t = yf.Ticker(ticker)
            hist_1d = _clean_yf_df(t.history(period="6mo", interval="1d"))
            if hist_1d.empty:
                continue

            ta = analyze_timeframe(hist_1d, "日足")
            info = {}
            try:
                info = t.info or {}
            except Exception:
                info = {}

            name = info.get("shortName") or info.get("longName") or ticker
            currency = info.get("currency") or ("JPY" if ticker.endswith(".T") else "USD")
            sector = info.get("sector") or ("暗号資産" if asset_class == "暗号資産" else "ETF/その他")

            roe_raw = info.get("returnOnEquity")
            roe_pct = _safe_num(roe_raw * 100.0, 2) if roe_raw is not None else None
            op_margin_raw = info.get("operatingMargins")
            op_margin_pct = _safe_num(op_margin_raw * 100.0, 2) if op_margin_raw is not None else None

            rows.append(
                {
                    "ティッカー": ticker,
                    "銘柄名": name,
                    "市場区分": asset_class,
                    "通貨": currency,
                    "セクター": sector,
                    "現在値": ta.get("latest_close"),
                    "前日比(%)": ta.get("change_pct"),
                    "RSI(14)": ta.get("rsi_14"),
                    "25日線乖離(%)": ta.get("moving_averages", {}).get("deviation_from_sma_25_pct"),
                    "出来高比(20日)": ta.get("volume", {}).get("ratio_vs_20bar_avg"),
                    "トレンド": ta.get("trend_hint"),
                    "PER": _safe_num(info.get("trailingPE"), 2),
                    "予想PER": _safe_num(info.get("forwardPE"), 2),
                    "PBR": _safe_num(info.get("priceToBook"), 2),
                    "ROE(%)": roe_pct,
                    "営業利益率(%)": op_margin_pct,
                    "時価総額": info.get("marketCap"),
                    "取得日時": fetched_at,
                }
            )
        except Exception:
            continue

    return pd.DataFrame(rows)


def fetch_deep_asset_data(ticker: str, asset_class: str) -> dict[str, Any]:
    """
    Stage 3: 総合投資戦略AI向けの全データ（複数時間足・ファンダ・ニュース・欠損項目リスト）を取得する。
    """
    ticker = ticker.strip().upper()
    fetched_at = now_jst_iso()
    missing_fields: list[str] = []

    t = yf.Ticker(ticker)
    info: dict[str, Any] = {}
    try:
        info = t.info or {}
    except Exception as e:
        missing_fields.append(f"企業/資産の基本情報 (yfinance info取得エラー: {e})")

    # 複数時間足の取得
    df_1mo = _clean_yf_df(t.history(period="5y", interval="1mo"))
    df_1wk = _clean_yf_df(t.history(period="2y", interval="1wk"))
    df_1d = _clean_yf_df(t.history(period="1y", interval="1d"))
    df_1h = _clean_yf_df(t.history(period="1mo", interval="1h"))
    df_4h = resample_to_4h(df_1h) if not df_1h.empty else pd.DataFrame()

    technicals = {
        "monthly": analyze_timeframe(df_1mo, "月足"),
        "weekly": analyze_timeframe(df_1wk, "週足"),
        "daily": analyze_timeframe(df_1d, "日足"),
        "4h_resampled": analyze_timeframe(df_4h, "4時間足(1時間足リサンプル)"),
        "1h": analyze_timeframe(df_1h, "1時間足"),
    }

    for k, label in [
        ("monthly", "月足データ"),
        ("weekly", "週足データ"),
        ("daily", "日足データ"),
        ("4h_resampled", "4時間足データ"),
        ("1h", "1時間足データ"),
    ]:
        if not technicals[k].get("available"):
            missing_fields.append(label)

    # ファンダメンタルズ抽出
    is_crypto = asset_class == "暗号資産"
    if is_crypto:
        fundamentals = {
            "market_cap": info.get("marketCap"),
            "circulating_supply": info.get("circulatingSupply"),
            "total_supply": info.get("totalSupply"),
            "max_supply": info.get("maxSupply"),
            "volume_24h": info.get("volume24Hr") or info.get("regularMarketVolume"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
        }
        missing_fields.extend(
            [
                "暗号資産のオンチェーン指標（アクティブアドレス数、ネットワーク手数料、ステーキング比率）",
                "取引所純流入出・ETF資金フロー・先物ファンディングレート",
                "最新の各国暗号資産規制動向（Web Grounding未有効時）",
            ]
        )
    else:
        fundamentals = {
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "market_cap": info.get("marketCap"),
            "total_revenue": info.get("totalRevenue"),
            "revenue_growth_pct": _safe_num(info.get("revenueGrowth", 0) * 100, 2)
            if info.get("revenueGrowth") is not None
            else None,
            "earnings_growth_pct": _safe_num(info.get("earningsGrowth", 0) * 100, 2)
            if info.get("earningsGrowth") is not None
            else None,
            "operating_margins_pct": _safe_num(info.get("operatingMargins", 0) * 100, 2)
            if info.get("operatingMargins") is not None
            else None,
            "profit_margins_pct": _safe_num(info.get("profitMargins", 0) * 100, 2)
            if info.get("profitMargins") is not None
            else None,
            "trailing_eps": _safe_num(info.get("trailingEps"), 2),
            "forward_eps": _safe_num(info.get("forwardEps"), 2),
            "roe_pct": _safe_num(info.get("returnOnEquity", 0) * 100, 2)
            if info.get("returnOnEquity") is not None
            else None,
            "roa_pct": _safe_num(info.get("returnOnAssets", 0) * 100, 2)
            if info.get("returnOnAssets") is not None
            else None,
            "trailing_pe": _safe_num(info.get("trailingPE"), 2),
            "forward_pe": _safe_num(info.get("forwardPE"), 2),
            "pbr": _safe_num(info.get("priceToBook"), 2),
            "psr": _safe_num(info.get("priceToSalesTrailing12Months"), 2),
            "free_cashflow": info.get("freeCashflow"),
            "operating_cashflow": info.get("operatingCashflow"),
            "total_cash": info.get("totalCash"),
            "total_debt": info.get("totalDebt"),
            "debt_to_equity": _safe_num(info.get("debtToEquity"), 2),
            "dividend_yield_pct": _safe_num(info.get("dividendYield", 0) * 100, 2)
            if info.get("dividendYield") is not None
            else None,
            "analyst_target_mean": _safe_num(info.get("targetMeanPrice"), 2),
            "analyst_recommendation": info.get("recommendationKey"),
            "52w_high": _safe_num(info.get("fiftyTwoWeekHigh"), 2),
            "52w_low": _safe_num(info.get("fiftyTwoWeekLow"), 2),
            "beta": _safe_num(info.get("beta"), 2),
        }
        # 欠損している主要ファンダを自動検知
        if fundamentals.get("roe_pct") is None:
            missing_fields.append("ROE")
        if fundamentals.get("free_cashflow") is None:
            missing_fields.append("フリーキャッシュフロー")
        missing_fields.extend(
            [
                "ROIC（自動算出データ未取得）",
                "信用買い残・売り残・信用倍率（無料APIでは未取得）",
                "直近決算のコンセンサス予想比サプライズ詳細（自動API未取得）",
                "機関投資家の最新売買動向・大量保有報告書（自動API未取得）",
            ]
        )

    # 直近ニュース見出し（最大5件）
    news_items: list[dict[str, Any]] = []
    try:
        raw_news = t.news or []
        for item in raw_news[:5]:
            content = item.get("content", item)
            news_items.append(
                {
                    "title": content.get("title"),
                    "publisher": (content.get("provider") or {}).get("displayName")
                    or item.get("publisher"),
                    "pub_date": content.get("pubDate") or item.get("providerPublishTime"),
                }
            )
    except Exception:
        missing_fields.append("最新ニュース見出し")

    current_price = technicals["daily"].get("latest_close") or _safe_num(
        info.get("currentPrice") or info.get("regularMarketPrice"), 2
    )
    currency = info.get("currency") or ("JPY" if ticker.endswith(".T") else "USD")

    return {
        "fetched_at": fetched_at,
        "ticker": ticker,
        "name": info.get("shortName") or info.get("longName") or ticker,
        "asset_class": asset_class,
        "currency": currency,
        "current_price": current_price,
        "daily_change_pct": technicals["daily"].get("change_pct"),
        "fundamentals": fundamentals,
        "technicals": technicals,
        "recent_news_headlines": news_items,
        "missing_fields": missing_fields,
    }
