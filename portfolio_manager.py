"""保有ポートフォリオの永続化・JSONバックアップ復元・重複/現金比率集計"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_PORTFOLIO_PATH = Path(__file__).parent / "portfolio.json"

DEFAULT_PORTFOLIO: dict[str, Any] = {
    "cash_jpy": 3_000_000,
    "holdings": [],
}


def _normalize_portfolio(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "cash_jpy": float(data.get("cash_jpy", 0)),
        "holdings": list(data.get("holdings", [])),
    }


def load_portfolio(path: Path = DEFAULT_PORTFOLIO_PATH) -> dict[str, Any]:
    if not path.exists():
        return {
            "cash_jpy": DEFAULT_PORTFOLIO["cash_jpy"],
            "holdings": [],
        }
    try:
        with path.open("r", encoding="utf-8") as f:
            return _normalize_portfolio(json.load(f))
    except Exception:
        return {
            "cash_jpy": DEFAULT_PORTFOLIO["cash_jpy"],
            "holdings": [],
        }


def save_portfolio(portfolio: dict[str, Any], path: Path = DEFAULT_PORTFOLIO_PATH) -> None:
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(portfolio, f, ensure_ascii=False, indent=2)
    except OSError:
        # クラウド環境などで書き込み制限がある場合でもアプリを落とさない
        pass


def portfolio_to_json_str(portfolio: dict[str, Any]) -> str:
    """iPhone/クラウド環境でのバックアップ用にJSON文字列へ変換する。"""
    return json.dumps(_normalize_portfolio(portfolio), ensure_ascii=False, indent=2)


def parse_portfolio_json(raw_text: str) -> dict[str, Any]:
    """アップロードされたバックアップJSON文字列を検証・復元する。"""
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("JSONのルートはオブジェクト形式である必要があります。")
    if "holdings" in data and not isinstance(data["holdings"], list):
        raise ValueError("holdings は配列形式である必要があります。")
    return _normalize_portfolio(data)


def summarize_portfolio(
    portfolio: dict[str, Any],
    candidate_ticker: str | None = None,
    candidate_sector: str | None = None,
    usdjpy_rate: float = 150.0,
) -> dict[str, Any]:
    """ポートフォリオ全体の資産配分・現金比率・重複リスクを集計する。"""
    cash_jpy = float(portfolio.get("cash_jpy", 0))
    holdings = portfolio.get("holdings", [])

    total_invested_jpy = 0.0
    by_asset_class: dict[str, float] = {}
    by_sector: dict[str, float] = {}
    by_currency: dict[str, float] = {"JPY": cash_jpy}

    duplicate_holding = None
    same_sector_holdings: list[str] = []

    enriched_holdings = []
    for h in holdings:
        ticker = str(h.get("ticker", "")).upper()
        qty = float(h.get("quantity", 0))
        avg_cost = float(h.get("avg_cost", 0))
        currency = str(h.get("currency", "JPY")).upper()
        asset_class = str(h.get("asset_class", "不明"))
        sector = str(h.get("sector", "不明"))

        fx = 1.0 if currency == "JPY" else usdjpy_rate
        value_jpy = qty * avg_cost * fx
        total_invested_jpy += value_jpy

        by_asset_class[asset_class] = by_asset_class.get(asset_class, 0.0) + value_jpy
        by_sector[sector] = by_sector.get(sector, 0.0) + value_jpy
        by_currency[currency] = by_currency.get(currency, 0.0) + value_jpy

        if candidate_ticker and ticker == candidate_ticker.upper():
            duplicate_holding = h
        if candidate_sector and sector != "不明" and sector == candidate_sector:
            same_sector_holdings.append(ticker)

        enriched_holdings.append(
            {
                **h,
                "estimated_value_jpy": round(value_jpy),
            }
        )

    total_assets_jpy = cash_jpy + total_invested_jpy
    cash_ratio_pct = round((cash_jpy / total_assets_jpy) * 100, 2) if total_assets_jpy > 0 else 100.0

    def _to_pct_map(raw: dict[str, float]) -> dict[str, float]:
        if total_assets_jpy <= 0:
            return {}
        return {k: round((v / total_assets_jpy) * 100, 2) for k, v in raw.items()}

    return {
        "cash_jpy": round(cash_jpy),
        "total_invested_jpy": round(total_invested_jpy),
        "total_assets_jpy": round(total_assets_jpy),
        "cash_ratio_pct": cash_ratio_pct,
        "allocation_by_asset_class_pct": _to_pct_map(by_asset_class),
        "allocation_by_sector_pct": _to_pct_map(by_sector),
        "allocation_by_currency_pct": _to_pct_map(by_currency),
        "holdings_count": len(enriched_holdings),
        "holdings": enriched_holdings,
        "overlap_check": {
            "already_held": duplicate_holding is not None,
            "existing_position": duplicate_holding,
            "same_sector_tickers": same_sector_holdings,
        },
        "fx_assumption_usdjpy": usdjpy_rate,
    }
