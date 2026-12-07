"""資金管理・ポジションサイズ・税引後損益・損失許容水準シミュレーション"""

from __future__ import annotations

import math
from typing import Any

from config import DEFAULT_CRYPTO_TAX_RATE, STOCK_TAX_RATE


def calculate_risk_simulation(
    current_price: float | None,
    currency: str,
    asset_class: str,
    investment_budget_jpy: int = 1_000_000,
    usdjpy_rate: float = 150.0,
    crypto_tax_rate: float = DEFAULT_CRYPTO_TAX_RATE,
    stop_loss_pcts: tuple[float, ...] = (0.05, 0.08, 0.12),
    take_profit_pcts: tuple[float, ...] = (0.15, 0.25, 0.40),
) -> dict[str, Any]:
    """
    基本投資金額（デフォルト100万円）に対する購入株数・分割購入・税引後損益・
    損失許容水準比較を正確に事前計算する。
    """
    if current_price is None or current_price <= 0:
        return {
            "error": "現在価格が取得できないため資金管理シミュレーションを算出できません。",
            "investment_budget_jpy": investment_budget_jpy,
        }

    is_jpy = currency.upper() == "JPY"
    is_jp_stock = asset_class == "日本株"
    is_crypto = asset_class == "暗号資産"

    fx = 1.0 if is_jpy else usdjpy_rate
    price_jpy = current_price * fx

    # 単元株・購入単位の計算
    if is_jp_stock:
        # 日本株は原則100株単元（単元未満株も注記）
        lot_size = 100
        max_lots = math.floor(investment_budget_jpy / (price_jpy * lot_size))
        shares_standard = max_lots * lot_size
        shares_fractional = math.floor(investment_budget_jpy / price_jpy)
        actual_cost_standard_jpy = shares_standard * price_jpy
        unit_note = (
            f"日本株の単元株(100株)では {shares_standard}株（約{round(actual_cost_standard_jpy):,}円）。"
            f"単元未満株(S株等)を利用する場合は最大 {shares_fractional}株。"
        )
        effective_qty = shares_standard if shares_standard > 0 else shares_fractional
        effective_cost_jpy = effective_qty * price_jpy
    elif is_crypto:
        effective_qty = round(investment_budget_jpy / price_jpy, 6)
        effective_cost_jpy = investment_budget_jpy
        unit_note = "暗号資産は小数単位での購入を想定。"
    else:
        effective_qty = math.floor(investment_budget_jpy / price_jpy)
        effective_cost_jpy = effective_qty * price_jpy
        unit_note = "米国株・ETFは1株単位での購入を想定（端数株対応証券なら全額投資可能）。"

    remaining_cash_jpy = max(0.0, investment_budget_jpy - effective_cost_jpy)

    # 税制設定
    if is_crypto:
        tax_rate = crypto_tax_rate
        tax_regime = (
            f"暗号資産（雑所得・総合課税）：給与等と合算の累進課税（住民税込み最大55%）。"
            f"本試算では仮の実効税率 {round(tax_rate * 100, 1)}% を使用。株式との損益通算・繰越控除不可。"
        )
    else:
        tax_rate = STOCK_TAX_RATE
        tax_regime = (
            "株式・ETF（申告分離課税）：税率 20.315%（所得税15.315%＋住民税5%）。"
            "NISA口座利用時は非課税。損益通算・3年間繰越控除可。"
        )

    # 分割購入計画（例：初回40% / 押し目30% / 確認後30%）
    tranche_plan = [
        {
            "step": "1回目（打診買い）",
            "ratio_pct": 40,
            "budget_jpy": round(investment_budget_jpy * 0.4),
            "target_price_note": "現在値またはエントリー条件到達時",
        },
        {
            "step": "2回目（押し目・追撃）",
            "ratio_pct": 30,
            "budget_jpy": round(investment_budget_jpy * 0.3),
            "target_price_note": "サポート確認またはトレンド継続確認時",
        },
        {
            "step": "3回目（最終投入）",
            "ratio_pct": 30,
            "budget_jpy": round(investment_budget_jpy * 0.3),
            "target_price_note": "ブレイクアウト確定または決算通過後",
        },
    ]

    # 損失許容水準比較（損切り幅別）
    stop_loss_comparisons = []
    for sl in stop_loss_pcts:
        stop_price = current_price * (1.0 - sl)
        loss_jpy = effective_cost_jpy * sl
        stop_loss_comparisons.append(
            {
                "stop_loss_pct": f"-{round(sl * 100, 1)}%",
                "stop_price_native": round(stop_price, 4 if current_price < 10 else 2),
                "estimated_loss_jpy": -round(loss_jpy),
                "remaining_capital_from_budget_jpy": round(investment_budget_jpy - loss_jpy),
            }
        )

    # 利確シミュレーション（税引前・税引後）
    take_profit_comparisons = []
    for tp in take_profit_pcts:
        target_price = current_price * (1.0 + tp)
        gross_profit_jpy = effective_cost_jpy * tp
        tax_jpy = gross_profit_jpy * tax_rate
        net_profit_jpy = gross_profit_jpy - tax_jpy
        take_profit_comparisons.append(
            {
                "take_profit_pct": f"+{round(tp * 100, 1)}%",
                "target_price_native": round(target_price, 4 if current_price < 10 else 2),
                "gross_profit_jpy": round(gross_profit_jpy),
                "estimated_tax_jpy": round(tax_jpy),
                "net_profit_after_tax_jpy": round(net_profit_jpy),
            }
        )

    return {
        "investment_budget_jpy": investment_budget_jpy,
        "current_price_native": current_price,
        "currency": currency,
        "fx_rate_usdjpy": fx,
        "price_in_jpy": round(price_jpy, 2),
        "estimated_quantity": effective_qty,
        "estimated_investment_jpy": round(effective_cost_jpy),
        "uninvested_cash_from_budget_jpy": round(remaining_cash_jpy),
        "unit_note": unit_note,
        "tax_regime": tax_regime,
        "tax_rate_used": tax_rate,
        "split_entry_plan": tranche_plan,
        "stop_loss_comparisons": stop_loss_comparisons,
        "take_profit_comparisons": take_profit_comparisons,
    }
