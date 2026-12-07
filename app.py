"""総合投資戦略AI 銘柄スクリーニング & ディープ分析ツール (iPhone / Streamlit Cloud 対応版)"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from ai_analyzer import generate_macro_summary, run_deep_analysis
from config import (
    DEFAULT_CRYPTO_TAX_RATE,
    DEFAULT_INVESTMENT_BUDGET_JPY,
    DEFAULT_UNIVERSES,
)
from data_fetcher import (
    fetch_deep_asset_data,
    fetch_macro_indicators,
    fetch_screening_snapshot,
)
from portfolio_manager import (
    load_portfolio,
    parse_portfolio_json,
    portfolio_to_json_str,
    save_portfolio,
    summarize_portfolio,
)
from prompt_template import SYSTEM_PROMPT, build_analysis_prompt
from risk_calculator import calculate_risk_simulation

st.set_page_config(
    page_title="総合投資戦略AI",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# iPhone / モバイルブラウザで見やすくタップしやすいレイアウト調整
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 3rem;
        max-width: 960px;
    }
    .stButton > button, .stDownloadButton > button {
        width: 100%;
        border-radius: 10px;
        min-height: 2.8rem;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        overflow-x: auto;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 12px;
        white-space: nowrap;
    }
    .decision-card {
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        background-color: rgba(255, 255, 255, 0.03);
    }
    .decision-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        background-color: #2E86DE;
        color: #FFFFFF;
        margin-right: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_default_api_key() -> str:
    """Streamlit Cloud Secrets -> 環境変数 の順でAPIキーを安全に取得する。"""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key)
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


# --- Session State 初期化 ---
if "portfolio" not in st.session_state:
    st.session_state.portfolio = load_portfolio()
if "macro_context" not in st.session_state:
    st.session_state.macro_context = None
if "macro_summary" not in st.session_state:
    st.session_state.macro_summary = None
if "screening_df" not in st.session_state:
    st.session_state.screening_df = pd.DataFrame()
if "selected_tickers" not in st.session_state:
    st.session_state.selected_tickers = []
if "selected_asset_class" not in st.session_state:
    st.session_state.selected_asset_class = "日本株"
if "ai_results" not in st.session_state:
    st.session_state.ai_results = {}


# --- サイドバー設定（iPhoneでは左上の「>」から開閉） ---
with st.sidebar:
    st.header("⚙️ 運用条件・API設定")

    default_key = _get_default_api_key()
    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
        help="Streamlit Cloud の Secrets または環境変数 GEMINI_API_KEY から自動読み込みされます。",
    )
    model_name = st.selectbox(
        "使用モデル",
        options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        index=0,
    )
    use_google_search = st.toggle(
        "Google検索グラウンディング",
        value=True,
        help="最新決算・雇用統計・地政学ニュースなどAPI未取得項目をWeb検索で補完します。",
    )

    st.divider()
    st.subheader("標準投資条件")
    investment_budget_jpy = st.number_input(
        "1回あたり投資金額（円）",
        min_value=100_000,
        max_value=100_000_000,
        value=DEFAULT_INVESTMENT_BUDGET_JPY,
        step=100_000,
    )
    crypto_tax_rate_pct = st.slider(
        "暗号資産の想定実効税率（%）",
        min_value=15,
        max_value=55,
        value=int(DEFAULT_CRYPTO_TAX_RATE * 100),
        help="日本の暗号資産は総合課税（最大55%）のため株式(20.315%)と分けて試算します。",
    )
    crypto_tax_rate = crypto_tax_rate_pct / 100.0

    st.caption("リスク許容度：積極型 / 現金保有も重要な投資判断")


st.title("📈 総合投資戦略AI")
st.caption("左上の「>」から投資金額・APIキーを設定できます。")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔍 スクリーニング",
        "🌍 マクロ",
        "🧠 AI分析",
        "💼 保有資産",
    ]
)


# ==============================================================================
# TAB 1: Stage 1 定量スクリーニング
# ==============================================================================
with tab1:
    st.subheader("Stage 1: 定量スクリーニング")

    asset_class = st.selectbox(
        "対象市場",
        options=list(DEFAULT_UNIVERSES.keys()),
        index=list(DEFAULT_UNIVERSES.keys()).index(st.session_state.selected_asset_class),
    )
    st.session_state.selected_asset_class = asset_class

    default_str = ", ".join(DEFAULT_UNIVERSES[asset_class])
    tickers_input = st.text_area(
        "対象ティッカー（カンマまたは改行区切り）",
        value=default_str,
        height=90,
        help="日本株は末尾に .T（例: 7203.T）、暗号資産は BTC-USD 形式",
    )

    if st.button("🚀 市場データを取得してスクリーニング", type="primary"):
        raw_list = [x.strip() for x in tickers_input.replace("\n", ",").split(",") if x.strip()]
        if not raw_list:
            st.warning("ティッカーを1つ以上入力してください。")
        else:
            with st.spinner(f"{len(raw_list)} 銘柄の価格・テクニカル・ファンダを取得中..."):
                df = fetch_screening_snapshot(raw_list, asset_class)
                st.session_state.screening_df = df
            if df.empty:
                st.error("データを取得できませんでした。ティッカー表記または通信状態を確認してください。")
            else:
                st.success(f"{len(df)} 銘柄のデータを取得しました。")

    df_all: pd.DataFrame = st.session_state.screening_df
    if not df_all.empty:
        with st.expander("🎛️ 定量フィルター条件", expanded=False):
            rsi_range = st.slider("RSI(14) 範囲", 0, 100, (0, 100))
            c_f1, c_f2 = st.columns(2)
            with c_f1:
                min_vol_ratio = st.number_input("出来高比(20日) 下限", min_value=0.0, value=0.0, step=0.2)
            with c_f2:
                max_per = st.number_input("PER 上限（0で無制限）", min_value=0.0, value=0.0, step=5.0)
            trend_filter = st.multiselect(
                "トレンド段階",
                options=["上昇トレンド優勢", "調整/レンジ", "下降トレンド優勢"],
                default=["上昇トレンド優勢", "調整/レンジ", "下降トレンド優勢"],
            )

        filtered = df_all.copy()
        if "RSI(14)" in filtered.columns:
            filtered = filtered[
                filtered["RSI(14)"].isna()
                | ((filtered["RSI(14)"] >= rsi_range[0]) & (filtered["RSI(14)"] <= rsi_range[1]))
            ]
        if min_vol_ratio > 0 and "出来高比(20日)" in filtered.columns:
            filtered = filtered[
                filtered["出来高比(20日)"].notna() & (filtered["出来高比(20日)"] >= min_vol_ratio)
            ]
        if max_per > 0 and "PER" in filtered.columns:
            filtered = filtered[filtered["PER"].notna() & (filtered["PER"] <= max_per)]
        if trend_filter and "トレンド" in filtered.columns:
            filtered = filtered[filtered["トレンド"].isin(trend_filter)]

        st.dataframe(filtered, use_container_width=True, hide_index=True)

        candidates = filtered["ティッカー"].tolist()
        selected = st.multiselect(
            "AIディープ分析へ送る銘柄を選択",
            options=candidates,
            default=candidates[:3],
        )
        st.session_state.selected_tickers = selected
        st.info(f"選択中: {len(selected)} 銘柄 →「🧠 AI分析」タブで実行できます")


# ==============================================================================
# TAB 2: Stage 2 マクロ環境
# ==============================================================================
with tab2:
    st.subheader("Stage 2: 共通マクロ環境")
    st.caption("1日1回取得してキャッシュし、全銘柄の分析に使い回します。")

    if st.button("📡 最新マクロ指標を取得", type="primary"):
        with st.spinner("主要指数・金利・VIX・ドル円を取得中..."):
            st.session_state.macro_context = fetch_macro_indicators()
        st.success("マクロ指標を取得しました。")

    if st.button("🧠 AIでマクロ環境を判定（強気/中立/弱気）"):
        if not api_key:
            st.warning("左上の「>」から Gemini API Key を入力してください。")
        else:
            if st.session_state.macro_context is None:
                with st.spinner("マクロ指標を自動取得中..."):
                    st.session_state.macro_context = fetch_macro_indicators()
            with st.spinner("マクロ経済分析を生成中..."):
                try:
                    st.session_state.macro_summary = generate_macro_summary(
                        api_key=api_key,
                        macro_context=st.session_state.macro_context,
                        model_name=model_name,
                        use_google_search=use_google_search,
                    )
                    st.success("マクロ環境分析をキャッシュしました。")
                except Exception as e:
                    st.error(f"マクロ分析の生成に失敗しました: {e}")

    macro_ctx = st.session_state.macro_context
    if macro_ctx:
        st.caption(f"取得日時: {macro_ctx.get('fetched_at')} / USDJPY: {macro_ctx.get('usdjpy_rate')}")
        indicators = macro_ctx.get("indicators", {})
        cols = st.columns(2)
        for idx, (label, data) in enumerate(indicators.items()):
            with cols[idx % 2]:
                st.metric(
                    label=label,
                    value=f"{data['latest']}",
                    delta=f"{data['change_pct']:+.2f}%",
                )

        with st.expander("⚠️ 自動取得できなかったマクロ項目（分析上の制約）"):
            for item in macro_ctx.get("missing_macro_fields", []):
                st.write(f"- {item}")

    if st.session_state.macro_summary:
        st.markdown("### キャッシュ済みマクロ環境分析")
        st.markdown(st.session_state.macro_summary)


# ==============================================================================
# TAB 3: Stage 3 AIディープ分析
# ==============================================================================
with tab3:
    st.subheader("Stage 3: 総合投資戦略AI分析")

    manual_ticker = st.text_input(
        "単一銘柄を直接指定（空欄ならスクリーニング選択銘柄を使用）",
        placeholder="例: 7203.T / NVDA / QQQ / BTC-USD",
    )
    user_note = st.text_input(
        "個別案件メモ（任意）",
        placeholder="例: 決算後の押し目狙い / 短期スイング前提",
    )

    target_tickers = (
        [manual_ticker.strip().upper()]
        if manual_ticker.strip()
        else st.session_state.selected_tickers
    )
    st.write(f"**分析対象:** {', '.join(target_tickers) if target_tickers else '未選択'}")

    def _prepare_prompt_for_ticker(ticker: str, asset_cls: str) -> tuple[dict[str, Any], str]:
        if st.session_state.macro_context is None:
            st.session_state.macro_context = fetch_macro_indicators()
        macro_ctx = st.session_state.macro_context
        usdjpy = float(macro_ctx.get("usdjpy_rate", 150.0))

        asset_data = fetch_deep_asset_data(ticker, asset_cls)
        risk_sim = calculate_risk_simulation(
            current_price=asset_data.get("current_price"),
            currency=asset_data.get("currency", "JPY"),
            asset_class=asset_cls,
            investment_budget_jpy=int(investment_budget_jpy),
            usdjpy_rate=usdjpy,
            crypto_tax_rate=crypto_tax_rate,
        )
        pf_summary = summarize_portfolio(
            portfolio=st.session_state.portfolio,
            candidate_ticker=ticker,
            candidate_sector=(asset_data.get("fundamentals") or {}).get("sector"),
            usdjpy_rate=usdjpy,
        )
        user_prompt = build_analysis_prompt(
            asset_data=asset_data,
            macro_context=macro_ctx,
            macro_summary_text=st.session_state.macro_summary,
            risk_simulation=risk_sim,
            portfolio_summary=pf_summary,
            investment_budget_jpy=int(investment_budget_jpy),
            user_note=user_note,
        )
        return asset_data, user_prompt

    if st.button("🧠 選択銘柄をAIでディープ分析", type="primary", disabled=not target_tickers):
        if not api_key:
            st.warning(
                "Gemini API Key が未設定です。左上の「>」から入力するか、下の「プロンプトのみ生成」を使ってください。"
            )
        else:
            progress = st.progress(0)
            for idx, tk in enumerate(target_tickers):
                with st.spinner(f"[{idx + 1}/{len(target_tickers)}] {tk} を分析中..."):
                    try:
                        asset_data, user_prompt = _prepare_prompt_for_ticker(
                            tk, st.session_state.selected_asset_class
                        )
                        res = run_deep_analysis(
                            api_key=api_key,
                            user_prompt=user_prompt,
                            model_name=model_name,
                            use_google_search=use_google_search,
                        )
                        st.session_state.ai_results[tk] = {
                            "asset_data": asset_data,
                            "user_prompt": user_prompt,
                            **res,
                        }
                    except Exception as e:
                        st.error(f"{tk} の分析中にエラーが発生しました: {e}")
                progress.progress((idx + 1) / len(target_tickers))
            st.success("ディープ分析が完了しました。")

    if st.button("📋 データ注入済みプロンプトのみ生成（APIキー不要）", disabled=not target_tickers):
        tk = target_tickers[0]
        with st.spinner(f"{tk} の実測データ・リスク試算を取得中..."):
            asset_data, user_prompt = _prepare_prompt_for_ticker(
                tk, st.session_state.selected_asset_class
            )
            full_prompt = f"{SYSTEM_PROMPT}\n\n---\n\n{user_prompt}"
        st.success(f"{tk} の完成済みプロンプトを生成しました。")
        st.download_button(
            label=f"⬇️ {tk}_prompt.txt を保存",
            data=full_prompt,
            file_name=f"{tk}_analysis_prompt.txt",
            mime="text/plain",
        )
        st.text_area("コピー用プロンプト", value=full_prompt, height=240)

    # --- スクリーニング結果（モバイル見やすいカード＋一覧表） ---
    if st.session_state.ai_results:
        st.markdown("### 📊 AIスクリーニング結果")
        ranking_rows = []
        for tk, res in st.session_state.ai_results.items():
            s = res.get("summary", {})
            ranking_rows.append(
                {
                    "ティッカー": tk,
                    "銘柄名": res.get("asset_data", {}).get("name", tk),
                    "判定コード": s.get("decision_code", "?"),
                    "判定": f"{s.get('decision_code', '?')}: {s.get('decision_label', '')}",
                    "総合評価": s.get("score"),
                    "投資魅力度": s.get("attractiveness", "-"),
                    "上昇余地": s.get("upside_pct", "-"),
                    "下落リスク": s.get("downside_pct", "-"),
                    "RR比": s.get("risk_reward_ratio", "-"),
                    "相場段階": s.get("trend_phase", "-"),
                    "一言結論": s.get("one_line_summary", ""),
                }
            )
        rank_df = pd.DataFrame(ranking_rows)
        if "総合評価" in rank_df.columns:
            rank_df = rank_df.sort_values(by="総合評価", ascending=False, na_position="last")

        # スマホで見やすいカード表示
        for _, row in rank_df.iterrows():
            score_txt = f"{int(row['総合評価'])}点" if pd.notna(row["総合評価"]) else "算出なし"
            st.markdown(
                f"""
                <div class="decision-card">
                    <div>
                        <span class="decision-badge">{row['判定']}</span>
                        <strong>{row['ティッカー']}</strong>（{row['銘柄名']}） / <strong>{score_txt}</strong>
                    </div>
                    <div style="margin-top:6px; font-size:0.9rem; opacity:0.9;">
                        魅力度: {row['投資魅力度']} ｜ 上昇: {row['上昇余地']} ｜ 下落: {row['下落リスク']} ｜ RR比: {row['RR比']} ｜ 相場: {row['相場段階']}
                    </div>
                    <div style="margin-top:6px; font-size:0.95rem;">
                        {row['一言結論']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("📋 比較テーブルを表示"):
            st.dataframe(
                rank_df.drop(columns=["判定コード"]),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### 📄 個別詳細レポート")
        view_ticker = st.selectbox(
            "詳細を表示する銘柄",
            options=rank_df["ティッカー"].tolist(),
        )
        detail = st.session_state.ai_results[view_ticker]
        report_md = detail.get("report_markdown", "")

        st.download_button(
            label=f"⬇️ {view_ticker} レポート(.md)を保存",
            data=report_md,
            file_name=f"{view_ticker}_strategy_report.md",
            mime="text/markdown",
        )
        st.markdown(report_md)


# ==============================================================================
# TAB 4: ポートフォリオ管理（クラウド向けJSON保存・復元対応）
# ==============================================================================
with tab4:
    st.subheader("💼 保有ポートフォリオ管理")
    st.caption(
        "クラウド環境ではスリープ再起動時にリセットされるため、更新後にJSON保存しておくとiPhoneからすぐ復元できます。"
    )

    pf = st.session_state.portfolio
    new_cash = st.number_input(
        "待機現金残高（円）",
        min_value=0,
        max_value=1_000_000_000,
        value=int(pf.get("cash_jpy", 0)),
        step=100_000,
    )
    if new_cash != pf.get("cash_jpy"):
        pf["cash_jpy"] = new_cash
        save_portfolio(pf)

    # バックアップ＆復元（クラウド運用向け）
    c_bk1, c_bk2 = st.columns(2)
    with c_bk1:
        st.download_button(
            label="⬇️ ポートフォリオをJSON保存",
            data=portfolio_to_json_str(pf),
            file_name="portfolio_backup.json",
            mime="application/json",
        )
    with c_bk2:
        uploaded_pf = st.file_uploader(
            "JSONから復元",
            type=["json"],
            label_visibility="collapsed",
        )
        if uploaded_pf is not None:
            try:
                restored = parse_portfolio_json(uploaded_pf.getvalue().decode("utf-8"))
                st.session_state.portfolio = restored
                save_portfolio(restored)
                st.success("ポートフォリオを復元しました。")
                st.rerun()
            except Exception as e:
                st.error(f"復元に失敗しました: {e}")

    usdjpy_now = (
        float(st.session_state.macro_context.get("usdjpy_rate", 150.0))
        if st.session_state.macro_context
        else 150.0
    )
    summary = summarize_portfolio(pf, usdjpy_rate=usdjpy_now)

    m1, m2, m3 = st.columns(3)
    m1.metric("総資産概算", f"¥{summary['total_assets_jpy']:,}")
    m2.metric("投資中", f"¥{summary['total_invested_jpy']:,}")
    m3.metric("現金比率", f"{summary['cash_ratio_pct']}%")

    with st.expander("➕ 保有銘柄を追加する", expanded=not bool(pf["holdings"])):
        with st.form("add_holding_form"):
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                h_ticker = st.text_input("ティッカー", placeholder="7203.T / NVDA")
            with r1c2:
                h_class = st.selectbox("市場区分", options=list(DEFAULT_UNIVERSES.keys()))

            r2c1, r2c2 = st.columns(2)
            with r2c1:
                h_currency = st.selectbox("通貨", options=["JPY", "USD"])
            with r2c2:
                h_sector = st.text_input("セクター", placeholder="Technology / 自動車")

            r3c1, r3c2 = st.columns(2)
            with r3c1:
                h_qty = st.number_input("保有数量", min_value=0.0, value=100.0, step=1.0)
            with r3c2:
                h_cost = st.number_input("平均取得単価", min_value=0.0, value=2500.0, step=10.0)

            if st.form_submit_button("追加する"):
                if h_ticker.strip():
                    pf["holdings"].append(
                        {
                            "ticker": h_ticker.strip().upper(),
                            "asset_class": h_class,
                            "currency": h_currency,
                            "quantity": h_qty,
                            "avg_cost": h_cost,
                            "sector": h_sector.strip() or "不明",
                        }
                    )
                    save_portfolio(pf)
                    st.success(f"{h_ticker.upper()} を追加しました。")
                    st.rerun()

    if pf["holdings"]:
        st.dataframe(pd.DataFrame(summary["holdings"]), use_container_width=True, hide_index=True)
        del_idx = st.selectbox(
            "削除する保有銘柄",
            options=list(range(len(pf["holdings"]))),
            format_func=lambda i: f"{pf['holdings'][i]['ticker']} ({pf['holdings'][i]['quantity']})",
        )
        if st.button("🗑️ 選択した保有銘柄を削除"):
            pf["holdings"].pop(del_idx)
            save_portfolio(pf)
            st.rerun()
    else:
        st.info("保有銘柄は未登録です（全額現金として分析されます）。")
