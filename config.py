"""デフォルト設定・対象ユニバース・税制パラメータ"""

DEFAULT_INVESTMENT_BUDGET_JPY = 1_000_000  # 基本投資金額：1回100万円
STOCK_TAX_RATE = 0.20315  # 株式・ETF 申告分離課税（所得税15.315% + 住民税5%）
DEFAULT_CRYPTO_TAX_RATE = 0.33  # 暗号資産（総合課税の概算デフォルト：課税所得に応じて変更可能）

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

# 市場別デフォルトスクリーニング対象ユニバース（UIから自由に追加・変更可能）
DEFAULT_UNIVERSES = {
    "日本株": [
        "7203.T",  # トヨタ自動車
        "6758.T",  # ソニーグループ
        "8035.T",  # 東京エレクトロン
        "6857.T",  # アドバンテスト
        "8306.T",  # 三菱UFJフィナンシャル・グループ
        "9984.T",  # ソフトバンクグループ
        "6501.T",  # 日立製作所
        "7974.T",  # 任天堂
        "4063.T",  # 信越化学工業
        "9983.T",  # ファーストリテイリング
    ],
    "米国株": [
        "NVDA",
        "AAPL",
        "MSFT",
        "AMZN",
        "GOOGL",
        "META",
        "TSLA",
        "AVGO",
        "LLY",
        "PLTR",
    ],
    "ETF": [
        "SPY",
        "QQQ",
        "VTI",
        "SOXX",
        "GLD",
        "TLT",
        "1306.T",  # TOPIX連動型上場投資信託
        "1321.T",  # 日経225連動型上場投資信託
    ],
    "暗号資産": [
        "BTC-USD",
        "ETH-USD",
        "SOL-USD",
        "XRP-USD",
        "BNB-USD",
        "AVAX-USD",
    ],
}

# マクロ経済分析用の共通指標ティッカー
MACRO_TICKERS = {
    "S&P 500": "^GSPC",
    "NASDAQ 100": "^NDX",
    "日経平均": "^N225",
    "VIX恐怖指数": "^VIX",
    "米10年債利回り(%)": "^TNX",
    "米2年債/短期指標(IRX 13週%)": "^IRX",
    "ドル円 (USD/JPY)": "USDJPY=X",
    "米ドル指数 (DXY)": "DX-Y.NYB",
    "金先物 (Gold)": "GC=F",
    "WTI原油": "CL=F",
}

DECISION_CHOICES = {
    "A": "積極的に買う",
    "B": "条件付きで買う",
    "C": "押し目を待つ",
    "D": "保有継続",
    "E": "一部利益確定",
    "F": "全株売却",
    "G": "見送る",
}
