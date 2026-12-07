"""Gemini API連携・構造化サマリー抽出・マクロ分析生成モジュール"""

from __future__ import annotations

import json
import re
from typing import Any

from config import DEFAULT_GEMINI_MODEL
from prompt_template import MACRO_SUMMARY_PROMPT, SYSTEM_PROMPT


def extract_json_and_report(raw_text: str) -> tuple[dict[str, Any], str]:
    """AI出力から先頭の ```json ... ``` ブロックとMarkdownレポート本文を分離する。"""
    pattern = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
    match = pattern.search(raw_text)
    if not match:
        return {
            "parse_error": "JSONブロックが見つかりませんでした",
            "decision_code": "?",
            "score": None,
        }, raw_text.strip()

    json_str = match.group(1)
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as e:
        parsed = {
            "parse_error": f"JSONパース失敗: {e}",
            "decision_code": "?",
            "score": None,
        }

    report_md = (raw_text[: match.start()] + raw_text[match.end() :]).strip()
    return parsed, report_md


def _call_gemini(
    api_key: str,
    model_name: str,
    system_instruction: str,
    user_prompt: str,
    use_google_search: bool = False,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": 0.2,
    }
    if use_google_search:
        config_kwargs["tools"] = [{"google_search": {}}]

    response = client.models.generate_content(
        model=model_name or DEFAULT_GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return response.text or ""


def generate_macro_summary(
    api_key: str,
    macro_context: dict[str, Any],
    model_name: str = DEFAULT_GEMINI_MODEL,
    use_google_search: bool = False,
) -> str:
    """Stage 2: 1日1回使い回す共通マクロ環境サマリーを生成する。"""
    user_prompt = (
        "以下のマクロ指標データ（取得日時付き）を分析してください。\n\n"
        f"```json\n{json.dumps(macro_context, ensure_ascii=False, indent=2, default=str)}\n```"
    )
    return _call_gemini(
        api_key=api_key,
        model_name=model_name,
        system_instruction=MACRO_SUMMARY_PROMPT,
        user_prompt=user_prompt,
        use_google_search=use_google_search,
    )


def run_deep_analysis(
    api_key: str,
    user_prompt: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
    use_google_search: bool = False,
) -> dict[str, Any]:
    """Stage 3: 標準運用プロンプトによる個別銘柄の機関投資家レベル分析を実行する。"""
    raw_text = _call_gemini(
        api_key=api_key,
        model_name=model_name,
        system_instruction=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        use_google_search=use_google_search,
    )
    summary, report_md = extract_json_and_report(raw_text)
    return {
        "summary": summary,
        "report_markdown": report_md,
        "raw_response": raw_text,
    }
