"""Inquiry classification backends.

Two interchangeable backends return the same structured `Triage` result:

- MockClassifier  : deterministic, rule-based. Zero setup, zero cost, fully
                    offline. Used for instant demos and tests.
- ClaudeClassifier: calls the Anthropic API (Claude Haiku) for real LLM triage.
                    Enabled with --real when ANTHROPIC_API_KEY is set.

Both expose `.name` and `.classify(subject, body) -> Triage`, so the rest of the
program never needs to know which one it is talking to.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

# --- The shared vocabulary -------------------------------------------------

CATEGORIES = [
    "請求・支払い",
    "技術サポート・不具合",
    "解約・返金",
    "新規問い合わせ・見積",
    "機能要望",
    "一般問い合わせ",
]
URGENCY_LEVELS = ["高", "中", "低"]
SENTIMENTS = ["ポジティブ", "中立", "ネガティブ"]


@dataclass
class Triage:
    """The structured result for a single inquiry."""

    category: str       # one of CATEGORIES
    urgency: str        # 高 / 中 / 低
    sentiment: str      # ポジティブ / 中立 / ネガティブ
    summary: str        # one-line summary of what the customer wants
    reply_draft: str    # a suggested reply the agent can edit and send

    def as_dict(self) -> dict:
        return asdict(self)


# --- Mock backend (offline, free, deterministic) ---------------------------

# Checked in priority order: an explicit cancel/sales intent should win over a
# generic word like "料金" that also appears in billing messages.
_CATEGORY_KEYWORDS = {
    # Cancellation requires an explicit intent word — "返金" alone is ambiguous
    # (a refund is usually a billing matter), so it lives under 請求・支払い.
    "解約・返金": ["解約", "退会", "キャンセル", "二度と"],
    "技術サポート・不具合": [
        "エラー", "動かない", "ログイン", "不具合", "バグ", "落ちる",
        "表示されない", "繋がらない", "接続", "遅い", "重い", "パスワード", "リセット",
    ],
    "新規問い合わせ・見積": [
        # NOTE: "検討" intentionally excluded — "ご検討ください" is a common
        # closing phrase and misfires. Keep only strong purchase-intent words.
        "見積", "導入", "資料", "料金プラン", "契約したい", "申し込み", "デモ",
    ],
    "請求・支払い": [
        "請求", "支払", "料金", "二重", "課金", "領収書", "インボイス", "クレジット", "返金",
    ],
    "機能要望": ["要望", "機能", "追加して", "対応して", "欲しい", "改善"],
}
_CATEGORY_PRIORITY = [
    "解約・返金",
    "技術サポート・不具合",
    "新規問い合わせ・見積",
    "請求・支払い",
    "機能要望",
]

_HIGH_URGENCY = [
    "至急", "今すぐ", "すぐに", "緊急", "早急", "停止", "止まって", "動かない",
    "ログインできない", "二重", "障害",
]
_NEGATIVE = [
    "最悪", "ひどい", "怒", "不満", "失望", "がっかり", "遅い", "使えない",
    "使いづらい", "二度と", "クレーム", "困っ", "ダメ", "残念",
]
_POSITIVE = ["ありがとう", "助かり", "感謝", "気に入", "良かった", "素晴らし", "嬉しい"]

_REPLY_BODY = {
    "請求・支払い": (
        "ご請求に関するお問い合わせの件、確認いたします。該当のご請求内容を調査し、"
        "1営業日以内に詳細をご連絡いたします。お手数ですが、ご契約者名または請求書番号を"
        "お知らせいただけますと確認がスムーズです。"
    ),
    "技術サポート・不具合": (
        "ご不便をおかけし申し訳ございません。いただいた事象について早急に確認いたします。"
        "差し支えなければ、発生日時・お使いの環境（ブラウザ/OS）・エラー表示の有無を"
        "お知らせください。優先して対応いたします。"
    ),
    "解約・返金": (
        "ご期待に沿えず申し訳ございません。解約・返金のお手続きについてご案内いたします。"
        "あわせて、もしよろしければ今回ご不満を感じられた点をお聞かせいただけますと、"
        "今後の改善に役立たせていただきます。"
    ),
    "新規問い合わせ・見積": (
        "ご検討いただきありがとうございます。ご要望に沿ったお見積り・資料をご用意いたします。"
        "ご利用予定の人数・利用開始時期をお知らせいただけますと、最適なプランをご提案できます。"
    ),
    "機能要望": (
        "貴重なご要望をありがとうございます。いただいた内容は開発チームへ共有いたします。"
        "今後の改善の参考にさせていただき、実装の見通しが立ちましたら改めてご案内いたします。"
    ),
    "一般問い合わせ": (
        "お問い合わせの件、確認のうえご回答いたします。追加で必要な情報がございましたら"
        "お気軽にお知らせください。"
    ),
}


def _detect_category(text: str) -> str:
    for category in _CATEGORY_PRIORITY:
        if any(kw in text for kw in _CATEGORY_KEYWORDS[category]):
            return category
    return "一般問い合わせ"


def _detect_sentiment(text: str) -> str:
    has_pos = any(w in text for w in _POSITIVE)
    has_neg = any(w in text for w in _NEGATIVE)
    if has_pos and not has_neg:
        return "ポジティブ"
    if has_neg:
        return "ネガティブ"
    return "中立"


def _detect_urgency(text: str, category: str, sentiment: str) -> str:
    if any(w in text for w in _HIGH_URGENCY):
        return "高"
    if category in ("技術サポート・不具合", "解約・返金") and sentiment == "ネガティブ":
        return "高"
    if category in ("一般問い合わせ", "機能要望"):
        return "低"
    return "中"


def _make_summary(subject: str, body: str) -> str:
    base = (subject or body).strip().replace("\n", " ")
    return base if len(base) <= 30 else base[:29] + "…"


def _draft_reply(name: str, category: str) -> str:
    name = name.strip() or "お客"
    greeting = f"{name}様\n\nこの度はお問い合わせいただき、誠にありがとうございます。"
    body = _REPLY_BODY.get(category, _REPLY_BODY["一般問い合わせ"])
    closing = "\n\n何卒よろしくお願いいたします。\nサポートチーム"
    return f"{greeting}\n\n{body}{closing}"


class MockClassifier:
    """Rule-based triage. No network, no API key, fully deterministic."""

    name = "Mock (オフライン・無料)"

    def classify(self, subject: str, body: str, customer_name: str = "") -> Triage:
        text = f"{subject}\n{body}"
        category = _detect_category(text)
        sentiment = _detect_sentiment(text)
        urgency = _detect_urgency(text, category, sentiment)
        return Triage(
            category=category,
            urgency=urgency,
            sentiment=sentiment,
            summary=_make_summary(subject, body),
            reply_draft=_draft_reply(customer_name, category),
        )


# --- Claude backend (live LLM, opt-in) -------------------------------------

_SYSTEM_PROMPT = (
    "あなたはカスタマーサポートの問い合わせを仕分けする優秀なアシスタントです。\n"
    "与えられた1件の問い合わせを分析し、必ず次の形式のJSONだけを出力してください"
    "（前後に説明文やコードフェンスを付けない）。\n"
    "{\n"
    '  "category": "請求・支払い | 技術サポート・不具合 | 解約・返金 | '
    '新規問い合わせ・見積 | 機能要望 | 一般問い合わせ のいずれか",\n'
    '  "urgency": "高 | 中 | 低",\n'
    '  "sentiment": "ポジティブ | 中立 | ネガティブ",\n'
    '  "summary": "お客様の要望を25文字以内で要約",\n'
    '  "reply_draft": "そのまま送れる丁寧で具体的な日本語の返信ドラフト"\n'
    "}\n"
    "緊急度は、サービス停止・二重請求・強い不満・至急の依頼などを「高」と判断します。"
)


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model response, defensively."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"モデル応答からJSONを抽出できませんでした: {text[:200]!r}")
    return json.loads(text[start : end + 1])


class ClaudeClassifier:
    """Live triage via the Anthropic Messages API (Claude Haiku by default)."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001"):
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - guidance path
            raise SystemExit(
                "--real モードには anthropic パッケージが必要です。\n"
                "  pip install anthropic\n"
                "を実行してから再度お試しください。"
            ) from exc
        self.model = model
        self.name = f"Claude API ({model})"
        self._client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    def classify(self, subject: str, body: str, customer_name: str = "") -> Triage:
        message = self._client.messages.create(
            model=self.model,
            max_tokens=700,
            # The system prompt is static across every inquiry, so cache it:
            # subsequent calls in the same run reuse it at ~10% of the cost.
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": f"お客様名: {customer_name}\n件名: {subject}\n本文:\n{body}",
                }
            ],
        )
        data = _extract_json(message.content[0].text)
        return Triage(
            category=data.get("category", "一般問い合わせ"),
            urgency=data.get("urgency", "中"),
            sentiment=data.get("sentiment", "中立"),
            summary=data.get("summary", _make_summary(subject, body)),
            reply_draft=data.get("reply_draft", _draft_reply(customer_name, data.get("category", ""))),
        )


def get_classifier(use_real: bool, model: str):
    """Pick a backend, falling back to the mock with a clear warning if --real
    is requested but no API key is available."""
    if use_real:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(
                "⚠ --real が指定されましたが ANTHROPIC_API_KEY が未設定です。"
                "オフラインの Mock バックエンドで実行します。"
            )
            return MockClassifier()
        return ClaudeClassifier(model)
    return MockClassifier()
