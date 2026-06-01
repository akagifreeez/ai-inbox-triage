"""Rendering: console summary + Markdown report + CSV export."""
from __future__ import annotations

import csv
from collections import Counter

from .classifier import Triage

_URGENCY_RANK = {"高": 0, "中": 1, "低": 2}
_URGENCY_MARK = {"高": "🔴", "中": "🟡", "低": "⚪"}


def _sorted_by_urgency(results: list[tuple[dict, Triage]]):
    return sorted(results, key=lambda r: _URGENCY_RANK.get(r[1].urgency, 9))


def print_summary(
    results: list[tuple[dict, Triage]], elapsed_sec: float, manual_minutes: float
) -> None:
    n = len(results)
    by_category = Counter(t.category for _, t in results)
    by_urgency = Counter(t.urgency for _, t in results)

    line = "=" * 60
    print(f"\n{line}")
    print("  AI Inbox Triage — 処理結果")
    print(line)
    print(f"処理件数: {n} 件   /   処理時間: {elapsed_sec:.2f} 秒")
    print("-" * 60)

    print("[カテゴリ別]")
    for category, count in by_category.most_common():
        print(f"  {category:<16} {count} 件")
    print("[緊急度別]")
    print(
        "  高: {高}   中: {中}   低: {低}".format(
            高=by_urgency.get("高", 0),
            中=by_urgency.get("中", 0),
            低=by_urgency.get("低", 0),
        )
    )
    print("-" * 60)

    urgent = [r for r in results if r[1].urgency == "高"]
    print(f"🔴 優先対応が必要な問い合わせ ({len(urgent)} 件)")
    for q, t in urgent:
        name = (q.get("customer_name") or "（不明）").strip()
        print(f"  ・{name:<6} | {t.summary} | {t.category} | 感情:{t.sentiment}")
    print("-" * 60)

    manual_total = n * manual_minutes
    monthly_hours = manual_total * 21 / 60  # ~21 business days / month
    print("⏱  Before → After")
    print(f"  手作業: {n} 件 × {manual_minutes:g} 分 = {manual_total:g} 分（仕分け＋下書き）")
    print(f"  自動化: {elapsed_sec:.2f} 秒で全件処理（人は確認と送信だけ）")
    print(f"  → 1日1回の運用で 月あたり 約 {monthly_hours:.0f} 時間 を削減")
    print(line + "\n")


def write_markdown(results: list[tuple[dict, Triage]], path: str) -> None:
    rows = _sorted_by_urgency(results)
    out = []
    out.append("# 問い合わせ自動仕分けレポート\n")
    out.append(f"対象: **{len(results)} 件** / 緊急度の高い順に並べています。\n")

    out.append("## 一覧\n")
    out.append("| 優先 | お客様 | 要約 | カテゴリ | 緊急度 | 感情 |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for q, t in rows:
        name = (q.get("customer_name") or "—").strip()
        out.append(
            f"| {_URGENCY_MARK.get(t.urgency, '')} | {name} | {t.summary} "
            f"| {t.category} | {t.urgency} | {t.sentiment} |"
        )
    out.append("")

    out.append("## 返信ドラフト\n")
    for q, t in rows:
        name = (q.get("customer_name") or "—").strip()
        subject = (q.get("subject") or "").strip()
        out.append(f"### {_URGENCY_MARK.get(t.urgency, '')} {name} — {subject}")
        out.append(
            f"- カテゴリ: **{t.category}** ／ 緊急度: **{t.urgency}** ／ 感情: **{t.sentiment}**"
        )
        out.append("")
        out.append("```text")
        out.append(t.reply_draft)
        out.append("```")
        out.append("")

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


def write_csv(results: list[tuple[dict, Triage]], path: str) -> None:
    fields = [
        "id", "customer_name", "subject", "category", "urgency",
        "sentiment", "summary", "reply_draft",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for q, t in _sorted_by_urgency(results):
            writer.writerow(
                {
                    "id": q.get("id", ""),
                    "customer_name": q.get("customer_name", ""),
                    "subject": q.get("subject", ""),
                    "category": t.category,
                    "urgency": t.urgency,
                    "sentiment": t.sentiment,
                    "summary": t.summary,
                    "reply_draft": t.reply_draft,
                }
            )
