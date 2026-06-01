"""Command-line entry point: `python -m triage`.

Reads a CSV of incoming inquiries, runs each through a triage backend
(offline mock by default, Claude API with --real), prints a summary, and
writes a Markdown report + a CSV result file.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

from .classifier import get_classifier
from . import report


def _load_dotenv(path: str = ".env") -> None:
    """Tiny zero-dependency .env loader (so --real works without extra installs)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_inquiries(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> int:
    # Make sure Japanese text and emoji print correctly on Windows consoles.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(
        prog="triage",
        description="顧客からの問い合わせを自動で分類・優先度づけし、返信ドラフトを生成します。",
    )
    parser.add_argument(
        "--input", default="sample_data/inquiries.csv",
        help="問い合わせのCSV（既定: sample_data/inquiries.csv）",
    )
    parser.add_argument(
        "--output-dir", default="output", help="レポートの出力先（既定: output）",
    )
    parser.add_argument(
        "--real", action="store_true",
        help="Claude API を使った本物のAI仕分け（要 ANTHROPIC_API_KEY）",
    )
    parser.add_argument(
        "--model", default="claude-haiku-4-5-20251001",
        help="--real 時に使うモデル",
    )
    parser.add_argument(
        "--manual-minutes", type=float, default=7.0,
        help="1件を手作業で仕分け＋下書きする想定時間（分）",
    )
    args = parser.parse_args(argv)

    _load_dotenv()

    try:
        inquiries = load_inquiries(args.input)
    except FileNotFoundError:
        print(f"入力ファイルが見つかりません: {args.input}", file=sys.stderr)
        return 1

    if not inquiries:
        print("問い合わせが0件でした。入力CSVを確認してください。", file=sys.stderr)
        return 1

    backend = get_classifier(args.real, args.model)
    print(f"バックエンド: {backend.name}")
    print(f"{len(inquiries)} 件を処理中…")

    start = time.perf_counter()
    results = []
    for q in inquiries:
        triage = backend.classify(
            q.get("subject", ""), q.get("body", ""), q.get("customer_name", "")
        )
        results.append((q, triage))
    elapsed = time.perf_counter() - start

    os.makedirs(args.output_dir, exist_ok=True)
    md_path = os.path.join(args.output_dir, "triage_report.md")
    csv_path = os.path.join(args.output_dir, "triage_result.csv")

    report.print_summary(results, elapsed, args.manual_minutes)
    report.write_markdown(results, md_path)
    report.write_csv(results, csv_path)

    print(f"📄 詳細レポート: {md_path}")
    print(f"📊 CSV（スプレッドシート取り込み用）: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
