from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from app.infrastructure.security.output_guard import REDACTED, audit_output

_BAD_STATUSES = frozenset({"error", "interrupted", "stopped", "cancelled"})
_BAD_ACTIVITY_STATUSES = frozenset({"error", "cancelled", "interrupted"})
_PII_PATTERNS = (
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
)


def _anon_id(prefix: str, raw: str) -> str:
    digest = hashlib.sha256((raw or "").encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _sanitize_text(value: str, *, sensitive_ids: tuple[str, ...] = ()) -> str:
    _, cleaned = audit_output(value or "")
    for raw_id in sensitive_ids:
        if raw_id and len(raw_id) >= 4 and raw_id in cleaned:
            cleaned = cleaned.replace(raw_id, REDACTED)
    for pattern in _PII_PATTERNS:
        cleaned = pattern.sub(REDACTED, cleaned)
    return cleaned


def _extract_query(input_payload: dict[str, Any], *, sensitive_ids: tuple[str, ...]) -> str:
    messages = input_payload.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return _sanitize_text(content.strip(), sensitive_ids=sensitive_ids)
    raw = input_payload.get("raw_query") or input_payload.get("query") or ""
    return _sanitize_text(str(raw).strip(), sensitive_ids=sensitive_ids)


def _add_signal(signals: list[str], tag: str) -> None:
    if tag not in signals:
        signals.append(tag)


def _collect_run_signals(
    status: str,
    events: list[dict[str, Any]],
    *,
    sensitive_ids: tuple[str, ...],
) -> tuple[list[str], list[str], str]:
    signals: list[str] = []
    tools: list[str] = []
    error_summary = ""

    if status in _BAD_STATUSES:
        _add_signal(signals, f"status:{status}")

    for ev in events:
        ev_type = str(ev.get("type") or "")
        if ev_type == "RUN_ERROR":
            _add_signal(signals, "event:RUN_ERROR")
            code = ev.get("code")
            if isinstance(code, str) and code:
                _add_signal(signals, f"code:{code}")
            if not error_summary and ev.get("message"):
                error_summary = _sanitize_text(str(ev["message"]), sensitive_ids=sensitive_ids)
        elif ev_type == "TOOL_CALL_START":
            tool_name = ev.get("toolCallName") or ev.get("name")
            if isinstance(tool_name, str) and tool_name:
                tools.append(tool_name)
        elif ev_type == "CUSTOM":
            name = str(ev.get("name") or "")
            value = ev.get("value")
            if name == "error":
                _add_signal(signals, "event:custom_error")
                if isinstance(value, dict):
                    msg = str(value.get("message") or "")
                    if "reasons" in value or "漂移" in msg:
                        _add_signal(signals, "signal:drift")
                    if "输出审核" in msg or "脱敏" in msg:
                        _add_signal(signals, "signal:output_guard")
                    if value.get("retrying"):
                        _add_signal(signals, "signal:transient_retry")
                    if not error_summary and msg:
                        error_summary = _sanitize_text(msg, sensitive_ids=sensitive_ids)
            elif name == "model.fallback":
                _add_signal(signals, "event:model_fallback")
            elif name == "activity.upsert" and isinstance(value, dict):
                act_status = str(value.get("status") or "")
                if act_status in _BAD_ACTIVITY_STATUSES:
                    _add_signal(signals, f"activity:{act_status}")
                    if not error_summary and value.get("error"):
                        error_summary = _sanitize_text(str(value["error"]), sensitive_ids=sensitive_ids)

    return signals, tools, error_summary


def export_badcases(db_path: str | Path, output_path: str | Path, *, limit: int = 200) -> list[dict[str, Any]]:
    source = Path(db_path)
    if not source.exists():
        raise FileNotFoundError(f"未找到 AG-UI 运行日志库：{source}")

    max_records = max(1, int(limit))
    conn = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    records: list[dict[str, Any]] = []
    exported_at = datetime.now(timezone.utc).isoformat()
    try:
        cursor = conn.execute(
            "SELECT run_id, session_id, buyer_id, input_json, status, created_at "
            "FROM agui_runs ORDER BY created_at DESC",
        )
        for row in cursor:
            if len(records) >= max_records:
                break
            run_id = str(row["run_id"])
            session_id = str(row["session_id"] or "")
            buyer_id = str(row["buyer_id"] or "")
            sensitive_ids = (buyer_id, session_id, run_id)
            status = str(row["status"] or "")
            try:
                input_payload = json.loads(row["input_json"] or "{}")
            except ValueError:
                input_payload = {}
            event_rows = conn.execute(
                "SELECT event_json FROM agui_events WHERE run_id=? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
            events: list[dict[str, Any]] = []
            for ev_row in event_rows:
                try:
                    parsed = json.loads(ev_row["event_json"] or "{}")
                    if isinstance(parsed, dict):
                        events.append(parsed)
                except ValueError:
                    continue

            signals, tools, error_summary = _collect_run_signals(status, events, sensitive_ids=sensitive_ids)
            if not signals:
                continue

            anon_run = _anon_id("run", run_id)
            records.append(
                {
                    "case_id": f"badcase-{anon_run}",
                    "source_run_digest": anon_run,
                    "session_digest": _anon_id("sess", session_id),
                    "buyer_digest": _anon_id("buyer", buyer_id),
                    "status": status,
                    "signals": signals,
                    "sanitized_query": _extract_query(input_payload, sensitive_ids=sensitive_ids),
                    "error_summary": error_summary,
                    "tool_sequence": tools,
                    "exported_at": exported_at,
                },
            )
    finally:
        conn.close()

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for item in records:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 AGUIJournal 导出脱敏坏例 JSONL")
    parser.add_argument("--db", required=True, help="ag_ui_runs.db 路径")
    parser.add_argument("--output", required=True, help="输出 JSONL 文件路径")
    parser.add_argument("--limit", type=int, default=200, help="最多导出 N 条坏例")
    args = parser.parse_args(argv)
    exported = export_badcases(args.db, args.output, limit=args.limit)
    print(json.dumps({"exported": len(exported), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
