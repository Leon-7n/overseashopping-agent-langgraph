from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import Any, Callable, Optional

from app.application.agents.tool_confirmation import MEMORY_WRITE_TOOLS, awaiting_event
from app.infrastructure.agent_types import (
    Msg,
    ReplyEndEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    UserConfirmResultEvent,
)
from app.infrastructure.eventbus import TradeEventBus
from app.infrastructure.security.output_guard import StreamingOutputGuard

TASK_TOOL_NAMES = frozenset({"TaskCreate", "TaskUpdate", "TaskList", "TaskGet"})


def pending_confirmation_notice(pending: Any, *, reminder: bool) -> str:
    calls = getattr(pending, "tool_calls", None) or []
    is_memory_only = bool(calls) and all(c.name in MEMORY_WRITE_TOOLS for c in calls)
    if reminder:
        if is_memory_only:
            return "请先确认或拒绝待处理的长期记忆操作，再继续对话。"
        return "请先确认或拒绝待处理的操作，再继续对话。"
    if is_memory_only:
        return "这次长期记忆变更还未执行，请在下方确认或拒绝。"
    return "存在待确认的操作还未执行，请在下方确认或拒绝。"


def tasks_snapshot(agent: Any) -> dict:
    tasks = agent.state.tasks_context.tasks
    return {
        "tasks": [
            {"id": task.id, "subject": task.subject, "state": str(task.state)}
            for task in tasks
        ],
    }


async def consume_agent_reply(
    *,
    session_id: str,
    agent: Any,
    inputs: list[Msg] | UserConfirmResultEvent,
    bus: TradeEventBus,
    get_observer: Callable[[], Callable[[Any], None] | None],
    output_guard_enabled: bool,
    on_tool_result: Callable[[str, Optional[str], Any], None],
) -> str:
    agent._globex_incomplete_response = None
    final_text = ""
    interrupted = False
    reply_error: str | None = None
    call_names: dict[str, str] = {}
    stream_guards: dict[str, tuple[str, StreamingOutputGuard]] = {}

    def _emit_safe_delta(observer, reply_id: str, block_id: str, safe_delta: str) -> None:
        if not safe_delta:
            return
        if observer is not None:
            observer(TextBlockDeltaEvent(reply_id=reply_id, block_id=block_id, delta=safe_delta))
        bus.publish(session_id, "token.delta", {"name": agent.name, "token": safe_delta})

    def _flush_block(observer, block_id: str) -> None:
        entry = stream_guards.pop(block_id, None)
        if entry is None:
            return
        reply_id, guard = entry
        tail = guard.flush()
        if tail:
            _emit_safe_delta(observer, reply_id, block_id, tail)

    async with aclosing(agent.reply_stream(inputs or None, yield_final_msg=True)) as events:
        try:
            async for event in events:
                observer = get_observer()
                if isinstance(event, TextBlockStartEvent):
                    stream_guards[event.block_id] = (
                        event.reply_id,
                        StreamingOutputGuard(enabled=output_guard_enabled),
                    )
                    if observer is not None:
                        observer(event)
                    continue
                if isinstance(event, TextBlockDeltaEvent):
                    if event.delta:
                        reply_id, guard = stream_guards.setdefault(
                            event.block_id,
                            (event.reply_id, StreamingOutputGuard(enabled=output_guard_enabled)),
                        )
                        _emit_safe_delta(observer, reply_id, event.block_id, guard.feed(event.delta))
                    continue
                if isinstance(event, TextBlockEndEvent):
                    _flush_block(observer, event.block_id)
                    if observer is not None:
                        observer(event)
                    continue
                if observer is not None:
                    observer(event)
                if isinstance(event, Msg):
                    final_text = event.get_text_content() or ""
                elif isinstance(event, ReplyEndEvent):
                    reason = str(event.finished_reason).lower()
                    interrupted = reason == "interrupted"
                    if reason in {"error", "exceed_max_iters"}:
                        reply_error = "Agent 本轮执行失败" if reason == "error" else "Agent 超出本轮执行步数上限"
                elif isinstance(event, ToolCallStartEvent):
                    call_names[event.tool_call_id] = event.tool_call_name
                elif isinstance(event, ToolResultEndEvent):
                    tool_name = call_names.get(event.tool_call_id)
                    if tool_name in TASK_TOOL_NAMES:
                        bus.publish(session_id, "plan.update", tasks_snapshot(agent))
                    on_tool_result(session_id, tool_name, event)
        finally:
            observer = get_observer()
            for pending_block_id in list(stream_guards):
                _flush_block(observer, pending_block_id)

    if interrupted:
        raise asyncio.CancelledError()
    if reply_error:
        if getattr(agent, '_globex_incomplete_response', None) is not None:
            raise agent._globex_incomplete_response
        raise RuntimeError(reply_error)
    pending_confirm = awaiting_event(agent)
    if pending_confirm is not None:
        return pending_confirmation_notice(pending_confirm, reminder=False)
    return final_text
