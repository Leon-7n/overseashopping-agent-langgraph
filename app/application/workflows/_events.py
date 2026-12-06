from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from typing import Any, Callable, Iterator

from app.infrastructure.agent_types import (
    ReplyStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultState,
    ToolResultTextDeltaEvent,
)

_WORKFLOW_OBSERVER: ContextVar[Callable[[Any], None] | None] = ContextVar(
    "globex_workflow_event_observer",
    default=None,
)


@contextmanager
def bind_workflow_observer(observer: Callable[[Any], None] | None) -> Iterator[None]:
    token = _WORKFLOW_OBSERVER.set(observer)
    try:
        yield
    finally:
        _WORKFLOW_OBSERVER.reset(token)


def current_workflow_observer() -> Callable[[Any], None] | None:
    return _WORKFLOW_OBSERVER.get()


def emit_reply_start(*, session_id: str, reply_id: str, name: str) -> None:
    observer = _WORKFLOW_OBSERVER.get()
    if observer is None:
        return
    observer(ReplyStartEvent(session_id=session_id, reply_id=reply_id, name=name))


def emit_tool_call_started(*, call_id: str, tool_name: str, args: dict[str, Any]) -> None:
    observer = _WORKFLOW_OBSERVER.get()
    if observer is None:
        return
    observer(ToolCallStartEvent(tool_call_id=call_id, tool_call_name=tool_name))
    observer(
        ToolCallDeltaEvent(
            tool_call_id=call_id,
            delta=json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        )
    )
    observer(ToolCallEndEvent(tool_call_id=call_id))
    observer(ToolResultStartEvent(tool_call_id=call_id, tool_call_name=tool_name))


def emit_tool_call_finished(
    *,
    call_id: str,
    tool_name: str,
    payload: dict[str, Any],
    state: ToolResultState = ToolResultState.SUCCESS,
) -> None:
    observer = _WORKFLOW_OBSERVER.get()
    if observer is None:
        return
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    observer(ToolResultTextDeltaEvent(tool_call_id=call_id, delta=serialized))
    observer(
        ToolResultEndEvent(
            tool_call_id=call_id,
            tool_call_name=tool_name,
            output=payload,
            state=state,
        )
    )
