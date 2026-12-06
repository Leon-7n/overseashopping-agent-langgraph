# -*- coding: utf-8 -*-
"""基于 LangGraph StateGraph 的核心智能体运行时。

以 LangGraph `StateGraph` + `MemorySaver` + `interrupt`/`Command` 作为单一编排引擎：
- 状态图拓扑：prepare_turn -> decide -> (compress | reasoning | acting | hitl_interrupt | finalize)
- 节点外围保留洋葱式中间件扩展点（on_reply / on_system_prompt / on_model_call / on_reasoning / on_acting / on_check_permission / on_compress_context）
- 工具暂停（ASK）同时支持持久化 `AgentState` 的 `UserConfirmResultEvent` 恢复与原生 `langgraph.types.interrupt` + `Command(resume=...)` 检查点恢复
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import datetime as dt
import hashlib
import inspect
import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypedDict

import json_repair
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from app.infrastructure.agent_types import (
    AgentEvent,
    AgentState,
    AssistantMsg,
    ChatResponse,
    ContentBlock,
    ContextConfig,
    DataBlock,
    FinishedReason,
    MiddlewareBase,
    Msg,
    PermissionBehavior,
    PermissionDecision,
    ReActConfig,
    ReplyEndEvent,
    ReplyFinishedReason,
    ReplyStartEvent,
    RequireUserConfirmEvent,
    SystemMsg,
    TextBlock,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlock,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallBlock,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolCallState,
    ToolChunk,
    ToolChoice,
    ToolResultBlock,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultState,
    ToolResultTextDeltaEvent,
    Toolkit,
    Usage,
    UserConfirmResultEvent,
    UserMsg,
)


@dataclass(slots=True)
class _ActionBatch:
    allowed_pairs: list[tuple[ToolCallBlock, dict[str, Any]]]
    ask_calls: list[ToolCallBlock]
    denied_results: list[ToolResultBlock]
    state_updates: dict[str, ToolCallState]


class GraphTurnState(TypedDict, total=False):
    """LangGraph StateGraph 单轮对话执行状态 schema。"""

    inputs: Any
    iteration: int
    pending_tool_calls: list[ToolCallBlock]
    last_assistant_msg: Msg | None
    final_msg: Msg | None
    finished_reason: ReplyFinishedReason
    awaiting_confirmation: bool
    compressed_once: bool
    enable_langgraph_interrupt: bool
    route: str


_active_event_emit: ContextVar[Callable[[Any], None] | None] = ContextVar(
    "langgraph_agent_event_emit",
    default=None,
)


def _has_override(middleware: Any, hook_name: str) -> bool:
    fn = getattr(middleware, hook_name, None)
    if not callable(fn):
        return False
    cls_fn = getattr(type(middleware), hook_name, None)
    base_fn = getattr(MiddlewareBase, hook_name, None)
    return cls_fn is not base_fn


def _parse_tool_args(raw_input: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw_input, dict):
        return dict(raw_input)
    text = str(raw_input or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except ValueError:
        repaired = json_repair.loads(text)
        return repaired if isinstance(repaired, dict) else {}


def _block_to_summary_schema(summary_schema: dict[str, Any]) -> type[BaseModel]:
    """根据 ContextConfig.summary_schema 构造用于校验五字段摘要的 Pydantic 模型。"""
    from pydantic import create_model

    props = summary_schema.get("properties") or {}
    fields = {name: (str, ...) for name in props} or {
        "task_overview": (str, ...),
        "current_state": (str, ...),
        "important_discoveries": (str, ...),
        "next_steps": (str, ...),
        "context_to_preserve": (str, ...),
    }
    return create_model("DynamicSummarySchema", **fields)  # type: ignore[call-overload]


class LangGraphAgent:
    """基于 LangGraph StateGraph 编译执行的主/子智能体基类。"""

    def __init__(
        self,
        name: str = "agent",
        system_prompt: str = "",
        model: Any = None,
        *,
        toolkit: Toolkit | None = None,
        middlewares: Sequence[Any] | None = None,
        context_config: ContextConfig | None = None,
        state: AgentState | None = None,
        react_config: ReActConfig | None = None,
        checkpointer: Any = None,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.model = model
        self.toolkit = toolkit or Toolkit()
        self.middlewares = list(middlewares or [])
        self.context_config = context_config or ContextConfig()
        self.state = state or AgentState()
        self.react_config = react_config or ReActConfig()
        self.checkpointer = checkpointer or MemorySaver()

        self._reply_middlewares = [m for m in self.middlewares if _has_override(m, "on_reply")]
        self._system_prompt_middlewares = [m for m in self.middlewares if _has_override(m, "on_system_prompt")]
        self._model_call_middlewares = [m for m in self.middlewares if _has_override(m, "on_model_call")]
        self._reasoning_middlewares = [m for m in self.middlewares if _has_override(m, "on_reasoning")]
        self._acting_middlewares = [m for m in self.middlewares if _has_override(m, "on_acting")]
        self._check_permission_middlewares = [m for m in self.middlewares if _has_override(m, "on_check_permission")]
        self._compress_context_middlewares = [m for m in self.middlewares if _has_override(m, "on_compress_context")]

        self._read_hashes: dict[str, str] = {}
        self._graph_builder = self._build_graph_builder()
        self._turn_graph: CompiledStateGraph = self._graph_builder.compile()
        self._checked_graph: CompiledStateGraph | None = None

    @property
    def graph(self) -> CompiledStateGraph:
        if self._checked_graph is None:
            self._checked_graph = self._graph_builder.compile(checkpointer=self.checkpointer)
        return self._checked_graph

    @property
    def _system_prompt(self) -> str:
        return self.system_prompt

    @_system_prompt.setter
    def _system_prompt(self, value: str) -> None:
        self.system_prompt = value

    def _emit(self, event: Any) -> None:
        sink = _active_event_emit.get()
        if sink is not None:
            sink(event)

    # ---- LangGraph StateGraph 构建与节点实现 ----

    def _build_graph_builder(self) -> StateGraph:
        builder: StateGraph = StateGraph(GraphTurnState)
        builder.add_node("prepare_turn", self._node_prepare_turn)
        builder.add_node("decide", self._node_decide)
        builder.add_node("compress", self._node_compress)
        builder.add_node("reasoning", self._node_reasoning)
        builder.add_node("acting", self._node_acting)
        builder.add_node("hitl_interrupt", self._node_hitl_interrupt)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "prepare_turn")
        builder.add_conditional_edges(
            "prepare_turn",
            lambda state: state.get("route", "decide"),
            {
                "decide": "decide",
                "acting": "acting",
                "reasoning": "reasoning",
                "finalize": "finalize",
            },
        )
        builder.add_conditional_edges(
            "decide",
            lambda state: state.get("route", "reasoning"),
            {
                "compress": "compress",
                "reasoning": "reasoning",
                "acting": "acting",
                "finalize": "finalize",
            },
        )
        builder.add_edge("compress", "reasoning")
        builder.add_conditional_edges(
            "reasoning",
            lambda state: state.get("route", "finalize"),
            {
                "acting": "acting",
                "finalize": "finalize",
            },
        )
        builder.add_conditional_edges(
            "acting",
            lambda state: state.get("route", "decide"),
            {
                "decide": "decide",
                "hitl_interrupt": "hitl_interrupt",
                "finalize": "finalize",
            },
        )
        builder.add_conditional_edges(
            "hitl_interrupt",
            lambda state: state.get("route", "finalize"),
            {
                "acting": "acting",
                "reasoning": "reasoning",
                "finalize": "finalize",
            },
        )
        builder.add_edge("finalize", END)
        return builder

    def _apply_confirmation_results(self, results: list[Any]) -> tuple[list[ToolCallBlock], list[ToolResultBlock]]:
        """把用户审批决定写回 AgentState，并返回批准执行列表与拒绝结果块。"""
        approved_calls: list[ToolCallBlock] = []
        denied_results: list[ToolResultBlock] = []
        target_states = {cr.tool_call.id: cr.confirmed for cr in results}
        for msg in self.state.context:
            for block in msg.content:
                if isinstance(block, ToolCallBlock) and block.id in target_states:
                    if target_states[block.id]:
                        block.state = ToolCallState.ALLOWED
                        approved_calls.append(block.model_copy(deep=True))
                    else:
                        block.state = ToolCallState.DENIED
                        denied_results.append(
                            ToolResultBlock(
                                id=block.id,
                                name=block.name,
                                output="用户拒绝执行该操作。",
                                state=ToolResultState.DENIED,
                            ),
                        )
        if denied_results:
            for dr in denied_results:
                self._emit(ToolResultStartEvent(tool_call_id=dr.id, tool_call_name=dr.name))
                self._emit(ToolResultEndEvent(
                    tool_call_id=dr.id,
                    tool_call_name=dr.name,
                    output=[TextBlock(text=str(dr.output))],
                    state=ToolResultState.DENIED,
                ))
            self.state.context.append(Msg(name="tool", role="assistant", content=denied_results))
        return approved_calls, denied_results

    async def _node_prepare_turn(self, state: GraphTurnState) -> dict[str, Any]:
        inputs = state.get("inputs")
        is_confirm_resume = isinstance(inputs, UserConfirmResultEvent)
        if is_confirm_resume:
            self.state.reply_id = inputs.reply_id or self.state.reply_id or uuid.uuid4().hex
        else:
            self.state.reply_id = uuid.uuid4().hex

        self._emit(
            ReplyStartEvent(
                session_id=self.state.session_id,
                reply_id=self.state.reply_id,
                name=self.name,
            ),
        )

        if is_confirm_resume:
            approved_calls, _ = self._apply_confirmation_results(list(inputs.confirm_results))
            if approved_calls:
                return {
                    "iteration": 0,
                    "pending_tool_calls": approved_calls,
                    "finished_reason": ReplyFinishedReason.STOP,
                    "awaiting_confirmation": False,
                    "compressed_once": False,
                    "route": "acting",
                }
            return {
                "iteration": 0,
                "pending_tool_calls": [],
                "finished_reason": ReplyFinishedReason.STOP,
                "awaiting_confirmation": False,
                "compressed_once": False,
                "route": "reasoning",
            }

        if inputs is not None:
            incoming = inputs if isinstance(inputs, list) else [inputs]
            for item in incoming:
                if isinstance(item, Msg):
                    self.state.context.append(item)
                elif isinstance(item, str):
                    self.state.context.append(UserMsg(name="user", content=item))
        return {
            "iteration": 0,
            "pending_tool_calls": [],
            "finished_reason": ReplyFinishedReason.STOP,
            "awaiting_confirmation": False,
            "compressed_once": False,
            "route": "decide",
        }

    async def _node_decide(self, state: GraphTurnState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 0))
        if iteration >= int(self.react_config.max_iters):
            return {
                "finished_reason": ReplyFinishedReason.EXCEED_MAX_ITERS,
                "route": "finalize",
            }

        pending = state.get("pending_tool_calls") or []
        if pending:
            return {"route": "acting"}

        if (
            not state.get("compressed_once", False)
            and self.model is not None
            and hasattr(self.model, "count_tokens")
            and getattr(self.model, "context_size", 0) > 0
            and len(self.state.context) > 2
        ):
            prepared = await self._prepare_model_input()
            decider = next(
                (mw for mw in self._compress_context_middlewares if callable(getattr(mw, "should_compress", None))),
                None,
            )
            if decider is not None:
                if await decider.should_compress(self, prepared):
                    return {"route": "compress"}
            else:
                tokens = await self.model.count_tokens(
                    messages=prepared["messages"],
                    tools=prepared.get("tools"),
                )
                if tokens >= self.context_config.trigger_ratio * self.model.context_size:
                    return {"route": "compress"}

        return {"route": "reasoning"}

    async def _node_compress(self, state: GraphTurnState) -> dict[str, Any]:
        del state
        await self._compress_context(context_config=self.context_config)
        return {"compressed_once": True, "route": "reasoning"}

    async def _node_reasoning(self, state: GraphTurnState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 0))
        final_blocks: list[ContentBlock] = []
        final_usage: Usage | None = None

        async def _base_reasoning(**_kwargs: Any) -> AsyncGenerator[ChatResponse, None]:
            prepared = await self._prepare_model_input()
            response = await self._call_model(**prepared)
            if isinstance(response, AsyncIterable):
                last_chunk: ChatResponse | None = None
                try:
                    async for chunk in response:
                        last_chunk = chunk
                        yield chunk
                finally:
                    if hasattr(response, "aclose"):
                        await response.aclose()
                if last_chunk is None:
                    return
            else:
                yield response

        chain = _base_reasoning
        for middleware in reversed(self._reasoning_middlewares):
            current_mw = middleware
            next_fn = chain

            async def _wrapped(
                _mw: Any = current_mw,
                _next: Any = next_fn,
                **kw: Any,
            ) -> AsyncGenerator[Any, None]:
                async def _merged_next(**call_kw: Any) -> AsyncGenerator[Any, None]:
                    async for sub in _next(**{**kw, **call_kw}):
                        yield sub

                async for item in _mw.on_reasoning(self, kw, _merged_next):
                    yield item

            chain = _wrapped

        streamed_text = ""
        text_block_id = f"txt_{uuid.uuid4().hex[:12]}"
        text_started = False
        streamed_thinking = ""
        think_block_id = f"thk_{uuid.uuid4().hex[:12]}"
        think_started = False
        last_chunk: ChatResponse | None = None

        async for chunk in chain():
            if not isinstance(chunk, ChatResponse):
                continue
            last_chunk = chunk
            blocks = chunk.content if isinstance(chunk.content, list) else []
            if not chunk.is_last:
                for block in blocks:
                    if isinstance(block, ThinkingBlock) and block.thinking:
                        if not think_started:
                            think_started = True
                            self._emit(ThinkingBlockStartEvent(reply_id=self.state.reply_id, block_id=think_block_id))
                        streamed_thinking += block.thinking
                        self._emit(ThinkingBlockDeltaEvent(
                            reply_id=self.state.reply_id,
                            block_id=think_block_id,
                            delta=block.thinking,
                        ))
                    elif isinstance(block, TextBlock) and block.text:
                        if not text_started:
                            text_started = True
                            self._emit(TextBlockStartEvent(reply_id=self.state.reply_id, block_id=text_block_id))
                        streamed_text += block.text
                        self._emit(TextBlockDeltaEvent(
                            reply_id=self.state.reply_id,
                            block_id=text_block_id,
                            delta=block.text,
                        ))

        if last_chunk is not None:
            raw_blocks = last_chunk.content if isinstance(last_chunk.content, list) else []
            final_blocks = list(raw_blocks)
            final_usage = last_chunk.usage

            full_thinking = "".join(b.thinking for b in final_blocks if isinstance(b, ThinkingBlock))
            if full_thinking and not think_started:
                think_started = True
                self._emit(ThinkingBlockStartEvent(reply_id=self.state.reply_id, block_id=think_block_id))
                self._emit(ThinkingBlockDeltaEvent(
                    reply_id=self.state.reply_id,
                    block_id=think_block_id,
                    delta=full_thinking,
                ))
            elif len(full_thinking) > len(streamed_thinking):
                self._emit(ThinkingBlockDeltaEvent(
                    reply_id=self.state.reply_id,
                    block_id=think_block_id,
                    delta=full_thinking[len(streamed_thinking):],
                ))
            if think_started:
                self._emit(ThinkingBlockEndEvent(reply_id=self.state.reply_id, block_id=think_block_id))

            full_text = "".join(b.text for b in final_blocks if isinstance(b, TextBlock))
            if full_text and not text_started:
                text_started = True
                self._emit(TextBlockStartEvent(reply_id=self.state.reply_id, block_id=text_block_id))
                self._emit(TextBlockDeltaEvent(
                    reply_id=self.state.reply_id,
                    block_id=text_block_id,
                    delta=full_text,
                ))
            elif len(full_text) > len(streamed_text):
                self._emit(TextBlockDeltaEvent(
                    reply_id=self.state.reply_id,
                    block_id=text_block_id,
                    delta=full_text[len(streamed_text):],
                ))
            if text_started:
                self._emit(TextBlockEndEvent(reply_id=self.state.reply_id, block_id=text_block_id))

            tool_calls = [b for b in final_blocks if isinstance(b, ToolCallBlock)]
            for tc in tool_calls:
                args_str = tc.input if isinstance(tc.input, str) else json.dumps(tc.input, ensure_ascii=False)
                self._emit(ToolCallStartEvent(tool_call_id=tc.id, tool_call_name=tc.name))
                if args_str:
                    self._emit(ToolCallDeltaEvent(tool_call_id=tc.id, delta=args_str))
                self._emit(ToolCallEndEvent(tool_call_id=tc.id))
        else:
            tool_calls = []

        assistant_msg = self._save_to_context(final_blocks, final_usage)
        next_route = "acting" if tool_calls else "finalize"
        return {
            "iteration": iteration + 1,
            "last_assistant_msg": assistant_msg,
            "final_msg": assistant_msg,
            "pending_tool_calls": tool_calls,
            "finished_reason": ReplyFinishedReason.STOP,
            "route": next_route,
        }

    async def _check_permission(self, tool_call: ToolCallBlock, tool_input: dict[str, Any]) -> PermissionDecision:
        async def _default_check(**_kwargs: Any) -> PermissionDecision:
            perm_ctx = self.state.permission_context
            if any(r.behavior == PermissionBehavior.DENY for r in perm_ctx.deny_rules.get(tool_call.name, ())):
                return PermissionDecision(
                    behavior=PermissionBehavior.DENY,
                    message=f"策略禁止执行工具 {tool_call.name}",
                )
            if tool_call.state == ToolCallState.ALLOWED:
                return PermissionDecision(behavior=PermissionBehavior.ALLOW)
            if not getattr(perm_ctx, "enforce_allowlist", False):
                return PermissionDecision(behavior=PermissionBehavior.ALLOW)
            target = self.toolkit.get_tool(tool_call.name)
            if target is not None and getattr(target, "is_read_only", False):
                return PermissionDecision(behavior=PermissionBehavior.ALLOW)
            if any(r.behavior == PermissionBehavior.ALLOW for r in perm_ctx.allow_rules.get(tool_call.name, ())):
                return PermissionDecision(behavior=PermissionBehavior.ALLOW)
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"工具 {tool_call.name} 未在自动放行白名单中，需要人工确认后执行",
            )

        chain = _default_check
        for middleware in reversed(self._check_permission_middlewares):
            current_mw = middleware
            next_fn = chain

            async def _wrapped(
                _mw: Any = current_mw,
                _next: Any = next_fn,
                **kw: Any,
            ) -> PermissionDecision:
                async def _merged_next(**call_kw: Any) -> PermissionDecision:
                    return await _next(**{**kw, **call_kw})

                return await _mw.on_check_permission(self, kw, _merged_next)

            chain = _wrapped

        return await chain(tool_call=tool_call, tool_input=tool_input)

    async def _execute_single_tool(self, tool_call: ToolCallBlock, parsed_args: dict[str, Any]) -> ToolResultBlock:
        self._emit(ToolResultStartEvent(tool_call_id=tool_call.id, tool_call_name=tool_call.name))
        tool = self.toolkit.get_tool(tool_call.name)

        async def _base_acting(**kw: Any) -> AsyncGenerator[ToolChunk, None]:
            call = kw["tool_call"]
            args = dict(kw["tool_input"])
            target = self.toolkit.get_tool(call.name)
            if target is None:
                yield ToolChunk(
                    content=[TextBlock(text=f"[error] 工具 {call.name} 未注册")],
                    state=ToolResultState.ERROR,
                )
                return
            if getattr(target, "is_state_injected", False):
                args["_agent_state"] = self.state
            result = await target(**args)
            if isinstance(result, AsyncIterable):
                async for chunk in result:
                    yield chunk
            elif isinstance(result, ToolChunk):
                yield result
            else:
                yield ToolChunk(content=[TextBlock(text=str(result))], state=ToolResultState.SUCCESS)

        chain = _base_acting
        for middleware in reversed(self._acting_middlewares):
            current_mw = middleware
            next_fn = chain

            async def _wrapped(
                _mw: Any = current_mw,
                _next: Any = next_fn,
                **kw: Any,
            ) -> AsyncGenerator[Any, None]:
                async def _merged_next(**call_kw: Any) -> AsyncGenerator[Any, None]:
                    async for sub in _next(**{**kw, **call_kw}):
                        yield sub

                async for item in _mw.on_acting(self, kw, _merged_next):
                    yield item

            chain = _wrapped

        last_chunk: ToolChunk | None = None
        async for chunk in chain(tool_call=tool_call, tool_input=parsed_args):
            if isinstance(chunk, ToolChunk):
                last_chunk = chunk
                for block in chunk.content or []:
                    if isinstance(block, TextBlock) and block.text:
                        self._emit(ToolResultTextDeltaEvent(tool_call_id=tool_call.id, delta=block.text))
                    elif isinstance(block, DataBlock):
                        self._emit(
                            ToolResultDataDeltaEvent(
                                tool_call_id=tool_call.id,
                                media_type=block.media_type,
                                url=block.url,
                            ),
                        )

        final_chunk = last_chunk or ToolChunk(content=[TextBlock(text="")], state=ToolResultState.SUCCESS)
        self._emit(
            ToolResultEndEvent(
                tool_call_id=tool_call.id,
                tool_call_name=tool_call.name,
                output=list(final_chunk.content),
                state=final_chunk.state,
            ),
        )
        return ToolResultBlock(
            id=tool_call.id,
            name=tool_call.name,
            output=list(final_chunk.content),
            state=final_chunk.state,
            metadata=dict(final_chunk.metadata),
        )

    def _mark_tool_calls_state(self, updates: dict[str, ToolCallState]) -> None:
        for msg in self.state.context:
            for block in msg.content:
                if isinstance(block, ToolCallBlock) and block.id in updates:
                    block.state = updates[block.id]

    def _partition_tool_calls(
        self,
        parsed_list: list[tuple[ToolCallBlock, dict[str, Any]]],
        decisions: list[PermissionDecision],
    ) -> _ActionBatch:
        batch = _ActionBatch(allowed_pairs=[], ask_calls=[], denied_results=[], state_updates={})
        for (call, parsed_args), decision in zip(parsed_list, decisions):
            if decision.behavior == PermissionBehavior.ASK:
                copied = call.model_copy(deep=True)
                copied.state = ToolCallState.ASKING
                batch.ask_calls.append(copied)
                batch.state_updates[call.id] = ToolCallState.ASKING
            elif decision.behavior == PermissionBehavior.DENY:
                message = decision.message or "权限策略拒绝执行"
                batch.state_updates[call.id] = ToolCallState.DENIED
                self._emit(ToolResultStartEvent(tool_call_id=call.id, tool_call_name=call.name))
                self._emit(
                    ToolResultEndEvent(
                        tool_call_id=call.id,
                        tool_call_name=call.name,
                        output=[TextBlock(text=message)],
                        state=ToolResultState.DENIED,
                    ),
                )
                batch.denied_results.append(
                    ToolResultBlock(
                        id=call.id,
                        name=call.name,
                        output=[TextBlock(text=message)],
                        state=ToolResultState.DENIED,
                    ),
                )
            else:
                batch.allowed_pairs.append((call, parsed_args))
        return batch

    async def _execute_allowed_calls(
        self,
        allowed_pairs: list[tuple[ToolCallBlock, dict[str, Any]]],
    ) -> list[ToolResultBlock]:
        if not allowed_pairs:
            return []
        all_concurrent = all(
            getattr(self.toolkit.get_tool(call.name), "is_concurrency_safe", False)
            for call, _ in allowed_pairs
        )
        if all_concurrent and len(allowed_pairs) > 1:
            results = list(
                await asyncio.gather(
                    *(self._execute_single_tool(call, args) for call, args in allowed_pairs),
                ),
            )
        else:
            results = [await self._execute_single_tool(call, args) for call, args in allowed_pairs]
        self._mark_tool_calls_state({call.id: ToolCallState.FINISHED for call, _ in allowed_pairs})
        return results

    async def _node_acting(self, state: GraphTurnState) -> dict[str, Any]:
        calls = list(state.get("pending_tool_calls") or [])
        if not calls:
            return {"route": "decide"}

        parsed_list = [(call, _parse_tool_args(call.input)) for call in calls]
        decisions = [await self._check_permission(call, parsed_args) for call, parsed_args in parsed_list]
        batch = self._partition_tool_calls(parsed_list, decisions)
        if batch.state_updates:
            self._mark_tool_calls_state(batch.state_updates)

        executed_results = await self._execute_allowed_calls(batch.allowed_pairs)
        all_results = [*batch.denied_results, *executed_results]
        if all_results:
            self.state.context.append(Msg(name="tool", role="assistant", content=all_results))

        if batch.ask_calls:
            self._emit(RequireUserConfirmEvent(reply_id=self.state.reply_id, tool_calls=batch.ask_calls))
            return {
                "pending_tool_calls": batch.ask_calls,
                "awaiting_confirmation": True,
                "route": "hitl_interrupt",
            }

        return {
            "pending_tool_calls": [],
            "awaiting_confirmation": False,
            "route": "decide",
        }

    async def _node_hitl_interrupt(self, state: GraphTurnState) -> dict[str, Any]:
        calls = list(state.get("pending_tool_calls") or [])
        if state.get("enable_langgraph_interrupt", False):
            resume_payload = interrupt(
                {
                    "reply_id": self.state.reply_id,
                    "tool_calls": [c.model_dump(mode="json") for c in calls],
                },
            )
            decisions = resume_payload if isinstance(resume_payload, dict) else {"approved": bool(resume_payload)}
            results: list[Any] = []
            for call in calls:
                approved = decisions.get(f"{self.state.reply_id}:{call.id}", decisions.get(call.id, decisions.get("approved", False)))
                results.append(
                    type("_ResumeItem", (), {"confirmed": bool(approved), "tool_call": call})(),
                )
            approved_calls, _ = self._apply_confirmation_results(results)
            if approved_calls:
                return {
                    "pending_tool_calls": approved_calls,
                    "awaiting_confirmation": False,
                    "route": "acting",
                }
            return {
                "pending_tool_calls": [],
                "awaiting_confirmation": False,
                "route": "reasoning",
            }
        return {
            "pending_tool_calls": [],
            "awaiting_confirmation": True,
            "route": "finalize",
        }

    async def _node_finalize(self, state: GraphTurnState) -> dict[str, Any]:
        reason = state.get("finished_reason") or ReplyFinishedReason.STOP
        final_msg = state.get("final_msg")
        if final_msg is None:
            for msg in reversed(self.state.context):
                if msg.role == "assistant" and msg.name == self.name:
                    final_msg = msg
                    break
            if final_msg is None:
                final_msg = AssistantMsg(name=self.name, content=[TextBlock(text="")])
        self._emit(
            ReplyEndEvent(
                session_id=self.state.session_id,
                reply_id=self.state.reply_id,
                finished_reason=reason,
            ),
        )
        return {"final_msg": final_msg}

    # ---- 模型输入准备 / 模型调用 / 上下文压缩 ----

    async def _prepare_model_input(self) -> dict[str, Any]:
        prompt = self.system_prompt
        for middleware in self._system_prompt_middlewares:
            prompt = await middleware.on_system_prompt(self, prompt)
        messages: list[Msg] = []
        if prompt:
            messages.append(SystemMsg(name="system", content=[TextBlock(text=prompt)]))
        if self.state.summary:
            messages.append(UserMsg(name="context_summary", content=[TextBlock(text=self.state.summary)]))
        messages.extend(self.state.context)
        tools = await self.toolkit.get_tool_schemas()
        return {"messages": messages, "tools": tools}

    async def _call_model(
        self,
        messages: Sequence[Msg | dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
    ) -> Any:
        async def _base_call(**kw: Any) -> Any:
            return await self.model(
                kw["messages"],
                tools=kw.get("tools"),
                tool_choice=kw.get("tool_choice"),
            )

        chain = _base_call
        for middleware in reversed(self._model_call_middlewares):
            current_mw = middleware
            next_fn = chain

            async def _wrapped(
                _mw: Any = current_mw,
                _next: Any = next_fn,
                **kw: Any,
            ) -> Any:
                async def _merged_next(**call_kw: Any) -> Any:
                    return await _next(**{**kw, **call_kw})

                return await _mw.on_model_call(self, kw, _merged_next)

            chain = _wrapped

        return await chain(
            messages=list(messages),
            tools=list(tools or []),
            tool_choice=tool_choice,
            current_model=self.model,
        )

    def _save_to_context(self, content: Any, usage: Usage | None = None) -> Msg:
        msg = AssistantMsg(name=self.name, content=content)
        if usage is not None:
            msg.append_usage(
                Usage(
                    input_tokens=getattr(usage, "input_tokens", 0) or 0,
                    output_tokens=getattr(usage, "output_tokens", 0) or 0,
                    time=getattr(usage, "time", 0.0) or 0.0,
                    cache_input_tokens=getattr(usage, "cache_input_tokens", None),
                    cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", None),
                    metadata=dict(getattr(usage, "metadata", None) or {}),
                ),
            )
        self.state.context.append(msg)
        return msg

    async def _clear_unreserved_read_cache(self, reserved: Sequence[Msg]) -> None:
        reserved_ids = {m.id for m in reserved}
        self._read_hashes = {k: v for k, v in self._read_hashes.items() if k in reserved_ids}

    async def _split_context_for_compression(
        self,
        to_reserved_tokens: int,
        tools: Any = None,
    ) -> tuple[list[Msg], list[Msg]]:
        del tools
        ctx = self.state.context
        if len(ctx) <= 2:
            return [], list(ctx)
        acc = 0
        split_idx = max(1, len(ctx) - 2)
        for i in range(len(ctx) - 1, -1, -1):
            est = max(1, len(ctx[i].model_dump_json().encode("utf-8")) // 3)
            if acc + est > to_reserved_tokens and i < len(ctx) - 1:
                split_idx = i + 1
                break
            acc += est
            split_idx = i
        return copy.deepcopy(ctx[:split_idx]), copy.deepcopy(ctx[split_idx:])

    async def _compress_context_impl(
        self,
        context_config: ContextConfig | None = None,
        instructions: Any = None,
    ) -> None:
        cfg = context_config or self.context_config
        reserve_tokens = max(1024, int((getattr(self.model, "context_size", 128000)) * cfg.reserve_ratio))
        tools = await self.toolkit.get_tool_schemas()
        head, tail = await self._split_context_for_compression(reserve_tokens, tools)
        if not head:
            return

        now_str = dt.datetime.now(dt.timezone.utc).isoformat()
        prompt_text = cfg.compression_prompt.replace("{current_time}", now_str)
        if instructions is not None:
            prompt_text += "\n" + getattr(instructions, "text", str(instructions))

        summary_msgs: list[Msg] = [SystemMsg(name="system", content=prompt_text)]
        if self.state.summary:
            summary_msgs.append(UserMsg(name="previous_summary", content=self.state.summary))
        summary_msgs.extend(head)
        summary_msgs.append(UserMsg(name="context_summary_request", content="请按要求输出五字段摘要 JSON。"))

        schema_cls = _block_to_summary_schema(cfg.summary_schema)
        res = await self.model.generate_structured_output(summary_msgs, schema_cls)
        rendered = cfg.summary_template.format(**res.content)
        await self._clear_unreserved_read_cache(tail)
        self.state.summary = rendered
        self.state.context = tail
        if res.usage is not None:
            if not self.state.context:
                self.state.append_context(self.name, [])
            self.state.context[-1].append_usage(
                Usage(
                    input_tokens=res.usage.input_tokens,
                    output_tokens=res.usage.output_tokens,
                    cache_input_tokens=res.usage.cache_input_tokens,
                    cache_creation_input_tokens=res.usage.cache_creation_input_tokens,
                ),
            )

    async def _compress_context(
        self,
        context_config: ContextConfig | None = None,
        instructions: Any = None,
    ) -> Any:
        async def _base_compress(**kw: Any) -> Any:
            return await self._compress_context_impl(
                context_config=kw.get("context_config") or context_config,
                instructions=kw.get("instructions") or instructions,
            )

        chain = _base_compress
        for middleware in reversed(self._compress_context_middlewares):
            current_mw = middleware
            next_fn = chain

            async def _wrapped(
                _mw: Any = current_mw,
                _next: Any = next_fn,
                **kw: Any,
            ) -> Any:
                async def _merged_next(**call_kw: Any) -> Any:
                    return await _next(**{**kw, **call_kw})

                return await _mw.on_compress_context(self, kw, _merged_next)

            chain = _wrapped

        return await chain(context_config=context_config, instructions=instructions)

    # ---- 对外执行入口：reply / reply_stream ----

    async def reply_stream(
        self,
        inputs: Any = None,
        *,
        yield_final_msg: bool = False,
    ) -> AsyncGenerator[Any, None]:
        async def _graph_stream(**kw: Any) -> AsyncGenerator[Any, None]:
            turn_inputs = kw.get("inputs")
            queue: asyncio.Queue[Any] = asyncio.Queue()
            _DONE = object()
            token = _active_event_emit.set(queue.put_nowait)
            final_state: dict[str, Any] = {}

            async def _run_graph() -> None:
                try:
                    initial: GraphTurnState = {
                        "inputs": turn_inputs,
                        "iteration": 0,
                        "pending_tool_calls": [],
                        "last_assistant_msg": None,
                        "final_msg": None,
                        "finished_reason": ReplyFinishedReason.STOP,
                        "awaiting_confirmation": False,
                        "compressed_once": False,
                        "enable_langgraph_interrupt": False,
                        "route": "decide",
                    }
                    async for snapshot in self._turn_graph.astream(initial, stream_mode="values"):
                        final_state.update(snapshot)
                except asyncio.CancelledError:
                    queue.put_nowait(
                        ReplyEndEvent(
                            session_id=self.state.session_id,
                            reply_id=self.state.reply_id,
                            finished_reason=ReplyFinishedReason.INTERRUPTED,
                        ),
                    )
                    raise
                except Exception:
                    queue.put_nowait(
                        ReplyEndEvent(
                            session_id=self.state.session_id,
                            reply_id=self.state.reply_id,
                            finished_reason=ReplyFinishedReason.ERROR,
                        ),
                    )
                    raise
                finally:
                    queue.put_nowait(_DONE)

            runner = asyncio.create_task(_run_graph())
            try:
                while True:
                    item = await queue.get()
                    if item is _DONE:
                        break
                    yield item
                await runner
                if yield_final_msg:
                    yield final_state.get("final_msg") or AssistantMsg(name=self.name, content="")
            except BaseException:
                if not runner.done():
                    runner.cancel()
                    with contextlib.suppress(BaseException):
                        await runner
                raise
            finally:
                _active_event_emit.reset(token)

        chain = _graph_stream
        for middleware in reversed(self._reply_middlewares):
            current_mw = middleware
            next_fn = chain

            async def _wrapped(
                _mw: Any = current_mw,
                _next: Any = next_fn,
                **kw: Any,
            ) -> AsyncGenerator[Any, None]:
                async def _merged_next(**call_kw: Any) -> AsyncGenerator[Any, None]:
                    async for sub in _next(**{**kw, **call_kw}):
                        yield sub

                async for event in _mw.on_reply(self, kw, _merged_next):
                    yield event

            chain = _wrapped

        async for event in chain(inputs=inputs):
            yield event

    async def reply(self, inputs: Any = None) -> Msg:
        final_msg: Msg | None = None
        async with contextlib.aclosing(self.reply_stream(inputs, yield_final_msg=True)) as stream:
            async for item in stream:
                if isinstance(item, Msg):
                    final_msg = item
        if final_msg is not None:
            return final_msg
        for msg in reversed(self.state.context):
            if msg.role == "assistant" and msg.name == self.name:
                return msg
        return AssistantMsg(name=self.name, content="")


Agent = LangGraphAgent
