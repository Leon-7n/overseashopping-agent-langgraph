# -*- coding: utf-8 -*-
"""LangGraph / LangChain 统一领域契约与基础类型。

集中承载 Globex Agent 系统的核心数据结构、LangChain 模型与工具桥接、
OpenAI 消息格式化、流式事件、权限与中间件协议：
- 消息与内容块：Msg / UserMsg / AssistantMsg / SystemMsg / TextBlock / ThinkingBlock / ToolCallBlock / ToolResultBlock
- 状态与配置：AgentState / TasksContext / TaskItem / ContextConfig / ReActConfig / PermissionContext
- 模型适配：OpenAICredential / ModelCard / OpenAIChatModel(BaseChatModel) / OpenAIChatFormatter / ChatResponse / ChatUsage
- 工具封装：FunctionTool / StructuredTool 双向桥 / Toolkit / TaskCreate / TaskUpdate / TaskList / TaskGet
- 事件与中间件：ReplyStartEvent / ReplyEndEvent / RequireUserConfirmEvent / UserConfirmResultEvent / TracingMiddleware / ReplyBudgetControlMiddleware
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import datetime as dt
import functools
import inspect
import json
import math
import re
import time
import types
import typing
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal, get_args, get_origin
from urllib.parse import urlsplit

import docstring_parser
import json_repair
import openai
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, create_model, field_validator


# ---- 异常与凭据配置 ----


class StructuredOutputError(RuntimeError):
    """结构化输出在多轮工具/自动策略回退后仍未通过 Schema 校验。"""


class OpenAICredential(BaseModel):
    model_config = ConfigDict(extra="allow")

    api_key: str = ""
    base_url: str | None = None


class ModelCard(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    label: str = ""
    status: str = "active"
    context_size: int = Field(gt=0)
    output_size: int = Field(gt=0)
    parameter_schema: dict[str, Any] = Field(default_factory=dict)
    parameters_overrides: dict[str, Any] = Field(default_factory=dict)


def _default_summary_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "task_overview": {"type": "string"},
            "current_state": {"type": "string"},
            "important_discoveries": {"type": "string"},
            "next_steps": {"type": "string"},
            "context_to_preserve": {"type": "string"},
        },
        "required": [
            "task_overview",
            "current_state",
            "important_discoveries",
            "next_steps",
            "context_to_preserve",
        ],
    }


class ContextConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    trigger_ratio: float = 0.75
    reserve_ratio: float = 0.15
    compression_prompt: str = (
        "请把此前的工作压缩为一份五字段中文摘要：\n"
        "task_overview / current_state / important_discoveries / next_steps / context_to_preserve。"
    )
    summary_template: str = (
        "# task_overview\n{task_overview}\n"
        "# current_state\n{current_state}\n"
        "# important_discoveries\n{important_discoveries}\n"
        "# next_steps\n{next_steps}\n"
        "# context_to_preserve\n{context_to_preserve}"
    )
    summary_schema: dict[str, Any] = Field(default_factory=_default_summary_schema)
    tool_result_limit: int = 20000
    compression_fallback_to_truncation: bool = False


class ReActConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    max_iters: int = 10


# ---- DictMixin 与用量/结束枚举 ----


class DictMixin:
    """为响应与用量模型提供向后兼容的字典式只读/写入访问。"""

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as err:
            raise KeyError(key) from err

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return getattr(self, key)
        except (AttributeError, KeyError):
            return default

    def keys(self) -> list[str]:
        fields = getattr(type(self), "model_fields", {})
        return list(fields.keys())

    def values(self) -> list[Any]:
        return [getattr(self, key) for key in self.keys()]

    def items(self) -> list[tuple[str, Any]]:
        return [(key, getattr(self, key)) for key in self.keys()]


class FinishedReason(StrEnum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    INTERRUPTED = "interrupted"
    ERROR = "error"


class ReplyFinishedReason(StrEnum):
    STOP = "stop"
    ERROR = "error"
    INTERRUPTED = "interrupted"
    EXCEED_MAX_ITERS = "exceed_max_iters"


class ToolCallState(StrEnum):
    ASKING = "asking"
    SUBMITTED = "submitted"
    ALLOWED = "allowed"
    DENIED = "denied"
    FINISHED = "finished"
    RUNNING = "running"
    INTERRUPTED = "interrupted"


class ToolResultState(StrEnum):
    SUCCESS = "success"
    ERROR = "error"
    DENIED = "denied"
    INTERRUPTED = "interrupted"
    RUNNING = "running"


class Usage(BaseModel, DictMixin):
    model_config = ConfigDict(extra="allow")

    input_tokens: int = 0
    output_tokens: int = 0
    time: float = 0.0
    cache_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatUsage(Usage):
    """ChatModel 单次上游调用消耗记录。"""


# ---- 消息与内容块 ----


class TextBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["text"] = "text"
    text: str = ""


class ThinkingBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["thinking"] = "thinking"
    thinking: str = ""
    signature: str | None = None


class ToolCallBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["tool_call"] = "tool_call"
    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:16]}")
    name: str = ""
    input: str | dict[str, Any] = "{}"
    state: ToolCallState = ToolCallState.SUBMITTED
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["tool_result"] = "tool_result"
    id: str = ""
    name: str = ""
    output: str | list[Any] = ""
    state: ToolResultState = ToolResultState.SUCCESS
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("output", mode="before")
    @classmethod
    def _coerce_output_blocks(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        coerced: list[Any] = []
        for item in value:
            if isinstance(item, dict):
                kind = item.get("type")
                if kind == "text":
                    coerced.append(TextBlock.model_validate(item))
                elif kind == "thinking":
                    coerced.append(ThinkingBlock.model_validate(item))
                elif kind == "tool_call":
                    coerced.append(ToolCallBlock.model_validate(item))
                elif kind == "tool_result":
                    coerced.append(ToolResultBlock.model_validate(item))
                elif kind == "data":
                    coerced.append(DataBlock.model_validate(item))
                else:
                    coerced.append(item)
            else:
                coerced.append(item)
        return coerced


class DataBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["data"] = "data"
    data: Any = None
    media_type: str | None = None
    url: str | None = None


ContentBlock = TextBlock | ThinkingBlock | ToolCallBlock | ToolResultBlock | DataBlock


def _coerce_blocks(content: Any) -> list[ContentBlock]:
    if content is None:
        return []
    if isinstance(content, str):
        return [TextBlock(text=content)]
    if isinstance(content, BaseModel) and not isinstance(content, Msg):
        return [content]  # type: ignore[list-item]
    if isinstance(content, list):
        blocks: list[ContentBlock] = []
        for item in content:
            if isinstance(item, str):
                blocks.append(TextBlock(text=item))
            elif isinstance(item, dict):
                kind = item.get("type")
                if kind == "thinking":
                    blocks.append(ThinkingBlock.model_validate(item))
                elif kind == "tool_call":
                    blocks.append(ToolCallBlock.model_validate(item))
                elif kind == "tool_result":
                    blocks.append(ToolResultBlock.model_validate(item))
                elif kind == "data":
                    blocks.append(DataBlock.model_validate(item))
                else:
                    blocks.append(TextBlock.model_validate(item))
            else:
                blocks.append(item)
        return blocks
    return [TextBlock(text=str(content))]


class Msg(BaseModel):
    """统一会话消息模型，兼容位置参数与关键字构造，并可与 LangChain BaseMessage 互转。"""

    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    name: str = ""
    role: Literal["system", "user", "assistant", "tool"] | str = "user"
    content: list[ContentBlock] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    usages: list[Usage] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat())

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args:
            # 支持 Msg(name, content, role="user") 位置调用写法
            if "name" not in kwargs and len(args) >= 1:
                kwargs["name"] = args[0]
            if "content" not in kwargs and len(args) >= 2:
                kwargs["content"] = args[1]
            if "role" not in kwargs and len(args) >= 3:
                kwargs["role"] = args[2]
        if "content" in kwargs:
            kwargs["content"] = _coerce_blocks(kwargs["content"])
        super().__init__(**kwargs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Msg):
            return NotImplemented
        return self.model_dump() == other.model_dump()

    def get_text_content(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextBlock))

    def get_content_blocks(self, block_type: str | None = None) -> list[ContentBlock]:
        if block_type is None:
            return list(self.content)
        return [block for block in self.content if getattr(block, "type", None) == block_type]

    def append_usage(self, usage: Usage) -> None:
        self.usages.append(usage)

    def to_langchain(self) -> BaseMessage:
        return msg_to_lc_message(self)

    @classmethod
    def from_langchain(cls, message: BaseMessage) -> "Msg":
        return lc_message_to_msg(message)


class UserMsg(Msg):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args:
            if "name" not in kwargs and len(args) >= 1:
                kwargs["name"] = args[0]
            if "content" not in kwargs and len(args) >= 2:
                kwargs["content"] = args[1]
        kwargs.setdefault("name", "user")
        kwargs["role"] = "user"
        super().__init__(**kwargs)


class AssistantMsg(Msg):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args:
            if "name" not in kwargs and len(args) >= 1:
                kwargs["name"] = args[0]
            if "content" not in kwargs and len(args) >= 2:
                kwargs["content"] = args[1]
        kwargs.setdefault("name", "assistant")
        kwargs["role"] = "assistant"
        super().__init__(**kwargs)


class SystemMsg(Msg):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args:
            if "name" not in kwargs and len(args) >= 1:
                kwargs["name"] = args[0]
            if "content" not in kwargs and len(args) >= 2:
                kwargs["content"] = args[1]
        kwargs.setdefault("name", "system")
        kwargs["role"] = "system"
        super().__init__(**kwargs)


def msg_to_lc_message(msg: Msg) -> BaseMessage:
    """将 Globex Msg 无损转换为 LangChain BaseMessage。"""
    text = msg.get_text_content()
    tool_calls = [
        {
            "id": block.id,
            "name": block.name,
            "args": json.loads(block.input) if isinstance(block.input, str) and block.input.strip().startswith("{") else (
                block.input if isinstance(block.input, dict) else {"raw": block.input}
            ),
        }
        for block in msg.content
        if isinstance(block, ToolCallBlock)
    ]
    tool_results = [block for block in msg.content if isinstance(block, ToolResultBlock)]
    if msg.role == "system":
        return SystemMessage(content=text, id=msg.id, name=msg.name or None)
    if tool_results:
        first = tool_results[0]
        output = (
            first.output
            if isinstance(first.output, str)
            else "".join(part.text for part in first.output if isinstance(part, TextBlock))
        )
        return ToolMessage(content=output, tool_call_id=first.id, name=first.name or None, id=msg.id)
    if msg.role == "assistant":
        return AIMessage(content=text, tool_calls=tool_calls, id=msg.id, name=msg.name or None)
    return HumanMessage(content=text, id=msg.id, name=msg.name or None)


def lc_message_to_msg(lc_msg: BaseMessage) -> Msg:
    """将 LangChain BaseMessage 还原为 Globex Msg。"""
    name = getattr(lc_msg, "name", None) or lc_msg.type
    text = lc_msg.content if isinstance(lc_msg.content, str) else json.dumps(lc_msg.content, ensure_ascii=False)
    if isinstance(lc_msg, SystemMessage):
        return SystemMsg(name=name or "system", content=text)
    if isinstance(lc_msg, ToolMessage):
        return Msg(
            name="tool",
            role="assistant",
            content=[ToolResultBlock(id=lc_msg.tool_call_id, name=name or "", output=text)],
        )
    if isinstance(lc_msg, AIMessage):
        blocks: list[ContentBlock] = []
        if text:
            blocks.append(TextBlock(text=text))
        for tc in getattr(lc_msg, "tool_calls", None) or []:
            blocks.append(
                ToolCallBlock(
                    id=tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    name=tc.get("name", ""),
                    input=json.dumps(tc.get("args", {}), ensure_ascii=False),
                ),
            )
        return AssistantMsg(name=name or "assistant", content=blocks)
    return UserMsg(name=name or "user", content=text)


# ---- ChatResponse 与 OpenAI 格式转换 ----


class ChatResponse(BaseModel, DictMixin):
    model_config = ConfigDict(extra="allow")

    content: list[ContentBlock] | dict[str, Any] = Field(default_factory=list)
    is_last: bool = True
    finished_reason: FinishedReason | str = FinishedReason.STOP
    usage: ChatUsage | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StructuredResponse(ChatResponse):
    """结构化输出专用响应，content 为校验后的字段字典。"""


def _render_tool_output(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            elif isinstance(item, TextBlock):
                parts.append(item.text)
            elif isinstance(item, BaseModel):
                parts.append(item.model_dump_json())
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    return str(output)


class OpenAIChatFormatter(BaseModel):
    """将 Globex Msg 列表严格序列化为 OpenAI Chat Completions 消息列表。"""

    model_config = ConfigDict(extra="allow")

    async def format(self, msgs: Sequence[Msg | dict[str, Any]]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for raw in msgs:
            if isinstance(raw, dict):
                formatted.append(copy.deepcopy(raw))
                continue
            if not isinstance(raw, Msg):
                formatted.append({"role": "user", "content": str(raw)})
                continue
            tool_results = [block for block in raw.content if isinstance(block, ToolResultBlock)]
            tool_calls = [block for block in raw.content if isinstance(block, ToolCallBlock)]
            text_blocks = [block for block in raw.content if isinstance(block, TextBlock)]

            # 同时包含 tool_calls 和 tool_results 的复合消息按 OpenAI 协议拆分前后顺序
            if tool_calls and tool_results:
                text = "".join(b.text for b in text_blocks)
                formatted.append(
                    {
                        "role": "assistant",
                        "content": text if text else None,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.input
                                    if isinstance(call.input, str)
                                    else json.dumps(call.input, ensure_ascii=False),
                                },
                            }
                            for call in tool_calls
                        ],
                    },
                )
                for result in tool_results:
                    formatted.append(
                        {
                            "role": "tool",
                            "tool_call_id": result.id,
                            "content": _render_tool_output(result.output),
                        },
                    )
                continue

            if tool_results:
                for result in tool_results:
                    formatted.append(
                        {
                            "role": "tool",
                            "tool_call_id": result.id,
                            "content": _render_tool_output(result.output),
                        },
                    )
                continue

            if tool_calls:
                text = "".join(b.text for b in text_blocks)
                formatted.append(
                    {
                        "role": "assistant",
                        "content": text if text else None,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.input
                                    if isinstance(call.input, str)
                                    else json.dumps(call.input, ensure_ascii=False),
                                },
                            }
                            for call in tool_calls
                        ],
                    },
                )
                continue

            if len(text_blocks) == 0:
                content_value: str | list[dict[str, Any]] = ""
            elif len(text_blocks) == 1:
                content_value = text_blocks[0].text
            else:
                content_value = [{"type": "text", "text": b.text} for b in text_blocks]
            formatted.append({"role": str(raw.role), "content": content_value})
        return formatted


# ---- ToolChoice / ToolChunk / FunctionTool / Toolkit ----


class ToolChoice(BaseModel):
    model_config = ConfigDict(extra="allow")

    mode: str = "auto"
    tools: list[str] | None = None


class ToolChunk(BaseModel):
    model_config = ConfigDict(extra="allow")

    content: list[ContentBlock] = Field(default_factory=list)
    state: ToolResultState = ToolResultState.SUCCESS
    is_last: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolMiddlewareBase:
    """工具调用洋葱中间件基类，统一异步生成器契约。"""

    async def on_tool_call(
        self,
        tool: "ToolBase",
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[ToolChunk, None]],
    ) -> AsyncGenerator[ToolChunk, None]:
        async for chunk in next_handler(**input_kwargs):
            yield chunk


def _annotation_to_json_schema(annotation: Any) -> dict[str, Any]:
    """将 Python 运行时类型注解映射为 OpenAI 兼容 JSON Schema。"""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "string"}
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return _annotation_to_json_schema(args[0])
    if origin is Literal:
        values = list(get_args(annotation))
        schema: dict[str, Any] = {"enum": values}
        if values and all(isinstance(v, str) for v in values):
            schema["type"] = "string"
        elif values and all(isinstance(v, bool) for v in values):
            schema["type"] = "boolean"
        elif values and all(isinstance(v, int) for v in values):
            schema["type"] = "integer"
        return schema
    if origin in (list, tuple, set, frozenset):
        args = get_args(annotation)
        item_schema = _annotation_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}
    if origin is typing.Union or origin is types.UnionType:
        args = list(get_args(annotation))
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _annotation_to_json_schema(non_none[0])
        if not non_none:
            return {"type": "null"}
        variants = [_annotation_to_json_schema(a) for a in non_none]
        if any(a is type(None) for a in args):
            variants.append({"type": "null"})
        return {"anyOf": variants}
    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        return annotation.model_json_schema()
    if inspect.isclass(annotation) and issubclass(annotation, StrEnum):
        return {"type": "string", "enum": [item.value for item in annotation]}
    mapping = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        dict: {"type": "object"},
        list: {"type": "array", "items": {"type": "string"}},
    }
    return dict(mapping.get(annotation, {"type": "string"}))


def _schema_from_callable(
    func: Callable[..., Any],
    input_schema: type[BaseModel] | dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    doc = docstring_parser.parse(inspect.getdoc(func) or "")
    description_parts = [p for p in (doc.short_description, doc.long_description) if p]
    description = "\n\n".join(description_parts).strip() or func.__name__
    if input_schema is not None:
        if inspect.isclass(input_schema) and issubclass(input_schema, BaseModel):
            return description, input_schema.model_json_schema()
        if isinstance(input_schema, dict):
            return description, copy.deepcopy(input_schema)

    param_docs = {param.arg_name: (param.description or "").strip() for param in doc.params}
    sig = inspect.signature(func)
    try:
        hints = typing.get_type_hints(func)
    except Exception:  # noqa: BLE001 —— 局部闭包的未解析前向引用回退到原始注解
        hints = dict(getattr(func, "__annotations__", {}))

    properties: dict[str, Any] = {}
    required: list[str] = []
    for param_name, param in sig.parameters.items():
        if param_name in {"self", "cls", "_agent_state"}:
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(param_name, param.annotation)
        prop_schema = _annotation_to_json_schema(annotation)
        if param_docs.get(param_name):
            prop_schema["description"] = param_docs[param_name]
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
        else:
            if param.default is not None and isinstance(param.default, (str, int, float, bool)):
                prop_schema["default"] = param.default
        properties[param_name] = prop_schema

    return description, {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def _coerce_tool_chunk(value: Any) -> ToolChunk:
    if isinstance(value, ToolChunk):
        return value
    if isinstance(value, str):
        return ToolChunk(content=[TextBlock(text=value)], state=ToolResultState.SUCCESS)
    if isinstance(value, (dict, list)):
        return ToolChunk(content=[TextBlock(text=json.dumps(value, ensure_ascii=False))], state=ToolResultState.SUCCESS)
    if isinstance(value, BaseModel):
        return ToolChunk(content=[TextBlock(text=value.model_dump_json())], state=ToolResultState.SUCCESS)
    return ToolChunk(content=[TextBlock(text=str(value))], state=ToolResultState.SUCCESS)


class ToolBase:
    """工具统一抽象基类，支持转化为 LangChain StructuredTool。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    is_read_only: bool = False
    is_concurrency_safe: bool = False
    is_state_injected: bool = False

    @property
    def json_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.input_schema),
            },
        }

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def as_langchain_tool(self) -> StructuredTool:
        raise NotImplementedError


class FunctionTool(ToolBase):
    """基于异步/同步函数的工具封装，保留 OpenAI schema、状态注入及洋葱中间件链。"""

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: type[BaseModel] | dict[str, Any] | None = None,
        is_read_only: bool = False,
        is_concurrency_safe: bool = False,
        middlewares: Sequence[ToolMiddlewareBase] | None = None,
    ) -> None:
        self.func = func
        self.name = name or func.__name__
        parsed_description, schema = _schema_from_callable(func, input_schema=input_schema)
        self.description = description or parsed_description
        self.input_schema = schema
        self._pydantic_schema = (
            input_schema if inspect.isclass(input_schema) and issubclass(input_schema, BaseModel) else None
        )
        self.is_read_only = is_read_only
        self.is_concurrency_safe = is_concurrency_safe
        sig = inspect.signature(func)
        self.is_state_injected = "_agent_state" in sig.parameters
        self._middlewares = list(middlewares or [])

    async def _invoke_raw(self, *args: Any, **kwargs: Any) -> AsyncGenerator[ToolChunk, None]:
        result = self.func(*args, **kwargs)
        if inspect.isasyncgen(result):
            async for item in result:
                yield _coerce_tool_chunk(item)
            return
        if inspect.isawaitable(result):
            resolved = await result
            yield _coerce_tool_chunk(resolved)
            return
        yield _coerce_tool_chunk(result)

    def _build_chain(self) -> Callable[..., AsyncGenerator[ToolChunk, None]]:
        handler = self._invoke_raw
        for middleware in reversed(self._middlewares):
            current_mw = middleware
            next_fn = handler

            async def wrapped(
                _mw: ToolMiddlewareBase = current_mw,
                _next: Callable[..., AsyncGenerator[ToolChunk, None]] = next_fn,
                **call_kwargs: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                async def _merged_next(**next_kwargs: Any) -> AsyncGenerator[ToolChunk, None]:
                    async for item in _next(**{**call_kwargs, **next_kwargs}):
                        yield item

                async for chunk in _mw.on_tool_call(self, call_kwargs, _merged_next):
                    yield chunk

            handler = wrapped
        return handler

    async def __call__(self, *args: Any, **kwargs: Any) -> ToolChunk | AsyncGenerator[ToolChunk, None]:
        if not self._middlewares:
            result = self.func(*args, **kwargs)
            if inspect.isasyncgen(result):
                return result
            if inspect.isawaitable(result):
                return _coerce_tool_chunk(await result)
            return _coerce_tool_chunk(result)

        # 带中间件时返还异步生成器，对齐洋葱流式拦截协议（参见 test_phase3 / test_harness_middleware）
        chain = self._build_chain()
        if args:
            sig = inspect.signature(self.func)
            bound = sig.bind_partial(*args, **kwargs)
            kwargs = dict(bound.arguments)
        return chain(**kwargs)

    def _build_args_schema(self) -> type[BaseModel]:
        """为未显式提供 Pydantic schema 的工具从函数签名构建参数模型，避免 **call_kwargs 污染字段名。"""
        if self._pydantic_schema is not None:
            return self._pydantic_schema
        sig = inspect.signature(self.func)
        try:
            hints = typing.get_type_hints(self.func)
        except Exception:  # noqa: BLE001
            hints = dict(getattr(self.func, "__annotations__", {}))
        doc = docstring_parser.parse(inspect.getdoc(self.func) or "")
        param_docs = {param.arg_name: (param.description or "").strip() for param in doc.params}
        fields: dict[str, Any] = {}
        for param_name, param in sig.parameters.items():
            if param_name in {"self", "cls", "_agent_state"}:
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            annotation = hints.get(param_name, param.annotation)
            if annotation is inspect.Parameter.empty:
                annotation = Any
            desc = param_docs.get(param_name)
            if param.default is inspect.Parameter.empty:
                fields[param_name] = (annotation, Field(description=desc)) if desc else (annotation, ...)
            else:
                fields[param_name] = (
                    (annotation, Field(default=param.default, description=desc))
                    if desc
                    else (annotation, param.default)
                )
        model_prefix = "".join(part.capitalize() for part in re.split(r"[^A-Za-z0-9]+", self.name) if part) or "Tool"
        return create_model(f"{model_prefix}Input", **fields)

    def as_langchain_tool(self) -> StructuredTool:
        async def _lc_runner(**call_kwargs: Any) -> str:
            res = await self(**call_kwargs)
            if hasattr(res, "__aiter__"):
                last_chunk: ToolChunk | None = None
                async for item in res:
                    last_chunk = item
                chunk = last_chunk or ToolChunk(content=[TextBlock(text="")])
            else:
                chunk = res  # type: ignore[assignment]
            return "".join(b.text for b in chunk.content if isinstance(b, TextBlock))

        return StructuredTool.from_function(
            coroutine=_lc_runner,
            name=self.name,
            description=self.description,
            args_schema=self._build_args_schema(),
        )


class _ToolkitEntry(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tool: ToolBase
    group: str = "default"


class Toolkit:
    """工具注册表，维护 OpenAI Schema 与 LangChain StructuredTool 映射。"""

    def __init__(self, tools: Sequence[ToolBase] | None = None) -> None:
        self.tools: dict[str, _ToolkitEntry] = {}
        for tool in tools or []:
            self.add_tool(tool)

    def add_tool(self, tool: ToolBase, group: str = "default") -> None:
        self.tools[tool.name] = _ToolkitEntry(tool=tool, group=group)

    def get_tool(self, name: str) -> ToolBase | None:
        entry = self.tools.get(name)
        return entry.tool if entry is not None else None

    async def remove_tool(self, name: str) -> None:
        self.tools.pop(name, None)

    async def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [entry.tool.json_schema for entry in self.tools.values()]

    def as_langchain_tools(self) -> list[StructuredTool]:
        return [entry.tool.as_langchain_tool() for entry in self.tools.values()]


# ---- 任务管理内置工具（状态挂在 AgentState.tasks_context） ----


class TaskItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    subject: str
    description: str = ""
    active_form: str = ""
    state: str = "pending"
    owner: str = ""
    blocked_by: list[str] = Field(default_factory=list)


class TasksContext(BaseModel):
    model_config = ConfigDict(extra="allow")

    tasks: list[TaskItem] = Field(default_factory=list)
    next_id: int = 1


def TaskCreate() -> FunctionTool:
    async def task_create(
        subject: str,
        description: str = "",
        active_form: str = "",
        _agent_state: Any = None,
    ) -> ToolChunk:
        """创建一条计划任务。

        Args:
            subject: 任务标题。
            description: 任务详情说明。
            active_form: 执行中的进展描述。
        """
        ctx: TasksContext = _agent_state.tasks_context
        task_id = str(ctx.next_id)
        ctx.next_id += 1
        item = TaskItem(
            id=task_id,
            subject=subject,
            description=description,
            active_form=active_form,
            state="pending",
        )
        ctx.tasks.append(item)
        return ToolChunk(
            content=[TextBlock(text=json.dumps(item.model_dump(), ensure_ascii=False))],
            state=ToolResultState.SUCCESS,
        )

    task_create.__name__ = "TaskCreate"
    return FunctionTool(task_create, name="TaskCreate")


def TaskUpdate() -> FunctionTool:
    async def task_update(
        task_id: str,
        state: str | None = None,
        subject: str | None = None,
        description: str | None = None,
        active_form: str | None = None,
        _agent_state: Any = None,
    ) -> ToolChunk:
        """更新指定计划任务的状态或描述。

        Args:
            task_id: 任务 ID。
            state: 新状态，如 pending / in_progress / completed / cancelled。
            subject: 更新后的标题。
            description: 更新后的描述。
            active_form: 更新后的进行中说明。
        """
        ctx: TasksContext = _agent_state.tasks_context
        target = next((t for t in ctx.tasks if t.id == str(task_id)), None)
        if target is None:
            return ToolChunk(
                content=[TextBlock(text=f"[error] 任务 {task_id} 不存在")],
                state=ToolResultState.ERROR,
            )
        if state is not None:
            target.state = state
        if subject is not None:
            target.subject = subject
        if description is not None:
            target.description = description
        if active_form is not None:
            target.active_form = active_form
        return ToolChunk(
            content=[TextBlock(text=json.dumps(target.model_dump(), ensure_ascii=False))],
            state=ToolResultState.SUCCESS,
        )

    task_update.__name__ = "TaskUpdate"
    return FunctionTool(task_update, name="TaskUpdate")


def TaskList() -> FunctionTool:
    async def task_list(_agent_state: Any = None) -> ToolChunk:
        """列出当前会话中的全部计划任务。"""
        ctx: TasksContext = _agent_state.tasks_context
        return ToolChunk(
            content=[TextBlock(text=json.dumps([t.model_dump() for t in ctx.tasks], ensure_ascii=False))],
            state=ToolResultState.SUCCESS,
        )

    task_list.__name__ = "TaskList"
    return FunctionTool(task_list, name="TaskList", is_read_only=True)


def TaskGet() -> FunctionTool:
    async def task_get(task_id: str, _agent_state: Any = None) -> ToolChunk:
        """读取指定计划任务的完整详情。

        Args:
            task_id: 任务 ID。
        """
        ctx: TasksContext = _agent_state.tasks_context
        target = next((t for t in ctx.tasks if t.id == str(task_id)), None)
        if target is None:
            return ToolChunk(
                content=[TextBlock(text=f"[error] 任务 {task_id} 不存在")],
                state=ToolResultState.ERROR,
            )
        return ToolChunk(
            content=[TextBlock(text=json.dumps(target.model_dump(), ensure_ascii=False))],
            state=ToolResultState.SUCCESS,
        )

    task_get.__name__ = "TaskGet"
    return FunctionTool(task_get, name="TaskGet", is_read_only=True)


# ---- 权限与持久化 AgentState ----


class PermissionBehavior(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


class PermissionRule(BaseModel):
    model_config = ConfigDict(extra="allow")

    tool_name: str
    rule_content: str | None = None
    behavior: PermissionBehavior = PermissionBehavior.ALLOW
    source: str = "user"


class PermissionDecision(BaseModel):
    model_config = ConfigDict(extra="allow")

    behavior: PermissionBehavior
    message: str = ""
    bypass_immune: bool = False


class PermissionContext(BaseModel):
    model_config = ConfigDict(extra="allow")

    enforce_allowlist: bool = False
    allow_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    deny_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    mode: str = "default"


class AgentState(BaseModel):
    """可序列化、可用于 LangGraph 状态检查点的会话级状态对象。"""

    model_config = ConfigDict(extra="allow")

    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    reply_id: str = ""
    context: list[Msg] = Field(default_factory=list)
    summary: str = ""
    tasks_context: TasksContext = Field(default_factory=TasksContext)
    permission_context: PermissionContext = Field(default_factory=PermissionContext)
    middle_context: dict[str, Any] = Field(default_factory=dict)

    def append_context(
        self,
        name: str,
        content: Any,
        *,
        role: str = "assistant",
        metadata: dict[str, Any] | None = None,
    ) -> Msg:
        msg = Msg(name=name, role=role, content=content, metadata=metadata or {})
        self.context.append(msg)
        return msg

    def get_awaiting_tool_calls(self, agent_name: str | None = None) -> list[ToolCallBlock]:
        finished_ids = {
            block.id
            for msg in self.context
            for block in msg.content
            if isinstance(block, ToolResultBlock)
        }
        filter_name = None if agent_name in (None, "", "tool") else agent_name
        awaiting: list[ToolCallBlock] = []
        for msg in self.context:
            if filter_name is not None and msg.name != filter_name:
                continue
            for block in msg.content:
                if (
                    isinstance(block, ToolCallBlock)
                    and block.state == ToolCallState.ASKING
                    and block.id not in finished_ids
                ):
                    awaiting.append(block)
        return awaiting

    def has_awaiting_tool_calls(self, agent_name: str | None = None) -> bool:
        return bool(self.get_awaiting_tool_calls(agent_name))


# ---- 流式事件 ----


class AgentEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str


class ReplyStartEvent(AgentEvent):
    type: str = "REPLY_START"
    session_id: str = ""
    reply_id: str = ""
    name: str = ""


class ReplyEndEvent(AgentEvent):
    type: str = "REPLY_END"
    session_id: str = ""
    reply_id: str = ""
    finished_reason: ReplyFinishedReason | str = ReplyFinishedReason.STOP


class TextBlockStartEvent(AgentEvent):
    type: str = "TEXT_BLOCK_START"
    reply_id: str = ""
    block_id: str = ""


class TextBlockDeltaEvent(AgentEvent):
    type: str = "TEXT_BLOCK_DELTA"
    reply_id: str = ""
    block_id: str = ""
    delta: str = ""


class TextBlockEndEvent(AgentEvent):
    type: str = "TEXT_BLOCK_END"
    reply_id: str = ""
    block_id: str = ""


class ThinkingBlockStartEvent(AgentEvent):
    type: str = "THINKING_BLOCK_START"
    reply_id: str = ""
    block_id: str = ""


class ThinkingBlockDeltaEvent(AgentEvent):
    type: str = "THINKING_BLOCK_DELTA"
    reply_id: str = ""
    block_id: str = ""
    delta: str = ""


class ThinkingBlockEndEvent(AgentEvent):
    type: str = "THINKING_BLOCK_END"
    reply_id: str = ""
    block_id: str = ""


class ToolCallStartEvent(AgentEvent):
    type: str = "TOOL_CALL_START"
    tool_call_id: str = ""
    tool_call_name: str = ""


class ToolCallDeltaEvent(AgentEvent):
    type: str = "TOOL_CALL_DELTA"
    tool_call_id: str = ""
    delta: str = ""


class ToolCallEndEvent(AgentEvent):
    type: str = "TOOL_CALL_END"
    tool_call_id: str = ""


class ToolResultStartEvent(AgentEvent):
    type: str = "TOOL_RESULT_START"
    tool_call_id: str = ""
    tool_call_name: str = ""


class ToolResultTextDeltaEvent(AgentEvent):
    type: str = "TOOL_RESULT_TEXT_DELTA"
    tool_call_id: str = ""
    delta: str = ""


class ToolResultDataDeltaEvent(AgentEvent):
    type: str = "TOOL_RESULT_DATA_DELTA"
    tool_call_id: str = ""
    media_type: str | None = None
    url: str | None = None


class ToolResultEndEvent(AgentEvent):
    type: str = "TOOL_RESULT_END"
    tool_call_id: str = ""
    tool_call_name: str = ""
    output: Any = None
    state: ToolResultState | str = ToolResultState.SUCCESS


class ConfirmResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    confirmed: bool
    tool_call: ToolCallBlock
    rules: Any = None


class RequireUserConfirmEvent(AgentEvent):
    type: str = "REQUIRE_USER_CONFIRM"
    reply_id: str = ""
    tool_calls: list[ToolCallBlock] = Field(default_factory=list)


class UserConfirmResultEvent(AgentEvent):
    type: str = "USER_CONFIRM_RESULT"
    reply_id: str = ""
    confirm_results: list[ConfirmResult] = Field(default_factory=list)


class RequireExternalExecutionEvent(AgentEvent):
    type: str = "REQUIRE_EXTERNAL_EXECUTION"
    reply_id: str = ""
    tool_calls: list[ToolCallBlock] = Field(default_factory=list)


# ---- Agent 中间件与可观测 / 预算控制 ----


class MiddlewareBase:
    """LangGraph Agent 节点外围洋葱式中间件基类。"""

    async def on_reply(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        async for event in next_handler(**input_kwargs):
            yield event

    async def on_system_prompt(self, agent: Any, current_prompt: str) -> str:
        return current_prompt

    async def on_model_call(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Any],
    ) -> Any:
        return await next_handler(**input_kwargs)

    async def on_reasoning(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        async for event in next_handler(**input_kwargs):
            yield event

    async def on_acting(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        async for event in next_handler(**input_kwargs):
            yield event

    async def on_check_permission(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Any],
    ) -> PermissionDecision:
        return await next_handler(**input_kwargs)

    async def on_compress_context(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Any],
    ) -> Any:
        return await next_handler(**input_kwargs)


def _otel_enabled() -> bool:
    return hasattr(trace.get_tracer_provider(), "add_span_processor")


def _extract_usage_int(usage: Any, key: str) -> int | None:
    if usage is None:
        return None
    try:
        val = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
    except (AttributeError, KeyError):
        return None
    return val if type(val) is int and val >= 0 else None


def _apply_model_usage_attrs(span: Any, response: Any) -> None:
    usage = getattr(response, "usage", None) if not isinstance(response, dict) else response.get("usage")
    if usage is None:
        return
    in_tok = _extract_usage_int(usage, "input_tokens")
    out_tok = _extract_usage_int(usage, "output_tokens")
    cache_in = _extract_usage_int(usage, "cache_input_tokens")
    cache_write = _extract_usage_int(usage, "cache_creation_input_tokens")
    if in_tok is not None:
        span.set_attribute("gen_ai.usage.input_tokens", in_tok)
    if out_tok is not None:
        span.set_attribute("gen_ai.usage.output_tokens", out_tok)
    if cache_in is not None:
        span.set_attribute("langgraph.usage.cache_input_tokens", cache_in)
    if cache_write is not None:
        span.set_attribute("langgraph.usage.cache_creation_input_tokens", cache_write)


class TracingMiddleware(MiddlewareBase):
    """基于 OpenTelemetry 生成合规 GenAI Span，并在每次 yield 前安全 detach context。"""

    async def on_reply(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        if not _otel_enabled():
            async for event in next_handler(**input_kwargs):
                yield event
            return
        tracer = trace.get_tracer(__name__)
        state = getattr(agent, "state", None)
        reply_id = getattr(state, "reply_id", "") or ""
        span = tracer.start_span(
            f"invoke_agent {agent.name}",
            kind=SpanKind.INTERNAL,
            attributes={
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": str(agent.name),
                "langgraph.agent.reply_id": str(reply_id),
            },
        )
        span_ctx = trace.set_span_in_context(span)
        gen = next_handler(**input_kwargs)
        try:
            while True:
                token = otel_context.attach(span_ctx)
                try:
                    event = await anext(gen)
                except StopAsyncIteration:
                    break
                finally:
                    otel_context.detach(token)
                yield event
        except asyncio.CancelledError as err:
            span.set_attribute("error.type", "CancelledError")
            span.set_attribute("globex.cancelled", True)
            span.set_status(Status(StatusCode.ERROR))
            raise
        except BaseException as err:
            span.set_attribute("error.type", type(err).__name__)
            span.set_status(Status(StatusCode.ERROR))
            raise
        finally:
            with contextlib.suppress(Exception):
                await gen.aclose()
            span.end()

    async def on_model_call(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Any],
    ) -> Any:
        if not _otel_enabled():
            return await next_handler(**input_kwargs)
        tracer = trace.get_tracer(__name__)
        model = input_kwargs.get("current_model") or getattr(agent, "model", None)
        model_name = getattr(model, "model", "") or "unknown"
        span = tracer.start_span(
            f"chat {model_name}",
            kind=SpanKind.CLIENT,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": str(model_name),
            },
        )
        span_ctx = trace.set_span_in_context(span)
        token = otel_context.attach(span_ctx)
        try:
            response = await next_handler(**input_kwargs)
        except BaseException as err:
            span.set_attribute("error.type", type(err).__name__)
            span.set_status(Status(StatusCode.ERROR))
            otel_context.detach(token)
            span.end()
            raise
        otel_context.detach(token)

        if not isinstance(response, AsyncIterable):
            _apply_model_usage_attrs(span, response)
            span.end()
            return response

        async def _traced_stream() -> AsyncGenerator[Any, None]:
            last = None
            try:
                while True:
                    inner_token = otel_context.attach(span_ctx)
                    try:
                        chunk = await anext(response)
                    except StopAsyncIteration:
                        break
                    finally:
                        otel_context.detach(inner_token)
                    last = chunk
                    yield chunk
                if last is not None:
                    _apply_model_usage_attrs(span, last)
            except BaseException as err:
                span.set_attribute("error.type", type(err).__name__)
                span.set_status(Status(StatusCode.ERROR))
                raise
            finally:
                if hasattr(response, "aclose"):
                    with contextlib.suppress(Exception):
                        await response.aclose()
                span.end()

        return _traced_stream()

    async def on_acting(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        if not _otel_enabled():
            async for item in next_handler(**input_kwargs):
                yield item
            return
        tracer = trace.get_tracer(__name__)
        call = input_kwargs["tool_call"]
        span = tracer.start_span(
            f"execute_tool {call.name}",
            kind=SpanKind.INTERNAL,
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": str(call.name),
                "gen_ai.tool.call.id": str(call.id),
            },
        )
        span_ctx = trace.set_span_in_context(span)
        gen = next_handler(**input_kwargs)
        try:
            while True:
                token = otel_context.attach(span_ctx)
                try:
                    item = await anext(gen)
                except StopAsyncIteration:
                    break
                finally:
                    otel_context.detach(token)
                yield item
        except BaseException as err:
            span.set_attribute("error.type", type(err).__name__)
            span.set_status(Status(StatusCode.ERROR))
            raise
        finally:
            with contextlib.suppress(Exception):
                await gen.aclose()
            span.end()


class ReplyBudgetControlMiddleware(MiddlewareBase):
    """单轮回复内的 Token 上限护栏；达到预算时注入收尾提示词。"""

    def __init__(self, *, token_budget: int, hint_message: str) -> None:
        self.token_budget = token_budget
        self.hint_message = hint_message

    def _bucket(self, agent: Any) -> dict[str, Any]:
        middle = getattr(getattr(agent, "state", None), "middle_context", None)
        if not isinstance(middle, dict):
            return {"used": 0, "hinted": False}
        return middle.setdefault("_reply_budget", {"used": 0, "hinted": False})

    async def on_reply(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        middle = getattr(getattr(agent, "state", None), "middle_context", None)
        if isinstance(middle, dict):
            middle["_reply_budget"] = {"used": 0, "hinted": False}
        async for event in next_handler(**input_kwargs):
            yield event

    async def on_model_call(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Any],
    ) -> Any:
        bucket = self._bucket(agent)
        if self.token_budget > 0 and bucket["used"] >= self.token_budget:
            if not bucket["hinted"]:
                bucket["hinted"] = True
                messages = list(input_kwargs.get("messages") or [])
                messages.append(UserMsg(name="budget_notice", content=self.hint_message))
                input_kwargs = {**input_kwargs, "messages": messages}
            input_kwargs = {**input_kwargs, "tool_choice": ToolChoice(mode="none")}
        response = await next_handler(**input_kwargs)
        if not isinstance(response, AsyncIterable):
            usage = getattr(response, "usage", None)
            in_tok = _extract_usage_int(usage, "input_tokens") or 0
            out_tok = _extract_usage_int(usage, "output_tokens") or 0
            bucket["used"] += in_tok + out_tok
            return response

        async def _counting_stream() -> AsyncGenerator[Any, None]:
            last = None
            try:
                async for chunk in response:
                    last = chunk
                    yield chunk
                if last is not None:
                    usage = getattr(last, "usage", None)
                    in_tok = _extract_usage_int(usage, "input_tokens") or 0
                    out_tok = _extract_usage_int(usage, "output_tokens") or 0
                    bucket["used"] += in_tok + out_tok
            finally:
                if hasattr(response, "aclose"):
                    with contextlib.suppress(Exception):
                        await response.aclose()

        return _counting_stream()


# ---- OpenAIChatModel（基于 LangChain BaseChatModel + AsyncOpenAI） ----


def _extract_json_payload(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None
    fenced = re.sub(r"^```(?:json)?\s*([\s\S]*?)\s*```$", r"\1", text).strip()
    for candidate in (text, fenced):
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                return loaded
        except ValueError:
            pass
    repaired = json_repair.loads(fenced)
    return repaired if isinstance(repaired, dict) else None


def _collect_tool_call_reasoning(messages: Sequence[Msg | dict[str, Any]]) -> dict[str, str]:
    """从原始消息按 tool_call.id 提取关联推理文本，供 DeepSeek 请求回传。"""
    mapping: dict[str, str] = {}
    for raw in messages:
        if isinstance(raw, Msg):
            calls = [block for block in raw.content if isinstance(block, ToolCallBlock)]
            if not calls:
                continue
            reasoning = "".join(block.thinking for block in raw.content if isinstance(block, ThinkingBlock))
            for call in calls:
                if call.id:
                    mapping[call.id] = reasoning
        elif isinstance(raw, dict):
            calls = raw.get("tool_calls") or []
            reasoning = raw.get("reasoning_content")
            if calls and isinstance(reasoning, str):
                for call in calls:
                    if isinstance(call, dict) and call.get("id"):
                        mapping[str(call["id"])] = reasoning
    return mapping


def _attach_deepseek_reasoning_content(
    formatted_messages: Sequence[dict[str, Any]],
    reasoning_by_call_id: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """为 DeepSeek 工具调用消息补齐 assistant.reasoning_content，仅复制受影响项以保护调用方状态。"""
    lookup = reasoning_by_call_id or {}
    patched: list[dict[str, Any]] = []
    for msg in formatted_messages:
        tool_calls = msg.get("tool_calls")
        if msg.get("role") == "assistant" and tool_calls and "reasoning_content" not in msg:
            reasoning = ""
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    if isinstance(call, dict):
                        cid = call.get("id")
                        if isinstance(cid, str) and lookup.get(cid):
                            reasoning = lookup[cid]
                            break
            copied = dict(msg)
            copied["reasoning_content"] = reasoning
            patched.append(copied)
        else:
            patched.append(msg)
    return patched


class OpenAIChatModel(BaseChatModel):
    """继承 LangChain BaseChatModel 并原生支持 Globex 流式/结构化/工具协议。"""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True, protected_namespaces=())

    class Parameters(BaseModel):
        model_config = ConfigDict(extra="allow")

        max_tokens: int | None = None
        max_completion_tokens: int | None = None
        temperature: float | None = None
        top_p: float | None = None
        reasoning_effort: str | None = None
        thinking_enable: bool | None = None
        stop: list[str] | str | None = None
        seed: int | None = None

    model: str = ""
    context_size: int = 128000
    max_retries: int = 0
    credential: OpenAICredential | None = None
    parameters: Parameters = Field(default_factory=Parameters)
    extra_body: dict[str, Any] | None = None
    formatter: OpenAIChatFormatter = Field(default_factory=OpenAIChatFormatter)
    client: Any = None
    _stream_flag: bool = PrivateAttr(default=True)

    def __init__(
        self,
        *,
        model: str,
        credential: OpenAICredential | None = None,
        stream: bool = True,
        context_size: int = 128000,
        max_retries: int = 0,
        client_kwargs: dict[str, Any] | None = None,
        parameters: Parameters | None = None,
        extra_body: dict[str, Any] | None = None,
        formatter: OpenAIChatFormatter | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_cred = credential or OpenAICredential(api_key=api_key or "", base_url=base_url)
        client_opts = dict(client_kwargs or {})
        client_opts.setdefault("max_retries", max_retries)
        resolved_base = (resolved_cred.base_url or "").strip() or None
        async_client = openai.AsyncOpenAI(
            api_key=resolved_cred.api_key or "sk-empty",
            base_url=resolved_base,
            **client_opts,
        )
        super().__init__(
            model=model,
            context_size=context_size,
            max_retries=max_retries,
            credential=resolved_cred,
            parameters=parameters or self.Parameters(),
            extra_body=copy.deepcopy(extra_body) if extra_body is not None else None,
            formatter=formatter or OpenAIChatFormatter(),
            client=async_client,
        )
        object.__setattr__(self, "stream", stream)
        for key, value in kwargs.items():
            object.__setattr__(self, key, value)

    def __copy__(self) -> "OpenAIChatModel":
        copied = super().__copy__()
        # 复制可读参数对象，保留同一 AsyncOpenAI 客户端与外部限流引用
        object.__setattr__(copied, "parameters", self.parameters.model_copy(deep=True))
        if self.extra_body is not None:
            object.__setattr__(copied, "extra_body", copy.deepcopy(self.extra_body))
        for key, val in (self.__dict__ or {}).items():
            if key not in {"parameters", "extra_body"}:
                object.__setattr__(copied, key, val)
        return copied

    @property
    def _llm_type(self) -> str:
        return "globex_openai_chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("请通过异步接口调用 OpenAIChatModel")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        converted = [lc_message_to_msg(m) for m in messages]
        res = await self(converted, **kwargs)
        if isinstance(res, AsyncIterable):
            final: ChatResponse | None = None
            async for chunk in res:
                final = chunk
            res = final or ChatResponse(content=[TextBlock(text="")], is_last=True)
        text = "".join(b.text for b in res.content if isinstance(b, TextBlock)) if isinstance(res.content, list) else str(res.content)
        tool_calls = [
            {
                "id": b.id,
                "name": b.name,
                "args": json.loads(b.input) if isinstance(b.input, str) and b.input.strip().startswith("{") else {},
            }
            for b in (res.content if isinstance(res.content, list) else [])
            if isinstance(b, ToolCallBlock)
        ]
        ai_msg = AIMessage(content=text, tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def _format_tools(
        self,
        tools: Sequence[dict[str, Any]] | None,
        tool_choice: ToolChoice | None = None,
    ) -> tuple[list[dict[str, Any]], str | dict[str, Any] | None]:
        formatted = copy.deepcopy(list(tools or []))
        if tool_choice is None:
            return formatted, None
        mode = tool_choice.mode
        if mode in {"auto", "none", "required"}:
            if tool_choice.tools is not None:
                allowed = set(tool_choice.tools)
                formatted = [
                    tool
                    for tool in formatted
                    if tool.get("function", {}).get("name") in allowed
                ]
            return formatted, mode
        return formatted, {"type": "function", "function": {"name": mode}}

    def _is_deepseek_request(self, model_name: str) -> bool:
        base_url = (self.credential.base_url or "") if self.credential else ""
        host = (urlsplit(base_url).hostname or "").lower()
        model = (model_name or "").lower()
        # 阿里云百炼等代理网关使用 enable_thinking，避免向其下发 DeepSeek 原生 thinking 对象。
        return "deepseek" in host or ("deepseek" in model and "dashscope" not in host)

    def _build_request_kwargs(
        self,
        model_name: str,
        formatted_messages: list[dict[str, Any]],
        formatted_tools: list[dict[str, Any]],
        formatted_tool_choice: str | dict[str, Any] | None,
        *,
        reasoning_by_call_id: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "model": model_name,
            "messages": formatted_messages,
            "stream": bool(self.stream),
        }
        if self.stream:
            req["stream_options"] = {"include_usage": True}

        params = self.parameters
        if params.max_completion_tokens is not None:
            req["max_completion_tokens"] = params.max_completion_tokens
        elif params.max_tokens is not None:
            req["max_completion_tokens"] = params.max_tokens
        if params.temperature is not None:
            req["temperature"] = params.temperature
        if params.top_p is not None:
            req["top_p"] = params.top_p
        if params.stop is not None:
            req["stop"] = params.stop
        if params.seed is not None:
            req["seed"] = params.seed
        # thinking_enable 仅为是否输出 reasoning_effort 的内部布尔开关，绝不序列化进 JSON
        if params.reasoning_effort is not None and params.thinking_enable is not False:
            req["reasoning_effort"] = params.reasoning_effort

        if formatted_tools:
            req["tools"] = formatted_tools
        if formatted_tool_choice is not None:
            req["tool_choice"] = formatted_tool_choice

        caller_extra = kwargs.get("extra_body") if isinstance(kwargs.get("extra_body"), dict) else {}
        for key, value in kwargs.items():
            if key == "extra_body":
                continue
            if value is not None:
                if key == "max_completion_tokens":
                    req.pop("max_tokens", None)
                elif key == "max_tokens":
                    req.pop("max_completion_tokens", None)
                req[key] = value
        is_deepseek = self._is_deepseek_request(model_name)
        if is_deepseek:
            # DeepSeek 在思考激活的多步工具往返中要求 assistant.tool_calls 携带 reasoning_content；
            # 强制 tool_choice 关闭思考后产生的无推理工具调用需补齐空字符串，同时保留真实思考轨迹。
            req["messages"] = _attach_deepseek_reasoning_content(
                req["messages"],
                reasoning_by_call_id=reasoning_by_call_id,
            )
        extra_body: dict[str, Any] = copy.deepcopy(self.extra_body) if self.extra_body else {}
        if caller_extra:
            extra_body.update(copy.deepcopy(caller_extra))
        if (
            isinstance(req.get("tool_choice"), dict)
            and is_deepseek
            and "thinking" not in caller_extra
        ):
            # DeepSeek 在思考模式下拒绝具体函数 tool_choice（HTTP 400）；仅本次请求局部禁用 thinking，
            # 不改共享配置，也不影响普通对话或非 DeepSeek 网关。
            extra_body["thinking"] = {"type": "disabled"}
        if extra_body:
            req["extra_body"] = extra_body
        return req

    def _parse_completion_response(
        self,
        start_datetime: float,
        response: Any,
        audio_format: str = "wav",
    ) -> ChatResponse:
        del audio_format
        elapsed = max(0.0, time.monotonic() - start_datetime)
        choices = getattr(response, "choices", None) or []
        blocks: list[ContentBlock] = []
        raw_reason: str | None = None
        if choices:
            choice = choices[0]
            raw_reason = getattr(choice, "finish_reason", None)
            message = getattr(choice, "message", None)
            if message is not None:
                reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
                if reasoning:
                    blocks.append(ThinkingBlock(thinking=str(reasoning)))
                content = getattr(message, "content", None)
                if content:
                    blocks.append(TextBlock(text=str(content)))
                for tc in getattr(message, "tool_calls", None) or []:
                    fn = getattr(tc, "function", None)
                    blocks.append(
                        ToolCallBlock(
                            id=getattr(tc, "id", None) or f"call_{uuid.uuid4().hex[:12]}",
                            name=getattr(fn, "name", "") or "",
                            input=getattr(fn, "arguments", "") or "",
                        ),
                    )
        usage_obj = getattr(response, "usage", None)
        usage: ChatUsage | None = None
        if usage_obj is not None:
            in_tok = getattr(usage_obj, "prompt_tokens", None)
            out_tok = getattr(usage_obj, "completion_tokens", None)
            usage = ChatUsage(
                input_tokens=in_tok if type(in_tok) is int else 0,
                output_tokens=out_tok if type(out_tok) is int else 0,
                time=elapsed,
            )
        reason_map = {
            "stop": FinishedReason.STOP,
            "tool_calls": FinishedReason.TOOL_CALLS,
            "length": FinishedReason.LENGTH,
        }
        return ChatResponse(
            content=blocks,
            is_last=True,
            finished_reason=reason_map.get(str(raw_reason), FinishedReason.STOP),
            usage=usage,
        )

    def _parse_stream_response(
        self,
        start_datetime: float,
        response: Any,
    ) -> AsyncGenerator[ChatResponse, None]:
        """同步方法返回未启动异步生成器，保障调用方读首块前不会拉取底层 SSE 流。"""

        async def _stream_generator() -> AsyncGenerator[ChatResponse, None]:
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_acc: dict[int, dict[str, str]] = {}
            raw_reason: str | None = None
            usage: ChatUsage | None = None
            try:
                async for chunk in response:
                    elapsed = max(0.0, time.monotonic() - start_datetime)
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        in_tok = getattr(chunk_usage, "prompt_tokens", None)
                        out_tok = getattr(chunk_usage, "completion_tokens", None)
                        usage = ChatUsage(
                            input_tokens=in_tok if type(in_tok) is int else 0,
                            output_tokens=out_tok if type(out_tok) is int else 0,
                            time=elapsed,
                        )
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if getattr(choice, "finish_reason", None) is not None:
                        raw_reason = str(choice.finish_reason)
                    delta = getattr(choice, "delta", None)
                    if delta is None:
                        continue
                    delta_blocks: list[ContentBlock] = []
                    r_delta = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    if r_delta:
                        reasoning_parts.append(str(r_delta))
                        delta_blocks.append(ThinkingBlock(thinking=str(r_delta)))
                    t_delta = getattr(delta, "content", None)
                    if t_delta:
                        text_parts.append(str(t_delta))
                        delta_blocks.append(TextBlock(text=str(t_delta)))
                    for tc in getattr(delta, "tool_calls", None) or []:
                        idx = getattr(tc, "index", 0) or 0
                        entry = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if getattr(tc, "id", None):
                            entry["id"] = str(tc.id)
                        fn = getattr(tc, "function", None)
                        if fn is not None:
                            if getattr(fn, "name", None):
                                entry["name"] += str(fn.name)
                            if getattr(fn, "arguments", None):
                                entry["arguments"] += str(fn.arguments)
                    if delta_blocks:
                        yield ChatResponse(content=delta_blocks, is_last=False)

                final_blocks: list[ContentBlock] = []
                if reasoning_parts:
                    final_blocks.append(ThinkingBlock(thinking="".join(reasoning_parts)))
                if text_parts:
                    final_blocks.append(TextBlock(text="".join(text_parts)))
                for idx in sorted(tool_acc):
                    entry = tool_acc[idx]
                    final_blocks.append(
                        ToolCallBlock(
                            id=entry["id"] or f"call_{uuid.uuid4().hex[:12]}",
                            name=entry["name"],
                            input=entry["arguments"],
                        ),
                    )
                reason_map = {
                    "stop": FinishedReason.STOP,
                    "tool_calls": FinishedReason.TOOL_CALLS,
                    "length": FinishedReason.LENGTH,
                }
                yield ChatResponse(
                    content=final_blocks,
                    is_last=True,
                    finished_reason=reason_map.get(str(raw_reason), FinishedReason.STOP),
                    usage=usage,
                )
            finally:
                close_fn = getattr(response, "aclose", None) or getattr(response, "close", None)
                if close_fn is not None:
                    with contextlib.suppress(Exception):
                        closed = close_fn()
                        if inspect.isawaitable(closed):
                            await closed

        return _stream_generator()

    async def _call_api(
        self,
        model_name: str,
        messages: Sequence[Msg | dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        formatted_messages = await self.formatter.format(messages)
        formatted_tools, formatted_tool_choice = self._format_tools(tools, tool_choice)
        reasoning_by_call_id = (
            _collect_tool_call_reasoning(messages) if self._is_deepseek_request(model_name) else None
        )
        request_kwargs = self._build_request_kwargs(
            model_name,
            formatted_messages,
            formatted_tools,
            formatted_tool_choice,
            reasoning_by_call_id=reasoning_by_call_id,
            **kwargs,
        )
        start_time = time.monotonic()
        response = await self.client.chat.completions.create(**request_kwargs)
        if self.stream:
            return self._parse_stream_response(start_time, response)
        return self._parse_completion_response(start_time, response)

    async def __call__(
        self,
        messages: Sequence[Msg | dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        return await self._call_api(
            self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )

    async def count_tokens(
        self,
        messages: Sequence[Msg | dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        formatted = await self.formatter.format(messages)
        formatted_tools, _ = self._format_tools(tools, None)
        payload = json.dumps({"messages": formatted, "tools": formatted_tools}, ensure_ascii=False)
        return max(1, math.ceil(len(payload.encode("utf-8")) / 3))

    async def _call_api_with_structured_output(
        self,
        model_name: str,
        messages: Sequence[Msg | dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        tool_choice: ToolChoice,
        **kwargs: Any,
    ) -> ChatResponse | None:
        raw_resp = await self._call_api(
            model_name,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )
        if not isinstance(raw_resp, AsyncIterable):
            return raw_resp
        last_chunk: ChatResponse | None = None
        try:
            async for part in raw_resp:
                last_chunk = part
        finally:
            if hasattr(raw_resp, "aclose"):
                with contextlib.suppress(Exception):
                    await raw_resp.aclose()
        return last_chunk

    async def generate_structured_output(
        self,
        messages: Sequence[Msg | dict[str, Any]],
        structured_model: type[BaseModel],
        **kwargs: Any,
    ) -> StructuredResponse:
        schema = {
            "type": "function",
            "function": {
                "name": "generate_structured_output",
                "description": (structured_model.__doc__ or "Return structured output").strip(),
                "parameters": structured_model.model_json_schema(),
            },
        }
        last_error: Exception | None = None
        for mode in ("generate_structured_output", "auto", "none"):
            try:
                raw_resp = await self._call_api_with_structured_output(
                    self.model,
                    messages,
                    tools=[schema],
                    tool_choice=ToolChoice(mode=mode),
                    **kwargs,
                )
            except openai.BadRequestError as err:
                last_error = err
                continue

            if isinstance(raw_resp, AsyncIterable):
                last_chunk: ChatResponse | None = None
                try:
                    async for part in raw_resp:
                        last_chunk = part
                finally:
                    if hasattr(raw_resp, "aclose"):
                        await raw_resp.aclose()
                response = last_chunk
            else:
                response = raw_resp

            if response is None:
                last_error = StructuredOutputError("结构化输出为空响应")
                continue

            parsed_dict: dict[str, Any] | None = None
            blocks = response.content if isinstance(response.content, list) else []
            for block in blocks:
                if isinstance(block, ToolCallBlock) and block.name == "generate_structured_output":
                    if isinstance(block.input, dict):
                        parsed_dict = block.input
                    elif isinstance(block.input, str):
                        parsed_dict = _extract_json_payload(block.input)
                    break
            if parsed_dict is None:
                text = "".join(b.text for b in blocks if isinstance(b, TextBlock))
                if text:
                    parsed_dict = _extract_json_payload(text)

            if parsed_dict is not None:
                try:
                    validated = structured_model.model_validate(parsed_dict)
                    return StructuredResponse(
                        content=validated.model_dump(),
                        is_last=True,
                        finished_reason=response.finished_reason,
                        usage=response.usage,
                        metadata=dict(response.metadata),
                    )
                except Exception as err:  # noqa: BLE001
                    last_error = err
            else:
                last_error = StructuredOutputError("结构化输出无法解析为目标模型")

        raise StructuredOutputError(f"结构化输出失败：{last_error}")
