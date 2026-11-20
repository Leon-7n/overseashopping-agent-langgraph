# -*- coding: utf-8 -*-
"""output_guard —— L4：输出审核

最后一道闸：Agent 的最终回复推给买家之前，检查是否夹带了内部实现信息。
命中即脱敏，并把 (是否安全) 回给调用方去发告警事件——脱敏动作本身不阻断回复，
否则一次误判就等于整轮对话失败。

**刻意收窄的范围**（与 16-6 章文档的差异，如实记录）：

    1. 文档示例里有 `item_id`，本项目 schema 中不存在该字段，故不纳入；
    2. `product_id`（如 P1001）**不脱敏**——它本就随商品卡通过 tool.result 事件
       下发给前端渲染，属于对外契约的一部分，脱敏反而会破坏正常回复；
    3. 内部工具名按真实工具集逐个列出，不用 `\\w+_tool` 这类宽泛模式，
       避免把买家可见的正常措辞误伤。

判据只有一条：**脱敏对象必须是买家侧无需知道、且泄露有害的东西**。
"""
from __future__ import annotations

import re

REDACTED = "[已脱敏]"

_INTERNAL_TOOLS = (
    "product_search_tool",
    "category_insight_tool",
    "web_search_tool",
    "create_order_tool",
    "query_order_tool",
    "cancel_order_tool",
    "remember_preference_tool",
    "update_preference_tool",
    "forget_preference_tool",
    "conversation_fact_lookup",
    "show_shopping_form",
    "load_agent_skill_tool",
    "lookup_strategy_memory_tool",
    "task_dispatch",
    "TaskCreate",
    "TaskUpdate",
    "TaskList",
    "TaskGet",
)

_URL_STOP_CHARS = r"\s\u4e00-\u9fff，。！？；：、“”‘’（）【】《》\"'`)\]},;<>"

SENSITIVE_PATTERNS: list[str] = [
    r"shopping_session_id\s*[:=]\s*[\w-]+",
    r"sk-[a-zA-Z0-9_-]{20,}",
    r"(?i)\bBearer\s+[A-Za-z0-9._+/=-]{20,}",
    rf"(?:redis|rediss|mysql|postgres|postgresql)(?:\+[a-z0-9]+)?://[^:\s/@]+:[^@\s/]+@[^{_URL_STOP_CHARS}]+",
    rf"https?://(?:vllm|reranker|qdrant|redis|opensearch)(?::\d+)?(?:/[^{_URL_STOP_CHARS}]*)?",
    r"\b(?:" + "|".join(_INTERNAL_TOOLS) + r")\b",
]

_compiled = [re.compile(pattern) for pattern in SENSITIVE_PATTERNS]


def audit_output(text: str) -> tuple[bool, str]:
    """审核最终输出。

    Returns:
        (是否安全, 处理后的文本)。安全 = 未命中任何敏感模式；
        命中时文本已就地脱敏，可直接下发。
    """
    if not text:
        return True, text

    safe = True
    cleaned = text
    for pattern in _compiled:
        cleaned, count = pattern.subn(REDACTED, cleaned)
        if count:
            safe = False
    return safe, cleaned


_TOKEN_CHAR = r"[^\s\u4e00-\u9fff，。！？；：、“”‘’（）【】《》]"
_SWALLOW_CHAR = r"[^\s\u4e00-\u9fff，。！？；：、“”‘’（）【】《》\"'`)\]},;<>]"

_HOLD_TAIL_RE = re.compile(
    rf"(?:"
    rf"bearer(?:\s+{_TOKEN_CHAR}*)?"
    rf"|shopping_session_id\s*(?:[:=]\s*[\w-]*)?"
    rf"|[A-Za-z]{_TOKEN_CHAR}*"
    rf")$",
    re.IGNORECASE,
)

_SECRET_SCHEME_PREFIX_RE = re.compile(
    r"(?:^|[\s\"'`({\[:=,;<>])("
    r"bearer\s+"
    r"|sk-"
    r"|(?:redis|rediss|mysql|postgres|postgresql)(?:\+[a-z0-9]+)?://"
    r"|https?://(?:vllm|reranker|qdrant|redis|opensearch)"
    r")",
    re.IGNORECASE,
)

_SWALLOW_CONT_RE = re.compile(rf"^{_SWALLOW_CHAR}+")


class StreamingOutputGuard:
    def __init__(self, *, enabled: bool = True, max_tail: int = 128) -> None:
        self._enabled = enabled
        self._max_tail = max(32, max_tail)
        self._secret_tail_cap = max(self._max_tail, 1024)
        self._buffer = ""
        self._swallowing_secret = False
        self.triggered = False

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        if not self._enabled:
            return delta
        if self._swallowing_secret:
            cont = _SWALLOW_CONT_RE.match(delta)
            if cont is not None:
                delta = delta[cont.end():]
                if not delta:
                    return ""
            self._swallowing_secret = False
        self._buffer += delta
        match = _HOLD_TAIL_RE.search(self._buffer)
        if match is None:
            safe, cleaned = audit_output(self._buffer)
            if not safe:
                self.triggered = True
            self._buffer = ""
            return cleaned

        prefix = self._buffer[:match.start()]
        tail = self._buffer[match.start():]
        out_parts: list[str] = []
        if prefix:
            safe, cleaned_prefix = audit_output(prefix)
            if not safe:
                self.triggered = True
            out_parts.append(cleaned_prefix)

        if len(tail) > self._max_tail:
            safe_tail, cleaned_tail = audit_output(tail)
            if not safe_tail:
                self.triggered = True
                self._swallowing_secret = cleaned_tail.endswith(REDACTED)
                self._buffer = ""
                out_parts.append(cleaned_tail)
            else:
                scheme_match = _SECRET_SCHEME_PREFIX_RE.search(tail)
                scheme_start = scheme_match.start(1) if scheme_match is not None else -1
                if scheme_start >= 0 and (len(tail) - scheme_start) <= self._secret_tail_cap:
                    if scheme_start > 0:
                        safe_head, cleaned_head = audit_output(tail[:scheme_start])
                        if not safe_head:
                            self.triggered = True
                        out_parts.append(cleaned_head)
                    self._buffer = tail[scheme_start:]
                else:
                    cut = len(tail) - self._max_tail
                    out_parts.append(tail[:cut])
                    self._buffer = tail[cut:]
        else:
            self._buffer = tail
        return "".join(out_parts)

    def flush(self) -> str:
        self._swallowing_secret = False
        if not self._buffer:
            return ""
        text = self._buffer
        self._buffer = ""
        if not self._enabled:
            return text
        safe, cleaned = audit_output(text)
        if not safe:
            self.triggered = True
        return cleaned
