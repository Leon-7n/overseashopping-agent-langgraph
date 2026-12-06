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

_TOKEN_CHAR = r"[^\s\u4e00-\u9fff，。！？；：、“”‘’（）【】《》]"
_SWALLOW_CHAR = r"[^\s\u4e00-\u9fff，。！？；：、“”‘’（）【】《》\"'`)\]},;<>]"

_SENSITIVE_RULES: tuple[tuple[str, re.Pattern[str] | None], ...] = (
    (r"shopping_session_id\s*[:=]\s*[\w-]+", re.compile(r"^[\w-]+")),
    (r"sk-[a-zA-Z0-9_-]{20,}", re.compile(r"^[a-zA-Z0-9_-]+")),
    (r"(?i)(?<![A-Za-z0-9_])Bearer\s+[A-Za-z0-9._+/=-]{20,}", re.compile(r"^[A-Za-z0-9._+/=-]+")),
    (
        rf"(?:redis|rediss|mysql|postgres|postgresql)(?:\+[a-z0-9]+)?://[^:\s/@]*:[^@\s/]+@[^{_URL_STOP_CHARS}]+",
        re.compile(rf"^{_SWALLOW_CHAR}+"),
    ),
    (
        rf"https?://(?:vllm|reranker|qdrant|redis|opensearch)(?::\d+)?(?:/[^{_URL_STOP_CHARS}]*)?",
        re.compile(rf"^{_SWALLOW_CHAR}+"),
    ),
    (r"(?<![A-Za-z0-9_])(?:" + "|".join(_INTERNAL_TOOLS) + r")(?![A-Za-z0-9_])", None),
)

SENSITIVE_PATTERNS: list[str] = [pattern for pattern, _ in _SENSITIVE_RULES]

_COMPILED_RULES: tuple[tuple[re.Pattern[str], re.Pattern[str] | None], ...] = tuple(
    (re.compile(pattern), swallow_re) for pattern, swallow_re in _SENSITIVE_RULES
)
_compiled = [pattern for pattern, _ in _COMPILED_RULES]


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


_HOLD_TAIL_RE = re.compile(
    rf"(?:"
    rf"bearer(?:\s+{_TOKEN_CHAR}*)?"
    rf"|shopping_session_id\s*(?:[:=]\s*[\w-]*)?"
    rf"|[A-Za-z]{_TOKEN_CHAR}*"
    rf")$",
    re.IGNORECASE,
)

_SECRET_SCHEME_PREFIX_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])("
    r"bearer\s+"
    r"|shopping_session_id\s*(?:[:=]\s*)?"
    r"|sk-"
    r"|(?:redis|rediss|mysql|postgres|postgresql)(?:\+[a-z0-9]+)?://"
    r"|https?://(?:vllm|reranker|qdrant|redis|opensearch)"
    r")",
    re.IGNORECASE,
)

_PADDED_SCHEME_ONLY_RE = re.compile(r"^(bearer|shopping_session_id(?:\s*[:=])?)(\s+)$", re.IGNORECASE)
_BEARER_TOKEN_LEAD_RE = re.compile(r"^[A-Za-z0-9._+/=-]+")
_SESSION_SEP_LEAD_RE = re.compile(r"^([:=])(\s*)")
_SESSION_VAL_LEAD_RE = re.compile(r"^[\w-]+")


def _trailing_swallow_pattern(tail: str) -> re.Pattern[str] | None:
    tail_len = len(tail)
    for pattern, swallow_re in _COMPILED_RULES:
        if swallow_re is None:
            continue
        for match in pattern.finditer(tail):
            if match.end() == tail_len:
                return swallow_re
    return None


def _rle_append(runs: list[tuple[str, int]], text: str) -> None:
    for ch in text:
        if runs and runs[-1][0] == ch:
            runs[-1] = (ch, runs[-1][1] + 1)
        else:
            runs.append((ch, 1))


def _rle_expand(runs: list[tuple[str, int]]) -> str:
    return "".join(ch * count for ch, count in runs)


class StreamingOutputGuard:
    def __init__(self, *, enabled: bool = True, max_tail: int = 128) -> None:
        self._enabled = enabled
        self._max_tail = max(32, max_tail)
        self._secret_tail_cap = max(self._max_tail, 1024)
        self._buffer = ""
        self._held_scheme = ""
        self._held_ws: list[tuple[str, int]] = []
        self._held_sep = ""
        self._held_post_ws: list[tuple[str, int]] = []
        self._held_token = ""
        self._swallow_re: re.Pattern[str] | None = None
        self.triggered = False

    def _clear_held(self) -> None:
        self._held_scheme = ""
        self._held_ws.clear()
        self._held_sep = ""
        self._held_post_ws.clear()
        self._held_token = ""

    def _restore_held_text(self) -> str:
        text = (
            f"{self._held_scheme}{_rle_expand(self._held_ws)}"
            f"{self._held_sep}{_rle_expand(self._held_post_ws)}{self._held_token}"
        )
        self._clear_held()
        return text

    def _audit_fragment(self, text: str) -> str:
        safe, cleaned = audit_output(text)
        if not safe:
            self.triggered = True
        return cleaned

    def _resolve_held(self, delta: str) -> tuple[str, str]:
        if not self._held_scheme:
            return "", delta
        is_bearer = self._held_scheme.lower() == "bearer"
        if is_bearer:
            if not self._held_token:
                ws_lead = len(delta) - len(delta.lstrip())
                if ws_lead == len(delta):
                    _rle_append(self._held_ws, delta)
                    return "", ""
                if ws_lead > 0:
                    _rle_append(self._held_ws, delta[:ws_lead])
                    delta = delta[ws_lead:]
            tok = _BEARER_TOKEN_LEAD_RE.match(delta)
            if tok is not None:
                self._held_token += tok.group(0)
                rest = delta[tok.end():]
                if len(self._held_token) >= 20:
                    self.triggered = True
                    self._clear_held()
                    if not rest:
                        self._swallow_re = _COMPILED_RULES[2][1]
                    return REDACTED, rest
                if not rest:
                    return "", ""
                return self._restore_held_text(), rest
            return self._restore_held_text(), delta

        if not self._held_sep:
            ws_lead = len(delta) - len(delta.lstrip())
            if ws_lead == len(delta):
                _rle_append(self._held_ws, delta)
                return "", ""
            if ws_lead > 0:
                _rle_append(self._held_ws, delta[:ws_lead])
                delta = delta[ws_lead:]
            sep = _SESSION_SEP_LEAD_RE.match(delta)
            if sep is None:
                return self._restore_held_text(), delta
            self._held_sep = sep.group(1)
            if sep.group(2):
                _rle_append(self._held_post_ws, sep.group(2))
            delta = delta[sep.end():]
            if not delta:
                return "", ""

        ws_lead = len(delta) - len(delta.lstrip())
        if ws_lead == len(delta):
            _rle_append(self._held_post_ws, delta)
            return "", ""
        if ws_lead > 0:
            _rle_append(self._held_post_ws, delta[:ws_lead])
            delta = delta[ws_lead:]
        val = _SESSION_VAL_LEAD_RE.match(delta)
        if val is not None:
            self.triggered = True
            self._clear_held()
            rest = delta[val.end():]
            if not rest:
                self._swallow_re = _COMPILED_RULES[0][1]
            return REDACTED, rest
        return self._restore_held_text(), delta

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        if not self._enabled:
            return delta
        if self._swallow_re is not None:
            cont = self._swallow_re.match(delta)
            if cont is not None:
                delta = delta[cont.end():]
                if not delta:
                    return ""
            self._swallow_re = None
        emitted_held, delta = self._resolve_held(delta)
        if not delta:
            return emitted_held
        self._buffer += delta
        match = _HOLD_TAIL_RE.search(self._buffer)
        if match is None:
            cleaned = self._audit_fragment(self._buffer)
            self._buffer = ""
            return emitted_held + cleaned

        prefix = self._buffer[:match.start()]
        tail = self._buffer[match.start():]
        out_parts: list[str] = [emitted_held] if emitted_held else []
        if prefix:
            out_parts.append(self._audit_fragment(prefix))

        if len(tail) > self._max_tail:
            safe_tail, cleaned_tail = audit_output(tail)
            if not safe_tail:
                self.triggered = True
                self._swallow_re = _trailing_swallow_pattern(tail) if cleaned_tail.endswith(REDACTED) else None
                self._buffer = ""
                out_parts.append(cleaned_tail)
            else:
                scheme_match = _SECRET_SCHEME_PREFIX_RE.search(tail)
                scheme_start = scheme_match.start(1) if scheme_match is not None else -1
                scheme_tail = tail[scheme_start:] if scheme_start >= 0 else ""
                padded = _PADDED_SCHEME_ONLY_RE.fullmatch(scheme_tail) if scheme_start >= 0 else None
                if padded is not None or (scheme_start >= 0 and len(scheme_tail) <= self._secret_tail_cap):
                    if scheme_start > 0:
                        out_parts.append(self._audit_fragment(tail[:scheme_start]))
                    if padded is not None:
                        self._clear_held()
                        raw_scheme = padded.group(1)
                        if raw_scheme[-1] in (":", "="):
                            self._held_scheme = raw_scheme[:-1].rstrip()
                            pre_sep_ws = raw_scheme[len(self._held_scheme):-1]
                            if pre_sep_ws:
                                _rle_append(self._held_ws, pre_sep_ws)
                            self._held_sep = raw_scheme[-1]
                            _rle_append(self._held_post_ws, padded.group(2))
                        else:
                            self._held_scheme = raw_scheme
                            _rle_append(self._held_ws, padded.group(2))
                        self._buffer = ""
                    else:
                        self._buffer = scheme_tail
                else:
                    cut = len(tail) - self._max_tail
                    out_parts.append(tail[:cut])
                    self._buffer = tail[cut:]
        else:
            self._buffer = tail
        return "".join(out_parts)

    def flush(self) -> str:
        self._swallow_re = None
        text = self._buffer
        self._buffer = ""
        if self._held_scheme:
            text = self._restore_held_text() + text
        if not text:
            return ""
        if not self._enabled:
            return text
        return self._audit_fragment(text)
