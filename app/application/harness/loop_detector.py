# -*- coding: utf-8 -*-
"""loop_detector —— 循环不收敛检测（14 章第四道护栏的补充）

`ReActConfig(max_iters)` 只保证「不会无限跑」，但它是硬上限：模型在两个工具间
反复横跳时，token 会一路烧到上限才停。本模块在**远早于上限**的位置发现打转，
给模型一次自愈机会。

设计取舍：

    1. **先软预警后硬熔断**：达到 `repeat_threshold` 时先回收敛提示给模型自愈机会，
       同一请求无进展连击达到 `hard_limit` 后由 `should_block` 熔断止血；
    2. **按会话隔离**。文档 17-3 的示例用了模块级 `_called_tools: list`，
       多会话并发时会互相污染（A 会话的调用记录算到 B 头上），
       这里改为按 shopping_session_id 分桶；
    3. 只比较最近 window 次已完成调用的参数与完整结果；翻页、换字段、业务值变化
       都视为不同取证。旧的按工具名计数 API 只保留兼容，运行中间件使用 observe。
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Deque, Optional

DEFAULT_REPEAT_THRESHOLD = 3
DEFAULT_HARD_LIMIT = 5
DEFAULT_EMPTY_STREAK_LIMIT = 4
DEFAULT_WINDOW = 6
_EMPTY_STREAK_TOOLS = frozenset({"product_search_tool", "category_insight_tool", "web_search_tool"})

CONVERGE_HINT = (
    "检测到你已连续 {count} 次调用 {tool}，但仍未推进。"
    "请不要重复同一动作：要么换检索词或换工具，要么基于现有信息直接给买家结论；"
    "如果确实拿不到数据，就如实说明并给出替代建议。"
)

PROGRESS_HINT = (
    "近期对 {tool} 的相同参数调用已得到相同结果 {count} 次，没有新进展。"
    "请优先使用已有证据回答；确需补充时明确缺失字段，或按返回的下一页位置查询。"
    "正常翻页、不同商品/字段及结果变化不属于此提示；历史结果不能替代当前状态核验。"
)

HARD_STOP_HINT = (
    "检测到 {tool} 在近期已连续 {count} 次以相同参数得到相同结果且无新进展，系统已熔断本次重复调用。"
    "请立即停止重复调用该工具，直接基于已有信息答复买家或如实说明无法获取的数据。"
)

EMPTY_STREAK_HINT = (
    "近期已连续 {count} 次调用 {tool} 且均未找到有效候选。"
    "请勿继续用相近检索词空搜：要么明显放宽筛选条件，要么如实告知买家当前未找到匹配商品并给出替代建议。"
)


def _fingerprint(value) -> str:
    """仅在内存中比较规范内容，不保存原文、不移除业务时间和证据引用。"""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            pass
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _is_empty_search_result(result: Any) -> bool:
    items = result if isinstance(result, list) else [result]
    found_payload = False
    for item in items:
        data = item
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except (ValueError, TypeError):
                continue
        if isinstance(data, dict):
            if "hits" in data and isinstance(data["hits"], list):
                found_payload = True
                if data["hits"]:
                    return False
            elif "insights" in data and isinstance(data["insights"], list):
                found_payload = True
                if data["insights"]:
                    return False
            elif "results" in data and isinstance(data["results"], list):
                found_payload = True
                if data["results"]:
                    return False
    return found_payload


@dataclass
class LoopDetector:
    repeat_threshold: int = DEFAULT_REPEAT_THRESHOLD
    window: int = DEFAULT_WINDOW
    hard_limit: int = DEFAULT_HARD_LIMIT
    empty_streak_limit: int = DEFAULT_EMPTY_STREAK_LIMIT
    max_sessions: int = 2048
    _calls: OrderedDict[str, Deque[str]] = field(default_factory=OrderedDict)
    _no_progress_streaks: OrderedDict[str, dict[tuple[str, str], tuple[str, int]]] = field(default_factory=OrderedDict)
    _empty_streaks: OrderedDict[str, dict[str, int]] = field(default_factory=OrderedDict)

    def __post_init__(self) -> None:
        if self.repeat_threshold < 1:
            raise ValueError(f"repeat_threshold 必须 >= 1，实际={self.repeat_threshold}")
        if self.hard_limit < 0 or (self.hard_limit > 0 and self.hard_limit < self.repeat_threshold):
            raise ValueError(f"hard_limit 必须为 0 或 >= repeat_threshold({self.repeat_threshold})，实际={self.hard_limit}")
        if self.window < 1 or self.max_sessions < 1:
            raise ValueError("window 与 max_sessions 必须 >= 1")

    def _evict_if_needed(self, store: OrderedDict) -> None:
        while len(store) > self.max_sessions:
            store.popitem(last=False)

    def _same_request_streak(self, session_id: str, tool_name: str, request_key: str) -> int:
        streaks = self._no_progress_streaks.get(session_id)
        if not streaks:
            return 0
        entry = streaks.get((tool_name, request_key))
        return entry[1] if entry is not None else 0

    def should_block(self, session_id: str, tool_name: str, arguments: dict) -> Optional[str]:
        if self.hard_limit <= 0:
            return None
        request_key = _fingerprint(arguments)
        count = self._same_request_streak(session_id, tool_name, request_key)
        if count >= self.hard_limit:
            return HARD_STOP_HINT.format(tool=tool_name, count=count)
        return None

    def observe(self, session_id: str, tool_name: str, arguments: dict,
                result, state: str) -> Optional[str]:
        """只比较已完成结果；同参数结果改变重置计数，翻页/换字段不误报。

        窗口内允许其他调用穿插，从而识别 A/B/A/B 的重复取证。这里只提示，
        不跳过工具、不复用旧库存、不重放写操作。旧 check API 保留兼容。
        """
        if state not in {'success', 'error'}:
            return None
        self.record(session_id, tool_name)
        request_key = _fingerprint(arguments)
        result_key = state + ':' + _fingerprint(result)

        per_session = self._no_progress_streaks.setdefault(session_id, {})
        self._no_progress_streaks.move_to_end(session_id)
        self._evict_if_needed(self._no_progress_streaks)
        streak_key = (tool_name, request_key)
        prev = per_session.get(streak_key)
        if prev is not None and prev[0] == result_key:
            streak_count = prev[1] + 1
        else:
            streak_count = 1
        per_session[streak_key] = (result_key, streak_count)

        empty_hint: Optional[str] = None
        if tool_name in _EMPTY_STREAK_TOOLS and not arguments.get("offset"):
            streaks = self._empty_streaks.setdefault(session_id, {})
            self._empty_streaks.move_to_end(session_id)
            self._evict_if_needed(self._empty_streaks)
            if state == 'success' and _is_empty_search_result(result):
                streaks[tool_name] = streaks.get(tool_name, 0) + 1
                if self.empty_streak_limit > 0 and streaks[tool_name] >= self.empty_streak_limit:
                    empty_hint = EMPTY_STREAK_HINT.format(tool=tool_name, count=streaks[tool_name])
            else:
                streaks[tool_name] = 0

        if streak_count >= self.repeat_threshold:
            return PROGRESS_HINT.format(tool=tool_name, count=streak_count)

        return empty_hint

    def _bucket(self, session_id: str) -> Deque[str]:
        bucket = self._calls.get(session_id)
        if bucket is None or bucket.maxlen != self.window:
            bucket = deque(bucket or (), maxlen=self.window)
            self._calls[session_id] = bucket
        else:
            self._calls.move_to_end(session_id)
        self._evict_if_needed(self._calls)
        return bucket

    def record(self, session_id: str, tool_name: str) -> None:
        self._bucket(session_id).append(tool_name)

    def trailing_repeat(self, session_id: str, tool_name: str) -> int:
        """返回该工具在序列尾部连续出现的次数。"""
        count = 0
        for name in reversed(self._bucket(session_id)):
            if name != tool_name:
                break
            count += 1
        return count

    def check(self, session_id: str, tool_name: str) -> Optional[str]:
        """记录本次调用并判断是否需要收敛提示。

        Returns:
            需要提示时返回提示文本，否则 None。
        """
        self.record(session_id, tool_name)
        count = self.trailing_repeat(session_id, tool_name)
        if count >= self.repeat_threshold:
            return CONVERGE_HINT.format(count=count, tool=tool_name)
        return None

    def reset(self, session_id: str) -> None:
        """一轮意图结束后清理，避免跨轮误判。"""
        self._calls.pop(session_id, None)
        self._no_progress_streaks.pop(session_id, None)
        self._empty_streaks.pop(session_id, None)
