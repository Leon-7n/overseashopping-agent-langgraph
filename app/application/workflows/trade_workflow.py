from __future__ import annotations

import json
import re
import uuid
from typing import Any, AsyncGenerator, Callable, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from app.infrastructure.agent_types import (
    AgentState,
    AssistantMsg,
    FunctionTool,
    Msg,
    ReplyEndEvent,
    ReplyFinishedReason,
    TextBlock,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ToolResultState,
)

_ORDER_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:ORD-[A-Za-z0-9_-]+|[0-9a-f]{32})(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)
_PRODUCT_OR_SKU_RE = re.compile(r"(?<![A-Za-z0-9])(P\d{4,}(?:-S\d+)?)(?![A-Za-z0-9])", re.IGNORECASE)
_CANCEL_RE = re.compile(r"取消|撤单|退单|cancel", re.IGNORECASE)
_CREATE_RE = re.compile(r"下单|购买|买|创建订单|提交订单|place\s+order|create\s+order", re.IGNORECASE)
_QUERY_RE = re.compile(r"查|查询|状态|进度|详情|怎么样|query|status|detail", re.IGNORECASE)
_QTY_RE = re.compile(r"(?:数量|qty|quantity)\s*[:=：]?\s*(\d+)|(\d+)\s*[件个只套]", re.IGNORECASE)
_REASON_RE = re.compile(r"(?:原因|理由|reason)\s*[:=：]\s*([^\n。；;]+)", re.IGNORECASE)
_CANCEL_NEGATION_OR_QUESTION_RE = re.compile(
    r"别取消|不要取消|不取消|能否取消|可以取消吗|还能取消吗|能不能取消|[？?]",
    re.IGNORECASE,
)
_CREATE_NEGATION_OR_QUESTION_RE = re.compile(
    r"别下单|不要下单|不下单|别买|不要买|不买|能否下单|可以下单吗|可以买吗|能不能下单|能不能买|[？?]",
    re.IGNORECASE,
)
_ADDRESS_FIELDS = ("recipient_name", "country", "state", "city", "address_line", "postal_code", "phone")


class TradeWorkflowState(TypedDict, total=False):
    demands: str
    action: Literal["query_order", "cancel_order", "create_order", "fallback"]
    order_id: str | None
    cancel_reason: str
    items: list[dict[str, Any]]
    shipping_address: dict[str, str] | None
    query_result: dict[str, Any] | None
    action_result: dict[str, Any] | None
    summary: str
    error: str | None


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    idx = 0
    while idx < len(text):
        pos = text.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                found.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return found


def _extract_address(objs: list[dict[str, Any]]) -> dict[str, str] | None:
    for obj in objs:
        candidate = obj.get("shipping_address") if isinstance(obj.get("shipping_address"), dict) else obj
        if all(isinstance(candidate.get(k), str) and candidate[k].strip() for k in _ADDRESS_FIELDS):
            return {k: candidate[k].strip() for k in _ADDRESS_FIELDS}
    return None


def _parse_positive_int(raw: Any, default: int = 1) -> int | None:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _extract_items(text: str, objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for obj in objs:
        raw_items = obj.get("items")
        if isinstance(raw_items, list) and raw_items and all(isinstance(x, dict) and x.get("product_id") for x in raw_items):
            parsed_items: list[dict[str, Any]] = []
            for x in raw_items:
                qty = _parse_positive_int(x.get("quantity", 1))
                if qty is None:
                    return []
                parsed_items.append(
                    {
                        "product_id": str(x["product_id"]).upper(),
                        **({"sku_id": str(x["sku_id"]).upper()} if x.get("sku_id") else {}),
                        "quantity": qty,
                    }
                )
            return parsed_items
        if isinstance(obj.get("product_id"), str) and obj["product_id"].strip():
            qty = _parse_positive_int(obj.get("quantity", 1))
            if qty is None:
                return []
            item: dict[str, Any] = {
                "product_id": obj["product_id"].strip().upper(),
                "quantity": qty,
            }
            if isinstance(obj.get("sku_id"), str) and obj["sku_id"].strip():
                item["sku_id"] = obj["sku_id"].strip().upper()
            return [item]

    ids = list(dict.fromkeys(m.upper() for m in _PRODUCT_OR_SKU_RE.findall(text)))
    if len(ids) != 1:
        return []
    qty_match = _QTY_RE.search(text)
    qty = int(qty_match.group(1) or qty_match.group(2)) if qty_match else 1
    ident = ids[0]
    if "-S" in ident:
        product_id = ident.split("-S", 1)[0]
        return [{"product_id": product_id, "sku_id": ident, "quantity": qty}]
    return [{"product_id": ident, "quantity": qty}]


def parse_trade_demands(demands: str) -> dict[str, Any]:
    text = (demands or "").strip()
    if not text:
        return {"action": "fallback"}

    objs = _extract_json_objects(text)
    order_ids = list(dict.fromkeys(_ORDER_ID_RE.findall(text)))
    has_cancel_neg = bool(_CANCEL_NEGATION_OR_QUESTION_RE.search(text))
    has_create_neg = bool(_CREATE_NEGATION_OR_QUESTION_RE.search(text))
    has_cancel = bool(_CANCEL_RE.search(text)) and not has_cancel_neg
    has_create = bool(_CREATE_RE.search(text)) and not has_create_neg
    has_query = bool(_QUERY_RE.search(text))
    has_question = ("?" in text) or ("？" in text)

    if has_cancel and not has_create and len(order_ids) == 1:
        reason_match = _REASON_RE.search(text)
        reason = reason_match.group(1).strip() if reason_match else "买家申请取消"
        return {
            "action": "cancel_order",
            "order_id": order_ids[0],
            "cancel_reason": reason,
        }

    if has_query and not has_cancel and not has_create and len(order_ids) == 1 and not (has_cancel_neg and has_question):
        return {
            "action": "query_order",
            "order_id": order_ids[0],
        }

    if has_create and not has_cancel:
        address = _extract_address(objs)
        items = _extract_items(text, objs)
        if address is not None and items:
            return {
                "action": "create_order",
                "items": items,
                "shipping_address": address,
            }

    return {"action": "fallback"}


async def _invoke_tool(tool: FunctionTool, kwargs: dict[str, Any]) -> tuple[ToolResultState, str, dict[str, Any] | None]:
    last_state = ToolResultState.ERROR
    last_text = ""
    raw = await tool(**kwargs)
    if hasattr(raw, "__aiter__"):
        async for chunk in raw:
            last_state = chunk.state
            parts = [b.text for b in chunk.content if isinstance(b, TextBlock)]
            if parts:
                last_text = "\n".join(parts)
    else:
        last_state = raw.state
        parts = [b.text for b in raw.content if isinstance(b, TextBlock)]
        if parts:
            last_text = "\n".join(parts)
    parsed: dict[str, Any] | None = None
    stripped = last_text.lstrip()
    if stripped.startswith("{"):
        try:
            obj, _ = json.JSONDecoder().raw_decode(stripped)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None
    return last_state, last_text, parsed


def _format_order_query(data: dict[str, Any]) -> str:
    order_id = data.get("order_id", "")
    status = data.get("status", "未知")
    total = data.get("total_amount_major")
    currency = data.get("currency", "")
    lines = data.get("lines") or []
    line_parts = [
        f"{ln.get('product_id', '')}/{ln.get('sku_id', '')} × {ln.get('quantity', 1)}"
        for ln in lines
        if isinstance(ln, dict)
    ]
    summary = f"订单 {order_id} 当前状态：{status}"
    if total is not None:
        summary += f"，商品金额：{total} {currency}".rstrip()
    if line_parts:
        summary += f"，明细：{', '.join(line_parts)}"
    if data.get("cancel_reason"):
        summary += f"，取消原因：{data['cancel_reason']}"
    return summary + "。"


def _format_confirmation(action: str, data: dict[str, Any]) -> str:
    conf = data.get("confirmation") or {}
    conf_id = conf.get("confirmation_id", "")
    if action == "cancel_order":
        order_id = conf.get("payload", {}).get("order_id") or data.get("order_id", "")
        return (
            f"已为订单 {order_id} 准备取消确认卡（确认编号 {conf_id}），"
            "请买家在页面确认后才会执行取消。"
        )
    items = conf.get("payload", {}).get("items") or []
    item_desc = ", ".join(
        f"{it.get('product_id', '')}/{it.get('sku_id', '')} × {it.get('quantity', 1)}"
        for it in items
        if isinstance(it, dict)
    )
    total = conf.get("payload", {}).get("total_amount_major")
    currency = conf.get("payload", {}).get("currency", "")
    amount_text = f"，商品金额 {total} {currency}（不含运费与税费）" if total is not None else ""
    return (
        f"已准备下单确认卡（确认编号 {conf_id}）：{item_desc}{amount_text}。"
        "请买家在页面点击确认后才会创建意向订单并锁库存。"
    )


class TradeWorkflowRunner:
    def __init__(
        self,
        *,
        name: str,
        tools: list[FunctionTool],
        fallback_builder: Callable[[], Any],
    ) -> None:
        self.name = name
        self._tools = {tool.name: tool for tool in tools}
        self._fallback_builder = fallback_builder
        self._fallback_agent: Any = None
        self.state = AgentState()
        self._graph = self._compile_graph()

    @property
    def _model_uninitialized(self) -> bool:
        return self._fallback_agent is None

    def _ensure_fallback(self) -> Any:
        if self._fallback_agent is None:
            self._fallback_agent = self._fallback_builder()
        return self._fallback_agent

    @property
    def model(self) -> Any:
        return getattr(self._ensure_fallback(), "model", None)

    def _compile_graph(self):
        graph = StateGraph(TradeWorkflowState)
        graph.add_node("parse_request", self._node_parse)
        graph.add_node("run_query_order", self._node_query)
        graph.add_node("run_cancel_order", self._node_cancel)
        graph.add_node("run_create_order", self._node_create)
        graph.add_node("format_summary", self._node_format)
        graph.add_node("run_fallback", self._node_fallback)

        graph.add_edge(START, "parse_request")
        graph.add_conditional_edges(
            "parse_request",
            self._route_after_parse,
            {
                "query_order": "run_query_order",
                "cancel_order": "run_query_order",
                "create_order": "run_create_order",
                "fallback": "run_fallback",
            },
        )
        graph.add_conditional_edges(
            "run_query_order",
            self._route_after_query,
            {
                "cancel_order": "run_cancel_order",
                "format": "format_summary",
            },
        )
        graph.add_edge("run_cancel_order", "format_summary")
        graph.add_edge("run_create_order", "format_summary")
        graph.add_edge("format_summary", END)
        graph.add_edge("run_fallback", END)
        return graph.compile()

    def _node_parse(self, state: TradeWorkflowState) -> dict[str, Any]:
        return parse_trade_demands(state.get("demands", ""))

    @staticmethod
    def _route_after_parse(state: TradeWorkflowState) -> str:
        return state.get("action", "fallback")

    @staticmethod
    def _route_after_query(state: TradeWorkflowState) -> str:
        if state.get("action") == "cancel_order" and not state.get("error"):
            return "cancel_order"
        return "format"

    async def _node_query(self, state: TradeWorkflowState) -> dict[str, Any]:
        tool = self._tools.get("query_order_tool")
        if tool is None:
            return {"error": "query_order_tool 未注册"}
        call_state, raw_text, parsed = await _invoke_tool(tool, {"order_id": state["order_id"]})
        if call_state != ToolResultState.SUCCESS or parsed is None:
            return {"error": raw_text or "订单查询失败"}
        return {"query_result": parsed, "action_result": parsed}

    async def _node_cancel(self, state: TradeWorkflowState) -> dict[str, Any]:
        tool = self._tools.get("cancel_order_tool")
        if tool is None:
            return {"error": "cancel_order_tool 未注册"}
        order_status = str((state.get("query_result") or {}).get("status", "")).lower()
        if order_status == "cancelled":
            return {"summary": f"订单 {state['order_id']} 已处于已取消状态，无需重复取消。"}
        call_state, raw_text, parsed = await _invoke_tool(
            tool,
            {"order_id": state["order_id"], "reason": state.get("cancel_reason", "买家申请取消")},
        )
        if call_state != ToolResultState.SUCCESS or parsed is None:
            return {"error": raw_text or "准备取消确认失败"}
        return {"action_result": parsed}

    async def _node_create(self, state: TradeWorkflowState) -> dict[str, Any]:
        tool = self._tools.get("create_order_tool")
        if tool is None:
            return {"error": "create_order_tool 未注册"}
        items = state.get("items") or []
        kwargs: dict[str, Any] = {"shipping_address": state["shipping_address"]}
        if len(items) == 1:
            single = items[0]
            kwargs["product_id"] = single["product_id"]
            if single.get("sku_id"):
                kwargs["sku_id"] = single["sku_id"]
            kwargs["quantity"] = single.get("quantity", 1)
        else:
            kwargs["items"] = items
        call_state, raw_text, parsed = await _invoke_tool(tool, kwargs)
        if call_state != ToolResultState.SUCCESS or parsed is None:
            return {"error": raw_text or "准备下单确认失败"}
        return {"action_result": parsed}

    def _node_format(self, state: TradeWorkflowState) -> dict[str, Any]:
        if state.get("summary"):
            return {}
        if state.get("error"):
            return {"summary": state["error"]}
        action = state.get("action")
        data = state.get("action_result") or {}
        if action == "query_order":
            return {"summary": _format_order_query(data)}
        return {"summary": _format_confirmation(str(action), data)}

    async def _node_fallback(self, state: TradeWorkflowState) -> dict[str, Any]:
        agent = self._ensure_fallback()
        inputs = [Msg(name="commerce_concierge", role="user", content=[TextBlock(text=state.get("demands", ""))])]
        final_text = ""
        error_text: Optional[str] = None
        async for ev in agent.reply_stream(inputs, yield_final_msg=True):
            if isinstance(ev, Msg):
                final_text = ev.get_text_content() or final_text
            elif isinstance(ev, ReplyEndEvent):
                if ev.finished_reason != ReplyFinishedReason.STOP:
                    error_text = ev.error or str(ev.finished_reason)
                if ev.final_msg is not None:
                    final_text = ev.final_msg.get_text_content() or final_text
        return {
            "summary": final_text,
            "error": error_text,
        }

    async def reply_stream(
        self,
        inputs: list[Msg] | None = None,
        *,
        yield_final_msg: bool = True,
    ) -> AsyncGenerator[Any, None]:
        demands = "\n".join(
            m.get_text_content() for m in (inputs or ()) if m.get_text_content()
        ).strip()
        final_state = await self._graph.ainvoke({"demands": demands})
        text = final_state.get("summary") or ""
        err = final_state.get("error")
        reply_id = uuid.uuid4().hex
        block_id = uuid.uuid4().hex
        if text:
            yield TextBlockStartEvent(reply_id=reply_id, block_id=block_id)
            yield TextBlockDeltaEvent(reply_id=reply_id, block_id=block_id, delta=text)
            yield TextBlockEndEvent(reply_id=reply_id, block_id=block_id, text=text)
        final_msg = AssistantMsg(self.name, [TextBlock(text=text)])
        if err:
            yield ReplyEndEvent(
                reply_id=reply_id,
                finished_reason=ReplyFinishedReason.ERROR,
                error=err,
                final_msg=final_msg if yield_final_msg else None,
            )
            if yield_final_msg:
                yield final_msg
            return
        yield ReplyEndEvent(
            reply_id=reply_id,
            finished_reason=ReplyFinishedReason.STOP,
            final_msg=final_msg if yield_final_msg else None,
        )
        if yield_final_msg:
            yield final_msg

    async def reply(self, inputs: list[Msg] | None = None) -> AssistantMsg:
        final_msg = AssistantMsg(self.name, "")
        async for ev in self.reply_stream(inputs, yield_final_msg=True):
            if isinstance(ev, Msg):
                final_msg = ev
            elif isinstance(ev, ReplyEndEvent) and ev.final_msg is not None:
                final_msg = ev.final_msg
        return final_msg
