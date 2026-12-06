from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import re
from typing import Any, Callable, Literal, TypedDict
import uuid

from langgraph.graph import END, START, StateGraph

from app.application.harness.assertions import SequencingTracker
from app.application.usecases.catalog_search import CatalogSearchUseCase
from app.application.usecases.order_usecases import QueryOrderUseCase
from app.application.workflows._events import (
    bind_workflow_observer,
    emit_reply_start,
    emit_tool_call_finished,
    emit_tool_call_started,
)
from app.application.workflows.automation_workflow import (
    AutomationWorkflowRunner,
    _format_landed_suffix,
    _read_working_budget_and_destination,
)
from app.application.workflows.trade_workflow import (
    _ORDER_ID_RE,
    _PRODUCT_OR_SKU_RE as _PRODUCT_ID_RE,
)
from app.domain.buyer.preference import PreferenceStore
from app.domain.catalog.product_search_spec import ProductSearchSpec
from app.infrastructure.agent_types import ToolResultState
from app.infrastructure.budget import remember_verified_result
from app.infrastructure.eventbus import TradeEventBus
from app.infrastructure.persistence.context_evidence import ContextEvidenceStore

_HEX_ORDER_ID_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)
_ORDER_EXPLICIT_WORD_RE = re.compile(r"订单|order", re.IGNORECASE)
_CONFIRMATION_WORD_RE = re.compile(r"确认单|确认编号|confirmation", re.IGNORECASE)
_ORDER_QUERY_VERB_RE = re.compile(r"查|查询|状态|进度|详情|怎么样|看看|status|detail|query", re.IGNORECASE)
_ORDER_DISQUALIFY_RE = re.compile(
    r"取消|撤单|退单|下单|购买|买|推荐|对比|比较|预算|偏好|记住|忘记|修改|删除|顺便|还要|并且|以及|不要|别|如果|能否|可以吗|地址|物流|发货|[？?]|cancel|buy|order\s+new",
    re.IGNORECASE,
)

_COMPARE_VERB_RE = re.compile(r"比较|对比|区别|差异|哪个更|compare|\bvs\b", re.IGNORECASE)
_COMPARE_DISQUALIFY_RE = re.compile(
    r"下单|购买|买|取消|订单|偏好|记住|忘记|修改|删除|关税|行邮税|清关|保修|科普|顺便|还要|再找|推荐其他|表单|澄清|历史|第[0-9一二三四五六七八九十两]+批|预算|寄到|发往|收货地|不要|别|如果|能否|可以吗|重量|尺寸|到手价|运费|评分|产地|[？?]",
    re.IGNORECASE,
)

_BUILTIN_TEMPLATES = frozenset({"weekly-picks", "compare", "review"})


def classify_short_path(
    raw_query: str,
    *,
    workflow_template_id: str | None = None,
) -> tuple[Literal["automation_template", "order_query", "product_compare"], dict[str, Any]] | None:
    if workflow_template_id in _BUILTIN_TEMPLATES:
        return "automation_template", {"template_id": workflow_template_id}

    text = (raw_query or "").strip()
    if not text:
        return None

    order_ids = list(dict.fromkeys(_ORDER_ID_RE.findall(text)))
    if (
        len(order_ids) == 1
        and _ORDER_QUERY_VERB_RE.search(text)
        and not _ORDER_DISQUALIFY_RE.search(text)
    ):
        oid = order_ids[0]
        if not _HEX_ORDER_ID_RE.fullmatch(oid) or (
            _ORDER_EXPLICIT_WORD_RE.search(text) and not _CONFIRMATION_WORD_RE.search(text)
        ):
            return "order_query", {"order_id": oid}

    product_ids = list(dict.fromkeys(m.upper() for m in _PRODUCT_ID_RE.findall(text)))
    distinct_products = {pid.split("-S", 1)[0] for pid in product_ids}
    if (
        2 <= len(product_ids) <= 3
        and len(distinct_products) == len(product_ids)
        and _COMPARE_VERB_RE.search(text)
        and not _COMPARE_DISQUALIFY_RE.search(text)
    ):
        return "product_compare", {"identifiers": product_ids}

    return None


class _OrderQueryState(TypedDict, total=False):
    buyer_id: str
    session_id: str
    order_id: str
    order: dict[str, Any] | None
    error: str | None
    summary: str


class _ProductCompareState(TypedDict, total=False):
    buyer_id: str
    session_id: str
    locale: str
    currency: str
    ship_to: str
    identifiers: list[str]
    hits: list[dict[str, Any]]
    summary: str


class ShortPathWorkflowRouter:
    def __init__(
        self,
        *,
        catalog_search: CatalogSearchUseCase,
        query_order: QueryOrderUseCase,
        preference_store: PreferenceStore,
        bus: TradeEventBus,
        evidence_store: ContextEvidenceStore | None = None,
        sequencing_tracker: SequencingTracker | None = None,
    ) -> None:
        self._catalog_search = catalog_search
        self._query_order = query_order
        self._bus = bus
        self._evidence_store = evidence_store
        self._sequencing = sequencing_tracker
        self._automation_runner = AutomationWorkflowRunner(
            catalog_search=catalog_search,
            preference_store=preference_store,
            bus=bus,
            evidence_store=evidence_store,
            sequencing_tracker=sequencing_tracker,
        )
        self._order_graph = self._compile_order_graph()
        self._compare_graph = self._compile_compare_graph()

    def _compile_order_graph(self):
        graph = StateGraph(_OrderQueryState)
        graph.add_node("query_order", self._node_query_order)
        graph.add_node("format_order", self._node_format_order)
        graph.add_edge(START, "query_order")
        graph.add_edge("query_order", "format_order")
        graph.add_edge("format_order", END)
        return graph.compile()

    def _compile_compare_graph(self):
        graph = StateGraph(_ProductCompareState)
        graph.add_node("batch_lookup", self._node_batch_lookup)
        graph.add_node("format_compare", self._node_format_compare)
        graph.add_edge(START, "batch_lookup")
        graph.add_edge("batch_lookup", "format_compare")
        graph.add_edge("format_compare", END)
        return graph.compile()

    async def _node_query_order(self, state: _OrderQueryState) -> dict[str, Any]:
        sid = state["session_id"]
        order_id = state["order_id"]
        call_id = f"wf-order-{uuid.uuid4().hex[:12]}"
        self._bus.publish(sid, "tool.invoke", {"tool": "query_order_tool", "order_id": order_id})
        emit_tool_call_started(
            call_id=call_id,
            tool_name="query_order_tool",
            args={"order_id": order_id},
        )
        try:
            order = await self._query_order.execute(order_id, buyer_id=state["buyer_id"])
        except Exception as err:
            self._bus.publish(sid, "tool.result", {"tool": "query_order_tool", "order_id": order_id, "error": str(err)})
            emit_tool_call_finished(
                call_id=call_id,
                tool_name="query_order_tool",
                payload={"error": str(err)},
                state=ToolResultState.ERROR,
            )
            return {"error": f"查询订单 {order_id} 失败：{err}"}
        if self._sequencing is not None:
            self._sequencing.record(sid, "query_order_tool")
        remember_verified_result("trade", {"orders": [order]})
        self._bus.publish(sid, "tool.result", {"tool": "query_order_tool", "order": order})
        emit_tool_call_finished(
            call_id=call_id,
            tool_name="query_order_tool",
            payload=order,
            state=ToolResultState.SUCCESS,
        )
        return {"order": order}

    @staticmethod
    def _node_format_order(state: _OrderQueryState) -> dict[str, Any]:
        if state.get("error"):
            return {"summary": state["error"]}
        order = state.get("order") or {}
        order_id = order.get("order_id", state["order_id"])
        status = order.get("status", "未知")
        total = order.get("total_amount_major")
        currency = order.get("currency", "")
        lines = order.get("lines") or []
        parts = [f"订单 `{order_id}` 当前状态：**{status}**"]
        if total is not None:
            parts.append(f"商品金额：{total} {currency}（不含运费与税费）")
        if lines:
            item_str = "；".join(
                f"{ln.get('product_id', '')}/{ln.get('sku_id', '')} × {ln.get('quantity', 1)}"
                for ln in lines
                if isinstance(ln, dict)
            )
            parts.append(f"商品明细：{item_str}")
        if order.get("cancel_reason"):
            parts.append(f"取消原因：{order['cancel_reason']}")
        return {"summary": "\n".join(parts)}

    async def _node_batch_lookup(self, state: _ProductCompareState) -> dict[str, Any]:
        sid = state["session_id"]
        buyer_id = state["buyer_id"]
        identifiers = state["identifiers"]

        async def _lookup_one(ident: str) -> list[dict[str, Any]]:
            call_id = f"wf-search-{uuid.uuid4().hex[:12]}"
            id_key = "sku_id" if "-S" in ident.upper() else "product_id"
            tool_args = {
                id_key: ident.upper(),
                "ship_to": state["ship_to"],
                "target_currency": state["currency"],
                "top_k": 1,
            }
            self._bus.publish(
                sid,
                "tool.invoke",
                {"tool": "product_search_tool", "normalized_query": ident, "ship_to": state["ship_to"]},
            )
            emit_tool_call_started(
                call_id=call_id,
                tool_name="product_search_tool",
                args=tool_args,
            )
            spec = ProductSearchSpec(
                normalized_query=ident,
                ship_to=state["ship_to"],
                locale=state["locale"],
                target_currency=state["currency"],
                top_k=1,
            )
            try:
                res = await self._catalog_search.execute(spec)
            except Exception as err:
                emit_tool_call_finished(
                    call_id=call_id,
                    tool_name="product_search_tool",
                    payload={"error": str(err)},
                    state=ToolResultState.ERROR,
                )
                raise
            payload = {
                **res,
                "observed_at": res.get("observed_at") or datetime.now(timezone.utc).isoformat(),
            }
            if self._evidence_store is not None and not payload.get("result_ref"):
                payload["result_ref"] = await self._evidence_store.save(
                    buyer_id,
                    sid,
                    "products",
                    payload,
                )
            self._bus.publish(sid, "tool.result", {"tool": "product_search_tool", **payload})
            hits = list(payload.get("hits") or ())
            emit_tool_call_finished(
                call_id=call_id,
                tool_name="product_search_tool",
                payload={
                    "hits": [
                        {
                            "product_id": h.get("product_id"),
                            "default_sku_id": h.get("default_sku_id"),
                            "title": h.get("title"),
                            "price_major": h.get("price_major"),
                            "currency": h.get("currency"),
                        }
                        for h in hits
                    ],
                    "hit_count": len(hits),
                    "recall_strategy": payload.get("recall_strategy", ""),
                    "result_ref": payload.get("result_ref"),
                },
                state=ToolResultState.SUCCESS,
            )
            return hits

        results = await asyncio.gather(*(_lookup_one(ident) for ident in identifiers))
        hits = [card for batch in results for card in batch]
        if hits and self._sequencing is not None:
            self._sequencing.record(sid, "product_search_tool")
        return {"hits": hits}

    @staticmethod
    def _node_format_compare(state: _ProductCompareState) -> dict[str, Any]:
        hits = state.get("hits") or []
        if not hits:
            return {
                "summary": f"未能查到 {', '.join(state['identifiers'])} 的可售记录（可能不支持发往 {state['ship_to']} 或编号不存在）。",
            }
        lines = [
            f"### 商品对比（实时权威目录核验 · 收货地 {state['ship_to']}）",
            "| 商品 ID / SKU | 名称 | 规格 | 当前价 | 库存 | 材质/特点 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        matched_ids: set[str] = set()
        for card in hits:
            pid = str(card.get("product_id", "")).upper()
            sku_id = str(card.get("default_sku_id", "")).upper()
            matched_ids.add(pid)
            if sku_id:
                matched_ids.add(sku_id)
            title = card.get("title", "")
            skus = card.get("skus") or []
            for s in skus:
                if s.get("sku_id"):
                    matched_ids.add(str(s["sku_id"]).upper())
            chosen = next((s for s in skus if str(s.get("sku_id", "")).upper() == sku_id), skus[0] if skus else {})
            spec = chosen.get("spec") or "标准"
            price_val = card.get("price_major", chosen.get("price_major", "未知"))
            price_ccy = card.get("currency", chosen.get("currency", state["currency"]))
            price = f"{price_val} {price_ccy}{_format_landed_suffix(card)}"
            stock = chosen.get("stock", "未知")
            mats = "、".join(card.get("material_tags") or ()) or "未标注"
            id_col = f"`{pid}` / `{sku_id}`" if sku_id else f"`{pid}`"
            lines.append(f"| {id_col} | {title} | {spec} | {price} | {stock} | {mats} |")
        missing = [ident for ident in state["identifiers"] if ident.upper() not in matched_ids]
        if missing:
            lines.append(f"\n以下编号未查到可售记录：{', '.join(missing)}（可能不存在或不支持发往 {state['ship_to']}）。")
        lines.append("\n注：以上价格与库存为本次实时查询结果，运费与税费按结账地另计。")
        return {"summary": "\n".join(lines)}

    async def try_handle(
        self,
        *,
        intent: Any,
        agent: Any,
        trade_state: dict[str, Any],
        event_observer: Callable[[Any], None] | None = None,
        reply_id: str | None = None,
    ) -> str | None:
        if intent.selected_skill is not None or intent.confirmations:
            return None
        route = classify_short_path(
            intent.raw_query,
            workflow_template_id=getattr(intent, "workflow_template_id", None),
        )
        if route is None:
            return None

        kind, params = route
        middle = getattr(getattr(agent, "state", None), "middle_context", None)
        working = (
            (middle.get("globex_context") or {}).get("working")
            if isinstance(middle, dict)
            else None
        ) or {}

        with bind_workflow_observer(event_observer):
            emit_reply_start(
                session_id=intent.shopping_session_id,
                reply_id=reply_id or uuid.uuid4().hex,
                name=getattr(agent, "name", "commerce_concierge"),
            )
            if kind == "automation_template":
                return await self._automation_runner.execute(
                    template_id=params["template_id"],
                    buyer_id=intent.buyer_id,
                    session_id=intent.shopping_session_id,
                    locale=intent.locale,
                    currency=intent.currency,
                    working=working,
                    trade_state=trade_state,
                )

            if kind == "order_query":
                state = await self._order_graph.ainvoke(
                    {
                        "buyer_id": intent.buyer_id,
                        "session_id": intent.shopping_session_id,
                        "order_id": params["order_id"],
                    }
                )
                return state.get("summary") or None

            _, ship_to, _ = _read_working_budget_and_destination(
                working,
                default_currency=intent.currency,
            )
            state = await self._compare_graph.ainvoke(
                {
                    "buyer_id": intent.buyer_id,
                    "session_id": intent.shopping_session_id,
                    "locale": intent.locale,
                    "currency": intent.currency,
                    "ship_to": ship_to,
                    "identifiers": params["identifiers"],
                }
            )
            return state.get("summary") or None
