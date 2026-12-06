from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Literal, TypedDict
import uuid

from langgraph.graph import END, START, StateGraph

from app.application.harness.assertions import SequencingTracker
from app.application.memory.preference_selector import material_exclusion_tags
from app.application.usecases.catalog_search import CatalogSearchUseCase
from app.application.workflows._events import (
    emit_tool_call_finished,
    emit_tool_call_started,
)
from app.application.workflows.trade_workflow import _PRODUCT_OR_SKU_RE as _ID_RE
from app.domain.buyer.preference import PreferenceStore
from app.domain.catalog.money import SUPPORTED_CURRENCIES
from app.domain.catalog.product_search_spec import ProductSearchSpec
from app.infrastructure.agent_types import ToolResultState
from app.infrastructure.eventbus import TradeEventBus
from app.infrastructure.persistence.context_evidence import ContextEvidenceStore

logger = logging.getLogger(__name__)


class AutomationWorkflowState(TypedDict, total=False):
    template_id: Literal["weekly-picks", "compare", "review"]
    buyer_id: str
    session_id: str
    locale: str
    currency: str
    working: dict[str, Any]
    trade_state: dict[str, Any]
    excluded_materials: tuple[str, ...]
    liked_hints: list[str]
    prior_hits: list[dict[str, Any]]
    target_ids: list[str]
    summary: str


def _extract_preferences(prefs: list[Any]) -> tuple[tuple[str, ...], list[str]]:
    excluded = tuple(material_exclusion_tags(prefs))
    liked: list[str] = []
    for pref in prefs:
        kind = getattr(pref, "kind", None)
        stmt = str(getattr(pref, "statement", "") or "").strip()
        if not stmt:
            continue
        if str(kind).lower() != "dislike":
            liked.append(stmt)
    return excluded, liked[:5]


def _read_working_budget_and_destination(
    working: dict[str, Any],
    *,
    default_budget: float = 500.0,
    default_ship_to: str = "CN",
    default_currency: str = "CNY",
) -> tuple[float, str, str]:
    constraints = working.get("constraints") or {}
    price_max = default_budget
    currency = default_currency
    raw_budget = constraints.get("budget")
    if isinstance(raw_budget, dict):
        raw_ccy = str(raw_budget.get("currency") or "").strip().upper()
        if raw_ccy in SUPPORTED_CURRENCIES:
            currency = raw_ccy
        raw_budget = raw_budget.get("value")
    if raw_budget is None:
        raw_budget = constraints.get("budget_max")
    if raw_budget is not None and not isinstance(raw_budget, bool):
        try:
            parsed = float(raw_budget)
            if parsed > 0:
                price_max = parsed
        except (TypeError, ValueError):
            pass

    raw_dest = constraints.get("destination")
    if isinstance(raw_dest, dict):
        raw_dest = raw_dest.get("value")
    if raw_dest is None:
        raw_dest = constraints.get("ship_to")
    ship_to = str(raw_dest).strip().upper() if isinstance(raw_dest, str) and raw_dest.strip() else default_ship_to
    return price_max, ship_to, currency


def _format_constraint_entry(key: str, raw: Any) -> str:
    if isinstance(raw, dict):
        if raw.get("value") is not None:
            ccy = str(raw.get("currency") or "").strip()
            if ccy and ccy != "待确认":
                return f"{key}={raw['value']} {ccy}"
            return f"{key}={raw['value']}"
        if raw.get("source"):
            return f"{key}={raw['source']}"
        return f"{key}=已记录"
    return f"{key}={raw}"


def _format_landed_suffix(hit: dict[str, Any]) -> str:
    landed = hit.get("landed_price")
    if isinstance(landed, dict) and landed.get("landed_total_major") is not None:
        return f"，含税估价 {landed['landed_total_major']} {landed.get('currency', hit.get('currency', ''))}".rstrip()
    return ""


def _format_hit_line(hit: dict[str, Any]) -> str:
    pid = hit.get("product_id", "")
    title = hit.get("title", "")
    sku_id = hit.get("default_sku_id", "")
    skus = hit.get("skus") or []
    chosen = next((s for s in skus if s.get("sku_id") == sku_id), skus[0] if skus else {})
    spec = chosen.get("spec", "")
    price = hit.get("price_major", chosen.get("price_major", "未知"))
    currency = hit.get("currency", chosen.get("currency", "CNY"))
    stock = chosen.get("stock", "未知")
    mats = "、".join(hit.get("material_tags") or ())
    mat_suffix = f"，材质 {mats}" if mats else ""
    landed_suffix = _format_landed_suffix(hit)
    return f"- `{pid}`（{sku_id or '默认规格'}）{title}：规格 {spec or '标准'}，当前价 {price} {currency}{landed_suffix}，库存 {stock}{mat_suffix}"


class AutomationWorkflowRunner:
    def __init__(
        self,
        *,
        catalog_search: CatalogSearchUseCase,
        preference_store: PreferenceStore,
        bus: TradeEventBus,
        evidence_store: ContextEvidenceStore | None = None,
        sequencing_tracker: SequencingTracker | None = None,
    ) -> None:
        self._catalog_search = catalog_search
        self._preference_store = preference_store
        self._bus = bus
        self._evidence_store = evidence_store
        self._sequencing = sequencing_tracker
        self._graph = self._compile_graph()

    def _compile_graph(self):
        graph = StateGraph(AutomationWorkflowState)
        graph.add_node("load_context", self._node_load_context)
        graph.add_node("run_weekly_picks", self._node_weekly_picks)
        graph.add_node("run_compare", self._node_compare)
        graph.add_node("run_review", self._node_review)

        graph.add_edge(START, "load_context")
        graph.add_conditional_edges(
            "load_context",
            self._route_after_load,
            {
                "weekly-picks": "run_weekly_picks",
                "compare": "run_compare",
                "review": "run_review",
            },
        )
        graph.add_edge("run_weekly_picks", END)
        graph.add_edge("run_compare", END)
        graph.add_edge("run_review", END)
        return graph.compile()

    @staticmethod
    def _route_after_load(state: AutomationWorkflowState) -> str:
        if state["template_id"] == "compare" and not state.get("target_ids"):
            return "weekly-picks"
        return state["template_id"]

    async def _node_load_context(self, state: AutomationWorkflowState) -> dict[str, Any]:
        buyer_id = state["buyer_id"]
        session_id = state["session_id"]
        prefs = []
        try:
            prefs = await self._preference_store.list_by_buyer(buyer_id)
        except Exception as err:
            logger.warning("自动化工作流读取买家偏好失败（%s）：%s", buyer_id, type(err).__name__)
            prefs = []
        excluded, liked = _extract_preferences(prefs)

        prior_hits: list[dict[str, Any]] = []
        if self._evidence_store is not None:
            try:
                batches = await self._evidence_store.search(
                    buyer_id,
                    session_id,
                    kind="display_batch",
                    limit=1,
                )
                if batches:
                    data = batches[0].get("data") or {}
                    prior_hits = [h for h in (data.get("hits") or []) if isinstance(h, dict)]
            except Exception as err:
                logger.warning("自动化工作流读取历史展示批次失败（%s）：%s", session_id, type(err).__name__)
                prior_hits = []

        working = state.get("working") or {}
        excluded_ids = {str(x).upper() for x in (working.get("excluded") or ())}
        selected_ids = [
            m.upper()
            for raw in (working.get("selected") or ())
            for m in _ID_RE.findall(str(raw))
            if m.upper() not in excluded_ids
        ]
        target_ids = list(dict.fromkeys(selected_ids))
        if not target_ids and prior_hits:
            target_ids = [
                str(h["product_id"]).upper()
                for h in prior_hits
                if h.get("product_id") and str(h["product_id"]).upper() not in excluded_ids
            ][:5]

        return {
            "excluded_materials": excluded,
            "liked_hints": liked,
            "prior_hits": prior_hits,
            "target_ids": target_ids,
        }

    async def _publish_search_result(
        self,
        buyer_id: str,
        session_id: str,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        payload = {
            **result,
            "observed_at": result.get("observed_at") or datetime.now(timezone.utc).isoformat(),
        }
        if self._evidence_store is not None and not payload.get("result_ref"):
            payload["result_ref"] = await self._evidence_store.save(
                buyer_id,
                session_id,
                "products",
                payload,
            )
        self._bus.publish(
            session_id,
            "tool.result",
            {"tool": "product_search_tool", **payload},
        )
        if payload.get("hits") and self._sequencing is not None:
            self._sequencing.record(session_id, "product_search_tool")
        return payload

    async def _node_weekly_picks(self, state: AutomationWorkflowState) -> dict[str, Any]:
        working = state.get("working") or {}
        price_max, ship_to, target_currency = _read_working_budget_and_destination(
            working,
            default_currency=state.get("currency", "CNY"),
        )
        spec = ProductSearchSpec(
            normalized_query="日常通勤 轻便 双肩包",
            product_type="背包",
            ship_to=ship_to,
            locale=state.get("locale", "zh-CN"),
            target_currency=target_currency,
            price_max_major=price_max,
            top_k=8,
            prefer_lightweight=True,
            excluded_material_tags=state.get("excluded_materials", ()),
        )
        call_id = f"wf-picks-{uuid.uuid4().hex[:12]}"
        self._bus.publish(
            state["session_id"],
            "tool.invoke",
            {"tool": "product_search_tool", "normalized_query": spec.normalized_query, "ship_to": ship_to},
        )
        emit_tool_call_started(
            call_id=call_id,
            tool_name="product_search_tool",
            args={
                "ship_to": ship_to,
                "target_currency": target_currency,
                "price_max_major": price_max,
                "top_k": 8,
            },
        )
        try:
            result = await self._catalog_search.execute(spec)
        except Exception as err:
            emit_tool_call_finished(
                call_id=call_id,
                tool_name="product_search_tool",
                payload={"error": str(err)},
                state=ToolResultState.ERROR,
            )
            raise
        excluded_ids = {str(x).upper() for x in (working.get("excluded") or ())}
        raw_hits = list(result.get("hits") or ())
        hits = [
            h
            for h in raw_hits
            if str(h.get("product_id", "")).upper() not in excluded_ids
            and str(h.get("default_sku_id", "")).upper() not in excluded_ids
        ]
        filtered_result = {**result, "hits": hits, "hit_count": len(hits)}
        published = await self._publish_search_result(state["buyer_id"], state["session_id"], filtered_result)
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
                "recall_strategy": published.get("recall_strategy", ""),
                "result_ref": published.get("result_ref"),
            },
            state=ToolResultState.SUCCESS,
        )
        if not hits:
            excl_note = (
                f"（已排除材质：{', '.join(spec.excluded_material_tags)}）"
                if spec.excluded_material_tags
                else ""
            )
            return {
                "summary": f"本次定时选购（每周通勤好物）在单件 {price_max:g} {spec.target_currency} 预算、收货地 {ship_to}{excl_note}及现有排除条件下暂无满足条件的候选商品。",
            }
        lines = [
            f"### 每周通勤好物（确定性核验 · 共 {len(hits)} 件候选）",
            f"筛选条件：收货地 {ship_to}，单件预算上限 {price_max:g} {spec.target_currency}"
            + (f"，排除材质：{', '.join(spec.excluded_material_tags)}" if spec.excluded_material_tags else ""),
        ]
        if state.get("liked_hints"):
            lines.append("参考长期偏好：" + "；".join(state["liked_hints"]))
        lines.extend(_format_hit_line(hit) for hit in hits)
        lines.append("\n注：以上价格与库存为本次实时目录核验结果，运费和税费另列，未代为下单。")
        return {"summary": "\n".join(lines)}

    async def _node_compare(self, state: AutomationWorkflowState) -> dict[str, Any]:
        working = state.get("working") or {}
        prior_by_pid = {
            str(h.get("product_id", "")).upper(): h
            for h in (state.get("prior_hits") or ())
            if h.get("product_id")
        }
        target_ids = list(state.get("target_ids") or ())

        _, ship_to, currency = _read_working_budget_and_destination(
            working,
            default_currency=state.get("currency", "CNY"),
        )
        locale = state.get("locale", "zh-CN")

        async def _lookup(identifier: str) -> list[dict[str, Any]]:
            call_id = f"wf-cmp-{uuid.uuid4().hex[:12]}"
            id_key = "sku_id" if "-S" in identifier.upper() else "product_id"
            self._bus.publish(
                state["session_id"],
                "tool.invoke",
                {"tool": "product_search_tool", "normalized_query": identifier, "ship_to": ship_to},
            )
            emit_tool_call_started(
                call_id=call_id,
                tool_name="product_search_tool",
                args={
                    id_key: identifier.upper(),
                    "ship_to": ship_to,
                    "target_currency": currency,
                    "top_k": 1,
                },
            )
            spec = ProductSearchSpec(
                normalized_query=identifier,
                ship_to=ship_to,
                locale=locale,
                target_currency=currency,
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
            found = list(res.get("hits") or ())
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
                        for h in found
                    ],
                    "hit_count": len(found),
                    "recall_strategy": res.get("recall_strategy", ""),
                },
                state=ToolResultState.SUCCESS,
            )
            return found

        batches = await asyncio.gather(*(_lookup(ident) for ident in target_ids))
        refreshed: list[dict[str, Any]] = [hit for batch in batches for hit in batch]
        combined_payload = {
            "recall_strategy": "exact_id_lookup",
            "query_conditions": {"requested_identifiers": target_ids, "ship_to": ship_to, "currency": currency},
            "hits": refreshed,
            "hit_count": len(refreshed),
            "total_candidates": len(refreshed),
            "requested_identifiers": target_ids,
        }
        await self._publish_search_result(state["buyer_id"], state["session_id"], combined_payload)

        if not refreshed:
            return {
                "summary": f"未能重新核验候选 {', '.join(target_ids)} 的当前价格与库存（可能已下架或不支持发往 {ship_to}）。不代为下单。",
            }

        lines = [
            f"### 候选实时价格与库存复核（共 {len(refreshed)} 件）",
            "| 商品 ID / SKU | 规格 | 当前价 | 较上次变化 | 当前库存 |",
            "| --- | --- | --- | --- | --- |",
        ]
        matched_ids: set[str] = set()
        for hit in refreshed:
            pid = str(hit.get("product_id", "")).upper()
            sku_id = str(hit.get("default_sku_id", "")).upper()
            matched_ids.add(pid)
            if sku_id:
                matched_ids.add(sku_id)
            skus = hit.get("skus") or []
            chosen = next((s for s in skus if str(s.get("sku_id", "")).upper() == sku_id), skus[0] if skus else {})
            curr_price = hit.get("price_major", chosen.get("price_major"))
            curr_ccy = str(hit.get("currency") or chosen.get("currency") or currency).upper()
            curr_stock = chosen.get("stock", "未知")
            prev = prior_by_pid.get(pid)
            delta_text = "首次核验"
            if prev is not None:
                prev_price = prev.get("price_major")
                prev_ccy = str(prev.get("currency") or "").upper()
                prev_sku = str(prev.get("default_sku_id") or "").upper()
                same_sku = not prev_sku or not sku_id or prev_sku == sku_id
                if (
                    prev_ccy == curr_ccy
                    and same_sku
                    and isinstance(prev_price, (int, float))
                    and not isinstance(prev_price, bool)
                    and isinstance(curr_price, (int, float))
                    and not isinstance(curr_price, bool)
                ):
                    diff = round(curr_price - prev_price, 2)
                    delta_text = "持平" if diff == 0 else (f"+{diff:g}" if diff > 0 else f"{diff:g}")
                else:
                    delta_text = "币种或规格变化，请核对"
            price_col = f"{curr_price} {curr_ccy}{_format_landed_suffix(hit)}"
            id_col = f"`{pid}` / `{sku_id}`" if sku_id else f"`{pid}`"
            lines.append(
                f"| {id_col} | {chosen.get('spec') or '标准'} | {price_col} | {delta_text} | {curr_stock} |"
            )
        missing = [ident for ident in target_ids if ident.upper() not in matched_ids]
        if missing:
            lines.append(f"\n未核验到可售记录：{', '.join(missing)}（可能已下架或不支持发往 {ship_to}）。")
        lines.append("\n注：以上数据来自本次实时目录核验；未代为下单。")
        return {"summary": "\n".join(lines)}

    def _node_review(self, state: AutomationWorkflowState) -> dict[str, Any]:
        working = state.get("working") or {}
        constraints = working.get("constraints") or {}
        selected = working.get("selected") or []
        excluded = working.get("excluded") or []
        pending = working.get("pending") or []
        prior_hits = state.get("prior_hits") or []
        trade_state = state.get("trade_state") or {}

        lines = ["### 选购进展复盘（确定性整理）"]
        if constraints:
            parts = [_format_constraint_entry(k, v) for k, v in constraints.items()]
            lines.append("- 已确定需求：" + "，".join(parts))
        else:
            lines.append("- 已确定需求：当前会话尚未记录结构化约束。")
        lines.append("- 保留/已选候选：" + ("、".join(str(x) for x in selected) if selected else "暂无"))
        lines.append("- 已排除候选：" + ("、".join(str(x) for x in excluded) if excluded else "暂无"))
        if prior_hits:
            hist_ids = [f"`{h.get('product_id')}`（历史观察价 {h.get('price_major')} {h.get('currency', '')}）" for h in prior_hits[:6]]
            lines.append("- 最近展示批次（历史观察，非当前实时报价）：" + "；".join(hist_ids))
        if pending:
            lines.append("- 仍需确认：" + "；".join(str(x) for x in pending))
        if trade_state.get("pending_confirmations"):
            lines.append(f"- 待处理交易确认：{len(trade_state['pending_confirmations'])} 笔")
        if trade_state.get("orders"):
            lines.append(f"- 已有意向订单：{len(trade_state['orders'])} 笔")
        lines.append("\n注：历史观察价不可当作最新报价，下单前须重新核验当前价格与库存。")
        return {"summary": "\n".join(lines)}

    async def execute(
        self,
        *,
        template_id: Literal["weekly-picks", "compare", "review"],
        buyer_id: str,
        session_id: str,
        locale: str,
        currency: str,
        working: dict[str, Any] | None = None,
        trade_state: dict[str, Any] | None = None,
    ) -> str:
        final_state = await self._graph.ainvoke(
            {
                "template_id": template_id,
                "buyer_id": buyer_id,
                "session_id": session_id,
                "locale": locale,
                "currency": currency,
                "working": dict(working or {}),
                "trade_state": dict(trade_state or {}),
            }
        )
        return str(final_state.get("summary") or "")
