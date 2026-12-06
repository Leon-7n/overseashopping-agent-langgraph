# -*- coding: utf-8 -*-
"""task_dispatch 工具

SubAgent as Tool 的调度工具——MainAgent 调它意味着"派一个专家子 Agent 去执行这段 demands"。
通过 LangGraph 运行时的 FunctionTool 包装独立子 Agent 状态图，实现同等派发语义。

子 Agent 每次调度新建实例（独立 AgentState = 上下文隔离），只把最终结论回传给 MainAgent，
中间的工具调用过程由业务工具自身通过 EventBus 直接上报前端。

真并行：本工具注册为 is_concurrency_safe，主 Agent 同一轮发起的多个 task_dispatch
会被 LangGraph 运行时批量 asyncio.gather 并发执行；agent.dispatch 事件带 started_at，
完成时另发 tool.result 带 finished_at/elapsed_ms，可从事件流直接判定时间重叠。

买家偏好由**本工具服务端注入**，不依赖主 Agent 把偏好抄进 demands：
    buyer_id 从 ShoppingContext（ContextVar）取，作用域覆盖到 worker.reply()，
    因此子 Agent 无需改签名就能拿到偏好。以前靠提示词要求“demands 必须自包含偏好”
    是**软约束**：模型漏抄就静默降级为无偏好推荐，不报错、无告警。

注意：本模块不能用 `from __future__ import annotations`（LangGraph/LangChain schema 生成依赖运行时注解）。
"""
import contextlib
import logging
import json
import re
import time
from datetime import datetime, timezone
from typing import Literal, Optional

from app.infrastructure.agent_types import Msg, ReplyEndEvent, TextBlock, ToolChunk, ToolResultState, UserMsg

from app.application.agents.model_selection import close_agent_model
from app.application.agents.search_agent import SearchAgentFactory
from app.application.agents.trade_agent import TradeAgentFactory
from app.application.memory.preference_selector import (
    PreferenceSelector,
    render_preference_hint,
)
from app.domain.buyer.preference import PreferenceStore
from app.infrastructure.context import ShoppingContext
from app.infrastructure.eventbus import TradeEventBus, observe_run_events
from app.infrastructure.budget import get_budget, rule_fallback_text
from app.infrastructure.security.output_guard import audit_output

_PRODUCT_ID_RE = re.compile(r"(?<![A-Za-z0-9])P\d+(?:-S\d+)?(?![A-Za-z0-9])")


def _unverified_product_ids(
    *,
    output: str,
    demands: str,
    verified_ids: set[str],
    subagent_type: str,
    tool_errors: list[str],
) -> set[str]:
    mentioned_ids = set(_PRODUCT_ID_RE.findall(output))
    unknown = mentioned_ids - verified_ids
    if subagent_type == "trade_agent" and tool_errors:
        unknown -= set(_PRODUCT_ID_RE.findall(demands))
    return unknown

logger = logging.getLogger(__name__)


def build_task_dispatch_tool(
    search_factory: SearchAgentFactory,
    trade_factory: TradeAgentFactory,
    bus: TradeEventBus,
    preference_store: Optional[PreferenceStore] = None,
    preference_selector: Optional[PreferenceSelector] = None,
    preference_top_k: int = 5,
    subagent_inject: bool = True,
):
    selector = preference_selector or PreferenceSelector()

    async def _preference_hint(subagent_type: str, demands: str):
        """给子 Agent 算出要注入的偏好块；无需注入时返回 None。

        只给 search_agent 注入：trade_agent 只按给定的 product_id/sku_id 执行下单，
        偏好影响不了它的行为，注入纯属白花 token，还会给它多余的发挥空间。
        """
        if not (subagent_inject and preference_store and subagent_type == "search_agent"):
            return None
        snapshot = ShoppingContext.current()
        buyer_id = snapshot.buyer_id if snapshot else ""
        if not buyer_id:
            return None
        try:
            preferences = await preference_store.list_by_buyer(buyer_id)
            selected = await selector.select(preferences, query=demands, top_k=preference_top_k)
        except Exception as err:  # noqa: BLE001 —— 读记忆失败不能让派发挂掉
            logger.warning("子 Agent 偏好注入跳过（读取失败）：%s", err)
            return None
        return render_preference_hint(selected) if selected else None

    async def task_dispatch(
        subagent_type: Literal["search_agent", "trade_agent"],
        demands: str,
    ) -> ToolChunk:
        """调度专家子代理执行子任务，返回子代理的结论（JSON 字符串）。

        仅当子任务满足"可并行 / 需要上下文隔离 / 内部调用链较深"任一条件时使用；
        简单的单步工具调用应自己直接调业务工具完成。
        多个彼此独立的子任务请在同一轮一次性发起多个本工具调用，系统会并发执行。

        Args:
            subagent_type (`str`):
                子代理类型："search_agent"（跨境商品检索专家）或 "trade_agent"（下单交易专家）。
            demands (`str`):
                自包含的自然语言指令，必须包含子代理完成任务所需的全部上下文
                （买家偏好、预算、product_id/sku_id、收货地址等），子代理看不到主对话历史。
        """
        session_id = ShoppingContext.current_session_id()
        budget = get_budget()
        if budget is not None and budget.exhausted:
            return ToolChunk(content=[TextBlock(text=rule_fallback_text())], state=ToolResultState.SUCCESS)
        started_at = datetime.now(timezone.utc).isoformat()
        started_monotonic = time.monotonic()
        bus.publish(
            session_id,
            "agent.dispatch",
            {"agent": subagent_type, "demands": demands, "started_at": started_at},
        )

        if subagent_type == "search_agent":
            worker = search_factory.build()
        elif subagent_type == "trade_agent":
            worker = trade_factory.build()
        else:
            return ToolChunk(
                content=[TextBlock(type="text", text=f"[error] 未知 subagent_type：{subagent_type}")],
                state=ToolResultState.ERROR,
            )

        inputs = [UserMsg("commerce_concierge", demands)]
        hint = await _preference_hint(subagent_type, demands)
        if hint:
            inputs.insert(0, UserMsg("memory_hint", hint))

        evidence_refs, verified_ids, tool_errors = set(), set(), []
        def capture(event):
            if event.shopping_session_id != session_id or event.type != "tool.result" or not isinstance(event.payload, dict):
                return
            payload = event.payload
            if payload.get("error"):
                tool_errors.append(str(payload["error"]))
            if payload.get("result_ref"):
                evidence_refs.add(payload["result_ref"])
            for hit in payload.get("hits", []):
                verified_ids.add(hit["product_id"])
                verified_ids.update(s["sku_id"] for s in hit.get("skus", []))
            for line in [*payload.get("confirmation", {}).get("payload", {}).get("items", []),
                         *payload.get("order", {}).get("lines", [])]:
                verified_ids.update(str(line[key]) for key in ("product_id", "sku_id") if line.get(key))

        worker_failed_reason: str | None = None
        output = ""
        try:
            with observe_run_events(capture):
                if hasattr(worker, "reply_stream"):
                    final_msg: Msg | None = None
                    async with contextlib.aclosing(worker.reply_stream(inputs, yield_final_msg=True)) as stream:
                        async for item in stream:
                            if isinstance(item, Msg):
                                final_msg = item
                            elif isinstance(item, ReplyEndEvent):
                                reason = str(item.finished_reason).lower()
                                if reason in {"error", "exceed_max_iters", "interrupted"}:
                                    worker_failed_reason = reason
                    output = final_msg.get_text_content() or "" if final_msg is not None else ""
                else:
                    reply = await worker.reply(inputs)
                    output = reply.get_text_content() or ""
        finally:
            if not getattr(worker, "_model_uninitialized", False) and getattr(worker, "model", None) is not None:
                await close_agent_model(worker)

        _, output = audit_output(output)
        unknown = _unverified_product_ids(
            output=output,
            demands=demands,
            verified_ids=verified_ids,
            subagent_type=subagent_type,
            tool_errors=tool_errors,
        )

        if worker_failed_reason:
            status = worker_failed_reason
            chunk_state = ToolResultState.ERROR
            summary = output or f"子代理 {subagent_type} 未正常完成（{worker_failed_reason}）。"
        elif unknown:
            status = "unverified"
            chunk_state = ToolResultState.SUCCESS
            summary = "子任务回复包含未能由本轮检索证据核实的商品标识，请使用业务工具复核。"
        else:
            status = "completed"
            chunk_state = ToolResultState.SUCCESS
            summary = output

        decision = {
            "agent": subagent_type,
            "status": status,
            "summary": summary,
            "evidence_refs": sorted(evidence_refs),
            "verified_product_ids": sorted(verified_ids),
            "unverified_product_ids": sorted(unknown),
        }
        bus.publish(
            session_id,
            "tool.result",
            {
                "tool": "task_dispatch",
                "agent": subagent_type,
                "status": status,
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": round((time.monotonic() - started_monotonic) * 1000),
            },
        )
        return ToolChunk(
            content=[TextBlock(type="text", text=json.dumps(decision, ensure_ascii=False))],
            state=chunk_state,
        )

    return task_dispatch
