"""确定性短路径与工作流路由专项评测：验证零模型调用、AG-UI 工具事件与可选真实 Agent 对照收益。"""
from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from ag_ui.core import (
    RunAgentInput,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)

from app.application.agents.ag_ui_adapter import AGUIRunAdapter
from app.application.agents.main_agent import MainAgentFactory
from app.application.agents.orchestrator import MainAgentOrchestrator, SubmitIntentInput
from app.application.agents.search_agent import SearchAgentFactory
from app.application.agents.trade_agent import TradeAgentFactory
from app.application.automation import TEMPLATES
from app.application.harness.assertions import SequencingTracker
from app.application.usecases.catalog_search import CatalogSearchUseCase
from app.application.usecases.confirmation_service import ConfirmationService
from app.application.usecases.order_usecases import (
    CancelOrderUseCase,
    OrderItemInput,
    PlaceOrderUseCase,
    QueryOrderUseCase,
)
from app.application.workflows import ShortPathWorkflowRouter
from app.domain.buyer.preference import BuyerPreference
from app.domain.catalog.product_search_spec import ProductSearchSpec
from app.domain.order.address import Address
from app.infrastructure.agent_types import AgentState, UserMsg
from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
from app.infrastructure.context_usage import context_usage_sink
from app.infrastructure.eventbus import TradeEventBus, observe_run_events
from app.infrastructure.persistence.context_evidence import ContextEvidenceStore
from app.infrastructure.persistence.in_memory_repositories import InMemoryProductRepository
from app.infrastructure.persistence.json_file_stores import JsonFilePreferenceStore
from app.infrastructure.persistence.sql.repositories import bootstrap_schema, create_engine
from app.infrastructure.persistence.sql.trade_store import SqlTradeStore
from app.infrastructure.resilience import CircuitBreakerRegistry
from app.infrastructure.settings import load_settings
from app.infrastructure.throttle import GatewayThrottle
from scripts.eval.harness.contracts import assert_output_path, source_manifest, write_json


class _NoKnowledge:
    async def retrieve(self, *args, **kwargs):
        return []


class _StaticSessions:
    def __init__(self, agent_factory) -> None:
        self._factory = agent_factory
        self._agents: dict[str, Any] = {}

    async def get_or_create(self, session_id: str, **kwargs):
        if session_id not in self._agents:
            self._agents[session_id] = self._factory()
        return self._agents[session_id]

    async def persist(self, session_id: str) -> bool:
        return True

    async def invalidate(self, session_id: str) -> None:
        self._agents.pop(session_id, None)


class _GuardOnlyAgent:
    name = "commerce_concierge"

    def __init__(self, *, allow_fallback_reply: bool = False) -> None:
        self.state = AgentState()
        self._allow_fallback_reply = allow_fallback_reply
        self.fallback_called = False

    async def reply_stream(self, *args, **kwargs):
        self.fallback_called = True
        if not self._allow_fallback_reply:
            raise AssertionError("确定性短路径不得调用 MainAgent.reply_stream")
        from app.infrastructure.agent_types import (
            AssistantMsg,
            ReplyEndEvent,
            ReplyFinishedReason,
            TextBlock,
            TextBlockDeltaEvent,
            TextBlockEndEvent,
            TextBlockStartEvent,
        )

        text = "已转交主 Agent 处理复杂多意图需求。"
        yield TextBlockStartEvent(reply_id="r-fb", block_id="b-fb")
        yield TextBlockDeltaEvent(reply_id="r-fb", block_id="b-fb", delta=text)
        yield TextBlockEndEvent(reply_id="r-fb", block_id="b-fb", text=text)
        msg = AssistantMsg(self.name, [TextBlock(text=text)])
        yield ReplyEndEvent(reply_id="r-fb", finished_reason=ReplyFinishedReason.STOP, final_msg=msg)
        yield msg


def _ag_ui_request(session_id: str, run_id: str, query: str) -> RunAgentInput:
    return RunAgentInput.model_validate(
        {
            "threadId": session_id,
            "runId": run_id,
            "state": {},
            "messages": [{"id": f"msg-{run_id}", "role": "user", "content": query}],
            "tools": [],
            "context": [],
            "forwardedProps": {},
        }
    )


async def _seed_order(confirmations: ConfirmationService, buyer_id: str, session_id: str) -> str:
    addr = Address(
        recipient_name="评测买家",
        country="CN",
        state="Shanghai",
        city="Shanghai",
        address_line="Benchmark Rd 1",
        postal_code="200000",
        phone="13800138000",
    )
    prep = await confirmations.prepare_order(
        buyer_id,
        session_id,
        [OrderItemInput("P1001", "P1001-S1", 1)],
        addr,
    )
    conf = prep["confirmation"]
    resolved = await confirmations.resolve(
        conf["confirmation_id"],
        buyer_id,
        session_id,
        conf["snapshot_hash"],
        True,
    )
    return resolved["confirmation"]["result"]["order_id"]


def _usage_totals(samples: list[dict[str, Any]]) -> dict[str, int]:
    in_tok = sum(int(s.get("input_tokens") or 0) for s in samples)
    out_tok = sum(int(s.get("output_tokens") or 0) for s in samples)
    return {
        "model_calls": len(samples),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
    }


async def run_workflow_benchmark(
    output: Path,
    *,
    live_baseline: bool = False,
) -> dict[str, Any]:
    """在真实 Orchestrator + ShortPathWorkflowRouter + AGUIRunAdapter 链路上量化短路径收益。"""
    output = assert_output_path(output)
    output.mkdir(parents=True)
    work = output / "isolated"
    work.mkdir()

    async with AsyncExitStack() as resources:
        engine = create_engine(f"sqlite+aiosqlite:///{work / 'workflow_bench.db'}")
        resources.push_async_callback(engine.dispose)
        await bootstrap_schema(engine)
        store = SqlTradeStore(engine)
        repo = InMemoryProductRepository()
        await store.initialize_inventory(await repo.list_all())
        repo.bind_inventory(store.get_inventory)

        bus = TradeEventBus()
        confirmations = ConfirmationService(repo, store, bus=bus)
        evidence = ContextEvidenceStore(work / "evidence.db")
        prefs = JsonFilePreferenceStore(work)
        await prefs.append(BuyerPreference(buyer_id="bench-buyer", kind="dislike", statement="不要金属"))
        await prefs.append(BuyerPreference(buyer_id="bench-buyer", kind="like", statement="喜欢轻便通勤"))

        catalog_uc = CatalogSearchUseCase(repo)
        query_uc = QueryOrderUseCase(store)
        place_uc = PlaceOrderUseCase(confirmations)
        cancel_uc = CancelOrderUseCase(confirmations)
        seq = SequencingTracker()

        router = ShortPathWorkflowRouter(
            catalog_search=catalog_uc,
            query_order=query_uc,
            preference_store=prefs,
            bus=bus,
            evidence_store=evidence,
            sequencing_tracker=seq,
        )

        order_id = await _seed_order(confirmations, "bench-buyer", "bench-sess-order")
        tmpl_by_id = {t["id"]: t["prompt"] for t in TEMPLATES}

        async def _prepare_compare_context(session_id: str, agent_obj: Any) -> None:
            found = await catalog_uc.execute(
                ProductSearchSpec(
                    normalized_query="P1001",
                    ship_to="CN",
                    target_currency="CNY",
                    top_k=1,
                )
            )
            await evidence.save("bench-buyer", session_id, "display_batch", {"hits": found.get("hits") or []})
            agent_obj.state.middle_context["globex_context"] = {
                "working": {
                    "constraints": {
                        "budget": {"value": "500", "currency": "CNY", "source": "预算500元", "message_id": "m0"},
                        "destination": {"value": "CN", "source": "寄到中国", "message_id": "m0"},
                    },
                    "selected": ["P1001"],
                    "excluded": [],
                }
            }

        routed_cases: list[dict[str, Any]] = [
            {
                "id": "shortpath-order-query",
                "title": "短路径单订单状态查询",
                "session_id": "bench-sess-order",
                "query": f"查一下订单 {order_id} 的状态",
                "workflow_template_id": None,
                "expect_tool": "query_order_tool",
                "expect_substrings": [order_id],
                "setup_compare_ctx": False,
            },
            {
                "id": "shortpath-product-compare",
                "title": "短路径双商品对比",
                "session_id": "bench-sess-compare",
                "query": "对比一下 P1001-S2 和 P1003-S1",
                "workflow_template_id": None,
                "expect_tool": "product_search_tool",
                "expect_substrings": ["P1001", "P1003"],
                "setup_compare_ctx": False,
            },
            {
                "id": "automation-weekly-picks",
                "title": "内置自动化模板 weekly-picks",
                "session_id": "bench-sess-picks",
                "query": tmpl_by_id["weekly-picks"],
                "workflow_template_id": "weekly-picks",
                "expect_tool": "product_search_tool",
                "expect_substrings": ["每周通勤好物"],
                "setup_compare_ctx": False,
            },
            {
                "id": "automation-compare",
                "title": "内置自动化模板 compare",
                "session_id": "bench-sess-auto-cmp",
                "query": tmpl_by_id["compare"],
                "workflow_template_id": "compare",
                "expect_tool": "product_search_tool",
                "expect_substrings": ["P1001"],
                "setup_compare_ctx": True,
            },
            {
                "id": "automation-review",
                "title": "内置自动化模板 review",
                "session_id": "bench-sess-review",
                "query": tmpl_by_id["review"],
                "workflow_template_id": "review",
                "expect_tool": None,
                "expect_substrings": ["选购进展复盘", "budget=500 CNY"],
                "setup_compare_ctx": True,
            },
        ]

        wf_sessions = _StaticSessions(lambda: _GuardOnlyAgent(allow_fallback_reply=False))
        wf_orchestrator = MainAgentOrchestrator(
            wf_sessions,
            bus,
            prefs,
            sequencing_tracker=seq,
            evidence_store=evidence,
            workflow_router=router,
        )

        rows: list[dict[str, Any]] = []
        for case in routed_cases:
            samples: list[dict[str, Any]] = []
            sink_token = context_usage_sink.set(samples.append)
            ag_events: list[Any] = []
            try:
                agent_obj = await wf_sessions.get_or_create(case["session_id"])
                if case["setup_compare_ctx"]:
                    await _prepare_compare_context(case["session_id"], agent_obj)
                adapter = AGUIRunAdapter(
                    _ag_ui_request(case["session_id"], f"wf-{case['id']}", case["query"]),
                    ag_events.append,
                )
                adapter.start()
                started = time.monotonic()
                with observe_run_events(adapter.on_trade_event):
                    out = await wf_orchestrator.handle_intent(
                        SubmitIntentInput(
                            case["session_id"],
                            "bench-buyer",
                            "zh-CN",
                            "CNY",
                            case["query"],
                            workflow_template_id=case["workflow_template_id"],
                        ),
                        event_observer=adapter.on_agent_event,
                        use_semantic_cache=False,
                    )
                elapsed_ms = round((time.monotonic() - started) * 1000, 2)
                adapter.finish(out.final_text)
            finally:
                context_usage_sink.reset(sink_token)

            usage = _usage_totals(samples)
            tool_starts = [e for e in ag_events if isinstance(e, ToolCallStartEvent)]
            tool_args = [e for e in ag_events if isinstance(e, ToolCallArgsEvent)]
            tool_ends = [e for e in ag_events if isinstance(e, ToolCallEndEvent)]
            tool_results = [e for e in ag_events if isinstance(e, ToolCallResultEvent)]
            tool_activities = [a for a in adapter.state["activities"] if a.get("kind") == "tool"]

            expect_tool = case["expect_tool"]
            ag_ui_tool_ok = (
                bool(tool_starts)
                and len(tool_starts) == len(tool_args) == len(tool_ends) == len(tool_results)
                and all(e.tool_call_name == expect_tool for e in tool_starts)
                and all(
                    a.get("status") == "completed" and a.get("inputSummary") and a.get("resultSummary")
                    for a in tool_activities
                )
                if expect_tool
                else len(tool_starts) == 0
            )
            facts_ok = out.error is None and all(sub in out.final_text for sub in case["expect_substrings"])
            passed = facts_ok and usage["model_calls"] == 0 and ag_ui_tool_ok
            rows.append(
                {
                    "case_id": case["id"],
                    "title": case["title"],
                    "kind": "routed_workflow",
                    "workflow": {
                        "elapsed_ms": elapsed_ms,
                        **usage,
                        "ag_ui_tool_calls": len(tool_starts),
                        "ag_ui_tool_ok": ag_ui_tool_ok,
                        "facts_ok": facts_ok,
                        "passed": passed,
                        "error": out.error,
                    },
                }
            )

        # 6. 验证 TradeWorkflowRunner 先查单再取消（零模型调用）
        cancel_order_id = await _seed_order(confirmations, "bench-buyer", "bench-sess-trade")
        settings = load_settings(require_llm_key=False)
        settings = replace(settings, data_dir=work, semantic_cache_enabled=False, harness_enabled=True)
        circuit = CircuitBreakerRegistry(failure_threshold=3, reset_seconds=30)
        throttle = GatewayThrottle(1, 0)
        trade_factory = TradeAgentFactory(
            settings,
            place_uc,
            query_uc,
            cancel_uc,
            bus,
            circuit,
            throttle,
        )
        trade_runner = trade_factory.build()
        trade_samples: list[dict[str, Any]] = []
        sink_token = context_usage_sink.set(trade_samples.append)
        ctx_token = ShoppingContext.set(ShoppingContextSnapshot("bench-sess-trade", "bench-buyer", "zh-CN", "CNY"))
        try:
            started = time.monotonic()
            cancel_msg = await trade_runner.reply(
                [UserMsg("commerce_concierge", f"取消订单 {cancel_order_id}，原因：临时改期")]
            )
            trade_elapsed_ms = round((time.monotonic() - started) * 1000, 2)
        finally:
            ShoppingContext.reset(ctx_token)
            context_usage_sink.reset(sink_token)
        trade_usage = _usage_totals(trade_samples)
        trade_ok = (
            "取消确认卡" in cancel_msg.get_text_content()
            and trade_usage["model_calls"] == 0
            and trade_runner._model_uninitialized is True
        )
        rows.append(
            {
                "case_id": "trade-workflow-cancel",
                "title": "TradeWorkflowRunner 强制先查后取消",
                "kind": "trade_workflow",
                "workflow": {
                    "elapsed_ms": trade_elapsed_ms,
                    **trade_usage,
                    "ag_ui_tool_calls": 0,
                    "ag_ui_tool_ok": True,
                    "facts_ok": "取消确认卡" in cancel_msg.get_text_content(),
                    "passed": trade_ok,
                    "error": None,
                },
            }
        )

        # 7. 验证复合约束/关税问句不被误截（必须透传给 MainAgent）
        guard_agent = _GuardOnlyAgent(allow_fallback_reply=True)
        guard_sessions = _StaticSessions(lambda: guard_agent)
        guard_orch = MainAgentOrchestrator(
            guard_sessions,
            bus,
            prefs,
            sequencing_tracker=seq,
            evidence_store=evidence,
            workflow_router=router,
        )
        started = time.monotonic()
        guard_out = await guard_orch.handle_intent(
            SubmitIntentInput(
                "bench-sess-guard",
                "bench-buyer",
                "zh-CN",
                "CNY",
                "对比 P1001 和 P1003 顺便告诉我寄到中国要交多少关税",
            ),
            use_semantic_cache=False,
        )
        guard_elapsed_ms = round((time.monotonic() - started) * 1000, 2)
        guard_ok = guard_agent.fallback_called is True and guard_out.error is None
        rows.append(
            {
                "case_id": "shortpath-guard-passthrough",
                "title": "复杂混合意图安全透传给 MainAgent",
                "kind": "guard_passthrough",
                "workflow": {
                    "elapsed_ms": guard_elapsed_ms,
                    "model_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "ag_ui_tool_calls": 0,
                    "ag_ui_tool_ok": True,
                    "facts_ok": guard_ok,
                    "passed": guard_ok,
                    "error": guard_out.error,
                },
            }
        )

        # 可选：在真实 LLM 网关上用 workflow_router=None 跑同一批用户可路由场景做实测对比
        live_summary: dict[str, Any] | None = None
        if live_baseline:
            live_settings = load_settings(require_llm_key=True)
            live_settings = replace(
                live_settings,
                data_dir=work / "live",
                semantic_cache_enabled=False,
                llm_fallback_model="",
                llm_max_retries=0,
                llm_min_interval_seconds=2,
                llm_max_concurrency=1,
                harness_enabled=True,
                otlp_endpoint="",
                otlp_traces_endpoint="",
            )
            live_throttle = GatewayThrottle(1, 2)
            live_search = SearchAgentFactory(live_settings, catalog_uc, bus, _NoKnowledge(), circuit, live_throttle)
            live_trade = TradeAgentFactory(live_settings, place_uc, query_uc, cancel_uc, bus, circuit, live_throttle)
            live_factory = MainAgentFactory(
                live_settings,
                live_search,
                live_trade,
                bus,
                prefs,
                circuit,
                live_throttle,
            )

            def _build_live_agent():
                built = live_factory.build()
                built.model.parameters.temperature = 0
                built.model.parameters.max_tokens = 1024
                resources.push_async_callback(built.model.client.close)
                return built

            live_sessions = _StaticSessions(_build_live_agent)
            live_orch = MainAgentOrchestrator(
                live_sessions,
                bus,
                prefs,
                sequencing_tracker=SequencingTracker(),
                evidence_store=evidence,
                workflow_router=None,
            )
            agent_total_ms = 0.0
            wf_total_ms = 0.0
            agent_total_tokens = 0
            agent_total_calls = 0
            for idx, case in enumerate(routed_cases):
                live_sid = f"live-{case['session_id']}"
                if case["id"] == "shortpath-order-query":
                    live_order_id = await _seed_order(confirmations, "bench-buyer", live_sid)
                    live_query = f"查一下订单 {live_order_id} 的状态"
                    live_subs = [live_order_id]
                else:
                    live_query = case["query"]
                    live_subs = case["expect_substrings"]
                agent_obj = await live_sessions.get_or_create(live_sid)
                if case["setup_compare_ctx"]:
                    await _prepare_compare_context(live_sid, agent_obj)
                live_samples: list[dict[str, Any]] = []
                sink_token = context_usage_sink.set(live_samples.append)
                try:
                    started = time.monotonic()
                    live_out = await live_orch.handle_intent(
                        SubmitIntentInput(
                            live_sid,
                            "bench-buyer",
                            "zh-CN",
                            "CNY",
                            live_query,
                            workflow_template_id=case["workflow_template_id"],
                        ),
                        use_semantic_cache=False,
                    )
                    live_ms = round((time.monotonic() - started) * 1000, 2)
                finally:
                    context_usage_sink.reset(sink_token)
                live_usage = _usage_totals(live_samples)
                wf_ms = rows[idx]["workflow"]["elapsed_ms"]
                speedup = round(live_ms / wf_ms, 1) if wf_ms > 0 else None
                rows[idx]["agent_baseline"] = {
                    "elapsed_ms": live_ms,
                    **live_usage,
                    "facts_ok": live_out.error is None and any(sub in live_out.final_text for sub in live_subs),
                    "error": live_out.error,
                    "speedup_x": speedup,
                    "token_reduction_pct": 100.0 if live_usage["total_tokens"] > 0 else 0.0,
                }
                agent_total_ms += live_ms
                wf_total_ms += wf_ms
                agent_total_tokens += live_usage["total_tokens"]
                agent_total_calls += live_usage["model_calls"]
            live_summary = {
                "model": live_settings.llm_model,
                "scenarios": len(routed_cases),
                "agent_total_elapsed_ms": round(agent_total_ms, 2),
                "workflow_total_elapsed_ms": round(wf_total_ms, 2),
                "aggregate_speedup_x": round(agent_total_ms / wf_total_ms, 1) if wf_total_ms > 0 else None,
                "agent_total_model_calls": agent_total_calls,
                "workflow_total_model_calls": 0,
                "agent_total_tokens": agent_total_tokens,
                "workflow_total_tokens": 0,
                "token_reduction_pct": 100.0 if agent_total_tokens > 0 else 0.0,
            }

        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_sha256": source_manifest()["sha256"],
            "live_baseline_enabled": live_baseline,
            "total_cases": len(rows),
            "passed_cases": sum(1 for r in rows if r["workflow"]["passed"]),
            "all_passed": all(r["workflow"]["passed"] for r in rows),
            "live_comparison": live_summary,
            "cases": rows,
        }
        write_json(output / "summary.json", summary)
        lines = [
            "# Workflow 短路径与确定性路由评测报告",
            "",
            f"- 源码指纹：`{summary['source_sha256'][:12]}`",
            f"- 场景通过：{summary['passed_cases']} / {summary['total_cases']}",
        ]
        if live_summary is not None:
            lines.extend(
                [
                    f"- 真实对照模型：`{live_summary['model']}`（同 Orchestrator、同 SQLite 与目录，`workflow_router=None` vs 启用）",
                    f"- 总延迟对照：Agent `{live_summary['agent_total_elapsed_ms']} ms` -> Workflow `{live_summary['workflow_total_elapsed_ms']} ms`（**{live_summary['aggregate_speedup_x']}x**）",
                    f"- 总模型调用与 Token：Agent `{live_summary['agent_total_model_calls']} 次 / {live_summary['agent_total_tokens']} tokens` -> Workflow `0 次 / 0 tokens`（降幅 **{live_summary['token_reduction_pct']}%**）",
                ]
            )
        lines.extend(
            [
                "",
                "| 场景 | Workflow 耗时 (ms) | Workflow 调用 | AG-UI 工具卡 | Agent 对照耗时 (ms) | Agent Token | 加速比 | 结果 |",
                "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in rows:
            wf = row["workflow"]
            ag = row.get("agent_baseline")
            ag_ms = f"{ag['elapsed_ms']}" if ag else "未运行"
            ag_tok = f"{ag['total_tokens']}" if ag else "未运行"
            spd = f"{ag['speedup_x']}x" if ag and ag.get("speedup_x") else "-"
            lines.append(
                f"| `{row['case_id']}` | {wf['elapsed_ms']} | {wf['model_calls']} | "
                f"{'PASS' if wf['ag_ui_tool_ok'] else 'FAIL'} ({wf['ag_ui_tool_calls']}) | "
                f"{ag_ms} | {ag_tok} | {spd} | {'PASS' if wf['passed'] else 'FAIL'} |"
            )
        (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return summary
