from __future__ import annotations

import json

import httpx
import pytest

from app.application.agents.main_agent import SessionRegistry
from app.application.agents.orchestrator import MainAgentOrchestrator, SubmitIntentInput
from app.application.agents.permissions import allow_business_tools
from app.application.harness.assertions import SequencingTracker
from app.application.harness.drift_detector import DriftDetector
from app.application.harness.loop_detector import LoopDetector
from app.infrastructure.ag_ui_journal import AGUIJournal
from app.infrastructure.agent_types import (
    AgentState,
    ChatResponse,
    FunctionTool,
    OpenAICredential,
    TextBlock,
    ToolCallBlock,
    ToolChunk,
    Toolkit,
)
from app.infrastructure.context_governance import ContextCapacityError
from app.infrastructure.context_usage import context_usage_sink
from app.infrastructure.eventbus import TradeEventBus
from app.infrastructure.harness_middleware import HarnessToolMiddleware
from app.infrastructure.langgraph_agent import Agent
from app.infrastructure.llm import ThrottledChatModel
from app.infrastructure.model_recovery import IncompleteModelResponse
from app.infrastructure.persistence.sql.repositories import SqlSessionStore, create_engine
from app.infrastructure.security.output_guard import StreamingOutputGuard
from app.infrastructure.throttle import GatewayThrottle
from scripts.eval.export_badcases import export_badcases


class _ScriptModel(ThrottledChatModel):
    def __init__(self, replies: list[ChatResponse]) -> None:
        super().__init__(
            credential=OpenAICredential(api_key="test-key", base_url="http://127.0.0.1:9/v1"),
            model="enterprise-test-model",
            throttle=GatewayThrottle(max_concurrency=4, min_interval_seconds=0),
            max_transient_retries=0,
            max_retries=0,
        )
        self._replies = list(replies)
        self.seen_messages: list[list] = []

    async def _invoke_upstream(self, messages, tools, tool_choice, **kwargs):
        self.seen_messages.append(list(messages))
        return self._replies.pop(0) if self._replies else ChatResponse(content=[TextBlock(text="完成")], is_last=True)


class _EmptyPrefs:
    async def list_by_buyer(self, _buyer_id: str):
        return []


def _make_pod(store: SqlSessionStore, model: _ScriptModel, toolkit: Toolkit, *, drift_interval: int = 3):
    bus = TradeEventBus()
    seq = SequencingTracker()
    loop = LoopDetector()
    drift = DriftDetector(check_interval=drift_interval)
    harness_mw = HarnessToolMiddleware(sequencing=seq, loop_detector=loop, drift_detector=drift, bus=bus)
    wrapped_tools = [
        FunctionTool(
            entry.tool.func,
            name=entry.tool.name,
            is_read_only=entry.tool.is_read_only,
            is_concurrency_safe=entry.tool.is_concurrency_safe,
            middlewares=[harness_mw],
        )
        for entry in toolkit.tools.values()
    ]

    class _Factory:
        def build(self, state: AgentState | None = None):
            return allow_business_tools(
                Agent("main", "规则", model, toolkit=Toolkit(tools=wrapped_tools), state=state),
            )

    sessions = SessionRegistry(_Factory(), store, enforce_owner=True)
    orch = MainAgentOrchestrator(
        sessions,
        bus,
        _EmptyPrefs(),
        sequencing_tracker=seq,
        loop_detector=loop,
        drift_detector=drift,
        observe_drift_in_orchestrator=False,
    )
    return orch, seq, drift, bus


async def test_multipod_sequencing_persists_across_pods_and_blocks_missing_search(tmp_path):
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'pods.db'}")
    store = SqlSessionStore(engine)
    created_orders: list[str] = []

    async def product_search_tool(q: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"hits": [{"product_id": "P1001"}], "recall_strategy": "lexical"}))])

    async def query_order_tool(order_id: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"order_id": order_id, "status": "PAID"}))])

    async def category_insight_tool(q: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"insights": ["耐用帆布"]}))])

    async def create_order_tool(sku_id: str) -> ToolChunk:
        created_orders.append(sku_id)
        return ToolChunk(content=[TextBlock(text=json.dumps({"confirmation_required": True, "confirmation": {"id": "C1"}}))])

    toolkit = Toolkit(
        tools=[
            FunctionTool(product_search_tool, is_read_only=True),
            FunctionTool(query_order_tool, is_read_only=True),
            FunctionTool(category_insight_tool, is_read_only=True),
            FunctionTool(create_order_tool, is_read_only=False),
        ],
    )

    model_a = _ScriptModel([
        ChatResponse(content=[ToolCallBlock(id="c-search", name="product_search_tool", input='{"q":"背包"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="找到 P1001")], is_last=True),
    ])
    model_b = _ScriptModel([
        ChatResponse(content=[ToolCallBlock(id="c-q", name="query_order_tool", input='{"order_id":"O1"}')], is_last=True),
        ChatResponse(content=[ToolCallBlock(id="c-ord", name="create_order_tool", input='{"sku_id":"P1001-S1"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="已准备下单")], is_last=True),
    ])
    model_bad_a = _ScriptModel([
        ChatResponse(content=[ToolCallBlock(id="c-cat", name="category_insight_tool", input='{"q":"背包"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="品类说明")], is_last=True),
    ])
    model_bad_b = _ScriptModel([
        ChatResponse(content=[ToolCallBlock(id="c-ord2", name="create_order_tool", input='{"sku_id":"P9999-S1"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="未搜索被拒绝")], is_last=True),
    ])
    try:
        pod_a, _, _, _ = _make_pod(store, model_a, toolkit)
        pod_b, seq_b, _, _ = _make_pod(store, model_b, toolkit)

        r1 = await pod_a.handle_intent(
            SubmitIntentInput("sess-mp-ok", "buyer-1", "zh-CN", "CNY", "找背包"),
            use_semantic_cache=False,
        )
        assert r1.error is None
        assert seq_b.called("sess-mp-ok") == []

        r2 = await pod_b.handle_intent(
            SubmitIntentInput("sess-mp-ok", "buyer-1", "zh-CN", "CNY", "查订单再下单"),
            fresh_session=True,
            use_semantic_cache=False,
        )
        assert r2.error is None
        assert created_orders == ["P1001-S1"]
        assert "product_search_tool" in seq_b.called("sess-mp-ok")

        bad_a, _, _, _ = _make_pod(store, model_bad_a, toolkit)
        bad_b, _, _, _ = _make_pod(store, model_bad_b, toolkit)
        await bad_a.handle_intent(
            SubmitIntentInput("sess-mp-bad", "buyer-1", "zh-CN", "CNY", "查品类"),
            use_semantic_cache=False,
        )
        await bad_b.handle_intent(
            SubmitIntentInput("sess-mp-bad", "buyer-1", "zh-CN", "CNY", "直接下单"),
            fresh_session=True,
            use_semantic_cache=False,
        )
        assert created_orders == ["P1001-S1"]
    finally:
        for m in (model_a, model_b, model_bad_a, model_bad_b):
            await m.client.close()
        await engine.dispose()


async def test_multipod_drift_trajectory_carries_across_pods_and_fires_on_step_three(tmp_path):
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'drift.db'}")
    store = SqlSessionStore(engine)

    async def product_search_tool(q: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"hits": [{"product_id": "P1", "title": q}], "recall_strategy": "lexical"}))])

    toolkit = Toolkit(tools=[FunctionTool(product_search_tool, is_read_only=True)])
    model_a = _ScriptModel([
        ChatResponse(content=[ToolCallBlock(id="d1", name="product_search_tool", input='{"q":"帐篷"}')], is_last=True),
        ChatResponse(content=[ToolCallBlock(id="d2", name="product_search_tool", input='{"q":"睡袋"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="第一轮结束")], is_last=True),
    ])
    model_b = _ScriptModel([
        ChatResponse(content=[ToolCallBlock(id="d3", name="product_search_tool", input='{"q":"防潮垫"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="收到纠偏")], is_last=True),
    ])
    try:
        pod_a, _, _, _ = _make_pod(store, model_a, toolkit, drift_interval=3)
        pod_b, _, _, bus_b = _make_pod(store, model_b, toolkit, drift_interval=3)
        events_b = bus_b.subscribe("sess-drift-mp")

        await pod_a.handle_intent(
            SubmitIntentInput("sess-drift-mp", "buyer-1", "zh-CN", "CNY", "轻量纯棉商务登机箱"),
            use_semantic_cache=False,
        )
        await pod_b.handle_intent(
            SubmitIntentInput("sess-drift-mp", "buyer-1", "zh-CN", "CNY", "继续看"),
            fresh_session=True,
            use_semantic_cache=False,
        )

        published = []
        while not events_b.empty():
            published.append(events_b.get_nowait())
        assert any(
            ev.type == "tool.result" and isinstance(ev.payload, dict) and ev.payload.get("harness") == "drift_detected"
            for ev in published
        )
    finally:
        await model_a.client.close()
        await model_b.client.close()
        await engine.dispose()


def test_loop_detector_three_way_interleaved_warns_before_hard_block():
    loop = LoopDetector(repeat_threshold=3, window=6, hard_limit=5)
    warnings = []
    for step in range(5):
        hint = loop.observe("s-3w", "product_search_tool", {"q": "same"}, [{"hits": []}], "success")
        if hint:
            warnings.append((step + 1, hint))
        loop.observe("s-3w", "category_insight_tool", {"q": f"b{step}"}, [{"insights": [step]}], "success")
        loop.observe("s-3w", "web_search_tool", {"q": f"c{step}"}, [{"results": [step]}], "success")
    assert warnings and warnings[0][0] == 3
    assert "相同结果 3 次" in warnings[0][1]
    assert loop.should_block("s-3w", "product_search_tool", {"q": "same"}) is not None


def test_streaming_output_guard_holds_overlong_db_prefix_and_preserves_closing_delimiters():
    guard = StreamingOutputGuard(enabled=True, max_tail=64)
    long_pw = "p" * 140
    p1 = guard.feed(f"数据库 postgres://admin:{long_pw}")
    assert "postgres://" not in p1
    p2 = guard.feed("@db.internal:5432/shop 结束")
    combined = p1 + p2 + guard.flush()
    assert long_pw not in combined
    assert "postgres://" not in combined
    assert "[已脱敏]" in combined and "结束" in combined

    guard_json = StreamingOutputGuard(enabled=True, max_tail=64)
    j1 = guard_json.feed('{"db":"postgres://admin:' + long_pw)
    assert "postgres://" not in j1 and "ppp" not in j1
    j2 = guard_json.feed('@10.0.0.1:5432/prod","ok":true}')
    combined_j = j1 + j2 + guard_json.flush()
    assert "postgres://" not in combined_j and "ppp" not in combined_j
    assert combined_j == '{"db":"[已脱敏]","ok":true}'

    guard2 = StreamingOutputGuard(enabled=True, max_tail=48)
    b1 = guard2.feed('{"auth":"Bearer ' + "x" * 70)
    b2 = guard2.feed('yyyy"}')
    combined_b = b1 + b2 + guard2.flush()
    assert "xxxx" not in combined_b and "yyyy" not in combined_b
    assert combined_b == '{"auth":"[已脱敏]"}'

    guard3 = StreamingOutputGuard(enabled=True, max_tail=48)
    c1 = guard3.feed('{"api_key":"sk-' + "a" * 80 + '"}')
    c2 = guard3.feed("next_field_ok")
    combined_c = c1 + c2 + guard3.flush()
    assert "sk-" not in combined_c
    assert combined_c == '{"api_key":"[已脱敏]"}next_field_ok'


@pytest.mark.parametrize("stream", [False, True])
async def test_empty_thinking_length_truncation_marks_protocol_and_recovers_in_bounded_mode(tmp_path, stream):
    from tests.test_prompt_cache import client_model, messages

    def empty_length_resp():
        if stream:
            chunks = [
                {"id": "s", "object": "chat.completion.chunk", "created": 1, "model": "qwen3.8-flash", "choices": [
                    {"index": 0, "delta": {"reasoning_content": "长思考..."}, "finish_reason": None},
                ]},
                {"id": "s", "object": "chat.completion.chunk", "created": 1, "model": "qwen3.8-flash", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "length"},
                ]},
                {"id": "s", "object": "chat.completion.chunk", "created": 1, "model": "qwen3.8-flash", "choices": [],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 2048, "total_tokens": 2148}},
            ]
            sse = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 1, "model": "qwen3.8-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "", "reasoning_content": "长思考..."}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2048, "total_tokens": 2148},
        })

    def ok_resp():
        if stream:
            chunks = [
                {"id": "s2", "object": "chat.completion.chunk", "created": 1, "model": "qwen3.8-flash", "choices": [
                    {"index": 0, "delta": {"content": "直接结论：P1001"}, "finish_reason": None},
                ]},
                {"id": "s2", "object": "chat.completion.chunk", "created": 1, "model": "qwen3.8-flash", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"},
                ]},
                {"id": "s2", "object": "chat.completion.chunk", "created": 1, "model": "qwen3.8-flash", "choices": [],
                 "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}},
            ]
            sse = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json={
            "id": "c2", "object": "chat.completion", "created": 1, "model": "qwen3.8-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "直接结论：P1001"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
        })

    off_samples = []
    token = context_usage_sink.set(off_samples.append)
    model_off = await client_model(tmp_path, lambda _r: empty_length_resp(), stream=stream, model_recovery_mode="off")
    try:
        res = await model_off(messages())
        if hasattr(res, "__aiter__"):
            final = [p async for p in res][-1]
        else:
            final = res
        assert final.metadata.get("empty_truncated") is True
        assert off_samples[0]["prompt_cache"]["protocol_status"] == "empty_truncated_response"
    finally:
        context_usage_sink.reset(token)
        await model_off.client.close()

    seen_reqs = []
    def bounded_handler(req):
        seen_reqs.append(json.loads(req.content))
        return empty_length_resp() if len(seen_reqs) == 1 else ok_resp()

    model_on = await client_model(tmp_path, bounded_handler, stream=stream, model_recovery_mode="bounded")
    try:
        res2 = await model_on(messages())
        final2 = [p async for p in res2][-1] if hasattr(res2, "__aiter__") else res2
        assert "".join(b.text for b in final2.content if isinstance(b, TextBlock)) == "直接结论：P1001"
        assert len(seen_reqs) == 2
        assert "省略冗长思考" in json.dumps(seen_reqs[1]["messages"], ensure_ascii=False)
    finally:
        await model_on.client.close()


async def test_multipod_mixed_hitl_pause_persist_and_resume_with_streaming_l4(tmp_path):
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'hitl.db'}")
    store = SqlSessionStore(engine)
    write_runs: list[str] = []

    async def safe_read_tool(q: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"hits": [{"product_id": "P1"}], "recall_strategy": "lexical"}))])

    async def custom_write_tool(target: str) -> ToolChunk:
        write_runs.append(target)
        return ToolChunk(content=[TextBlock(text=f"written:{target}")])

    toolkit = Toolkit(
        tools=[
            FunctionTool(safe_read_tool, is_read_only=True),
            FunctionTool(custom_write_tool, is_read_only=False),
        ],
    )
    model_a = _ScriptModel([
        ChatResponse(
            content=[
                ToolCallBlock(id="m-read", name="safe_read_tool", input='{"q":"bag"}'),
                ToolCallBlock(id="m-write", name="custom_write_tool", input='{"target":"T1"}'),
            ],
            is_last=True,
        ),
    ])
    model_b = _ScriptModel([
        ChatResponse(content=[TextBlock(text="执行完成，凭据 sk-proj-1234567890abcdefghij 已处理。")], is_last=True),
    ])
    try:
        pod_a, _, _, _ = _make_pod(store, model_a, toolkit)
        pod_b, _, _, _ = _make_pod(store, model_b, toolkit)

        observed_a = []
        r1 = await pod_a.handle_intent(
            SubmitIntentInput("sess-hitl-mp", "buyer-1", "zh-CN", "CNY", "查并写入"),
            event_observer=observed_a.append,
            use_semantic_cache=False,
        )
        assert "长期记忆" not in r1.final_text and "待确认" in r1.final_text
        assert write_runs == []

        observed_b = []
        r_remind = await pod_b.handle_intent(
            SubmitIntentInput("sess-hitl-mp", "buyer-1", "zh-CN", "CNY", "先聊聊别的"),
            event_observer=observed_b.append,
            fresh_session=True,
            use_semantic_cache=False,
        )
        assert "长期记忆" not in r_remind.final_text and "待处理的操作" in r_remind.final_text

        pending = next((ev for ev in observed_b if getattr(ev, "tool_calls", None)), None)
        assert pending is not None and len(pending.tool_calls) == 1

        streamed_deltas = []
        r_done = await pod_b.handle_intent(
            SubmitIntentInput(
                "sess-hitl-mp",
                "buyer-1",
                "zh-CN",
                "CNY",
                "",
                confirmations=({"interrupt_id": f"{pending.reply_id}:{pending.tool_calls[0].id}", "approved": True},),
            ),
            event_observer=lambda ev: streamed_deltas.append(ev.delta) if getattr(ev, "delta", None) else None,
            fresh_session=True,
            use_semantic_cache=False,
        )
        assert write_runs == ["T1"]
        assert "sk-proj" not in r_done.final_text and "[已脱敏]" in r_done.final_text
        assert "sk-proj" not in "".join(streamed_deltas)
    finally:
        await model_a.client.close()
        await model_b.client.close()
        await engine.dispose()


async def test_orchestrator_rollback_lease_loss_and_incomplete_response_guard(tmp_path):
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'rollback.db'}")
    store = SqlSessionStore(engine)
    created_orders: list[str] = []

    async def product_search_tool(q: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"hits": [{"product_id": "P1001"}], "recall_strategy": "lexical"}))])

    async def category_insight_tool(q: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"insights": ["耐用帆布"]}))])

    async def create_order_tool(sku_id: str) -> ToolChunk:
        created_orders.append(sku_id)
        return ToolChunk(content=[TextBlock(text=json.dumps({"confirmation_required": True, "confirmation": {"id": "C1"}}))])

    async def write_note_tool(note: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"ok": True, "note": note}))])

    toolkit = Toolkit(
        tools=[
            FunctionTool(product_search_tool, is_read_only=True),
            FunctionTool(category_insight_tool, is_read_only=True),
            FunctionTool(create_order_tool, is_read_only=False),
            FunctionTool(write_note_tool, is_read_only=False),
        ],
    )

    class _CapacityFailAfterToolModel(_ScriptModel):
        async def _invoke_upstream(self, messages, tools, tool_choice, **kwargs):
            reply = await super()._invoke_upstream(messages, tools, tool_choice, **kwargs)
            if isinstance(reply, Exception):
                raise reply
            return reply

    model = _CapacityFailAfterToolModel([
        ChatResponse(content=[ToolCallBlock(id="c-s1", name="product_search_tool", input='{"q":"背包"}')], is_last=True),
        ContextCapacityError("context overflow"),
        ChatResponse(content=[ToolCallBlock(id="c-cat1", name="category_insight_tool", input='{"q":"背包"}')], is_last=True),
        ChatResponse(content=[ToolCallBlock(id="c-ord-block", name="create_order_tool", input='{"sku_id":"P1001"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="无搜索不可下单")], is_last=True),
        ChatResponse(content=[ToolCallBlock(id="c-s2", name="product_search_tool", input='{"q":"背包"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="失租结果")], is_last=True),
        ChatResponse(content=[ToolCallBlock(id="c-cat2", name="category_insight_tool", input='{"q":"背包"}')], is_last=True),
        ChatResponse(content=[ToolCallBlock(id="c-ord-block2", name="create_order_tool", input='{"sku_id":"P1001"}')], is_last=True),
        ChatResponse(content=[TextBlock(text="失租后仍不可下单")], is_last=True),
        ChatResponse(content=[ToolCallBlock(id="c-ask", name="write_note_tool", input='{"note":"n1"}')], is_last=True),
        ContextCapacityError("confirm overflow"),
        IncompleteModelResponse("部分输出 sk-proj-1234567890abcdefghij", "length"),
    ])
    try:
        pod, seq, _, _ = _make_pod(store, model, toolkit)

        r_cap = await pod.handle_intent(
            SubmitIntentInput("sess-rb", "buyer-1", "zh-CN", "CNY", "搜背包"),
            use_semantic_cache=False,
        )
        assert r_cap.error_code == "CONTEXT_CAPACITY_EXCEEDED"
        assert seq.called("sess-rb") == []

        r_after_rb = await pod.handle_intent(
            SubmitIntentInput("sess-rb", "buyer-1", "zh-CN", "CNY", "直接下单"),
            fresh_session=False,
            use_semantic_cache=False,
        )
        assert r_after_rb.error is None
        assert created_orders == []

        await pod.handle_intent(
            SubmitIntentInput("sess-lease", "buyer-1", "zh-CN", "CNY", "搜背包但失租"),
            persistence_guard=lambda: False,
            use_semantic_cache=False,
        )
        assert seq.called("sess-lease") == []

        r_after_lease = await pod.handle_intent(
            SubmitIntentInput("sess-lease", "buyer-1", "zh-CN", "CNY", "同 Pod 直接下单"),
            fresh_session=False,
            use_semantic_cache=False,
        )
        assert r_after_lease.error is None
        assert created_orders == []

        observed = []
        await pod.handle_intent(
            SubmitIntentInput("sess-confirm-cap", "buyer-1", "zh-CN", "CNY", "写备注"),
            event_observer=observed.append,
            use_semantic_cache=False,
        )
        pending = next((ev for ev in observed if getattr(ev, "tool_calls", None)), None)
        assert pending is not None

        r_confirm_cap = await pod.handle_intent(
            SubmitIntentInput(
                "sess-confirm-cap",
                "buyer-1",
                "zh-CN",
                "CNY",
                "",
                confirmations=({"interrupt_id": f"{pending.reply_id}:{pending.tool_calls[0].id}", "approved": True},),
            ),
            use_semantic_cache=False,
        )
        assert r_confirm_cap.error_code == "CONTEXT_CAPACITY_EXCEEDED"

        r_inc = await pod.handle_intent(
            SubmitIntentInput("sess-inc", "buyer-1", "zh-CN", "CNY", "截断测试"),
            use_semantic_cache=False,
        )
        assert r_inc.error_code == "MODEL_RESPONSE_INCOMPLETE"
        assert "sk-proj" not in r_inc.final_text and "[已脱敏]" in r_inc.final_text
    finally:
        await model.client.close()
        await engine.dispose()


async def test_export_badcases_sanitizes_secrets_and_filters_healthy_runs(tmp_path):
    db_path = tmp_path / "ag_ui_runs.db"
    journal = AGUIJournal(db_path)
    await journal.initialize()

    await journal.reserve(
        {
            "runId": "run-err",
            "threadId": "sess-real-2",
            "messages": [{"id": "m1", "role": "user", "content": "查账 sk-proj-1234567890abcdefghij 手机 13812345678"}],
        },
        buyer_id="buyer-real-secret",
        owner="pod-a",
    )
    await journal.append(
        "run-err",
        "pod-a",
        [
            {"type": "TOOL_CALL_START", "toolCallId": "tc1", "toolCallName": "product_search_tool"},
            {"type": "CUSTOM", "name": "error", "value": {"message": "检测到可能的目标漂移", "reasons": ["tool_repetition"]}},
            {
                "type": "RUN_ERROR",
                "code": "INTERNAL",
                "message": "连接 postgres://u:secretpw@db:5432/app 失败 buyer-real-secret sess-real-2 test@example.com",
            },
        ],
    )

    await journal.reserve(
        {
            "runId": "run-stop",
            "threadId": "sess-real-3",
            "messages": [{"id": "m2", "role": "user", "content": "取消请求"}],
        },
        buyer_id="buyer-real-secret",
        owner="pod-b",
    )
    await journal.append(
        "run-stop",
        "pod-b",
        [{"type": "RUN_ERROR", "code": "CANCELLED", "message": "本轮已明确停止"}],
    )

    await journal.reserve(
        {
            "runId": "run-int",
            "threadId": "sess-real-4",
            "messages": [{"id": "m3", "role": "user", "content": "重启中断"}],
        },
        buyer_id="buyer-real-secret",
        owner="pod-b",
    )
    await journal.append(
        "run-int",
        "pod-b",
        [{"type": "RUN_ERROR", "code": "SERVER_RESTART", "message": "服务重启或执行租约失效"}],
    )

    for idx in range(3):
        await journal.reserve(
            {
                "runId": f"run-ok-{idx}",
                "threadId": f"sess-ok-{idx}",
                "messages": [{"id": f"mok-{idx}", "role": "user", "content": "正常找背包"}],
            },
            buyer_id="buyer-real-secret",
            owner="pod-a",
        )
        await journal.append(f"run-ok-{idx}", "pod-a", [{"type": "RUN_FINISHED"}])

    out_path = tmp_path / "exported.jsonl"
    exported = export_badcases(db_path, out_path, limit=3)
    assert len(exported) == 3
    raw_out = out_path.read_text(encoding="utf-8")
    for leaked in ("buyer-real-secret", "sess-real-2", "sk-proj", "secretpw", "13812345678", "test@example.com"):
        assert leaked not in raw_out
    assert "[已脱敏]" in raw_out

    by_status = {item["status"]: item for item in exported}
    assert set(by_status) == {"error", "stopped", "interrupted"}
    err_item = by_status["error"]
    assert "status:error" in err_item["signals"]
    assert "event:RUN_ERROR" in err_item["signals"]
    assert "signal:drift" in err_item["signals"]
    assert err_item["tool_sequence"] == ["product_search_tool"]
    assert "code:CANCELLED" in by_status["stopped"]["signals"]
    assert "code:SERVER_RESTART" in by_status["interrupted"]["signals"]
