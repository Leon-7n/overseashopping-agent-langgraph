from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ag_ui.core import (
    RunAgentInput,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)

from app.application.agents.ag_ui_adapter import AGUIRunAdapter
from app.application.agents.orchestrator import MainAgentOrchestrator, SubmitIntentInput
from app.application.automation import TEMPLATES, match_builtin_template_id
from app.application.harness.assertions import SequencingTracker
from app.application.harness.loop_detector import LoopDetector
from app.application.tools.order_tools import (
    build_cancel_order_tool,
    build_create_order_tool,
    build_query_order_tool,
)
from app.application.tools.task_dispatch_tool import build_task_dispatch_tool
from app.application.usecases.catalog_search import CatalogSearchUseCase
from app.application.usecases.confirmation_service import ConfirmationService
from app.application.usecases.order_usecases import (
    CancelOrderUseCase,
    PlaceOrderUseCase,
    QueryOrderUseCase,
)
from app.application.workflows import (
    AutomationWorkflowRunner,
    ShortPathWorkflowRouter,
    TradeWorkflowRunner,
    classify_short_path,
    parse_trade_demands,
)
from app.domain.buyer.preference import BuyerPreference
from app.domain.catalog.product_search_spec import ProductSearchSpec
from app.infrastructure.agent_types import (
    AgentState,
    FunctionTool,
    ReplyEndEvent,
    TextBlockDeltaEvent,
    ToolResultState,
    UserMsg,
)
from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
from app.infrastructure.eventbus import TradeEventBus, observe_run_events
from app.infrastructure.harness_middleware import HarnessToolMiddleware
from app.infrastructure.persistence.context_evidence import ContextEvidenceStore
from app.infrastructure.persistence.in_memory_repositories import InMemoryProductRepository
from app.infrastructure.persistence.sql.repositories import bootstrap_schema, create_engine
from app.infrastructure.persistence.sql.trade_store import SqlTradeStore


@contextmanager
def _shopping_ctx(buyer_id: str = "buyer-wf", session_id: str = "sess-wf"):
    token = ShoppingContext.set(
        ShoppingContextSnapshot(
            shopping_session_id=session_id,
            buyer_id=buyer_id,
            locale="zh-CN",
            currency="CNY",
        )
    )
    try:
        yield
    finally:
        ShoppingContext.reset(token)


class _MemPrefs:
    def __init__(self, items: list[BuyerPreference] | None = None) -> None:
        self._items = list(items or ())

    async def list_by_buyer(self, buyer_id: str) -> list[BuyerPreference]:
        return list(self._items)


@pytest.fixture
async def trade_stack(tmp_path: Path):
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'trade.db'}")
    store = SqlTradeStore(engine)
    repo = InMemoryProductRepository()
    await bootstrap_schema(engine)
    await store.initialize_inventory(await repo.list_all())
    repo.bind_inventory(store.get_inventory)
    bus = TradeEventBus()
    confirmations = ConfirmationService(repo, store, bus=bus)
    evidence = ContextEvidenceStore(tmp_path / "evidence.db")
    place_uc = PlaceOrderUseCase(confirmations)
    query_uc = QueryOrderUseCase(store)
    cancel_uc = CancelOrderUseCase(confirmations)
    catalog_uc = CatalogSearchUseCase(repo)
    yield SimpleNamespace(
        engine=engine,
        store=store,
        repo=repo,
        bus=bus,
        confirmations=confirmations,
        evidence=evidence,
        place_uc=place_uc,
        query_uc=query_uc,
        cancel_uc=cancel_uc,
        catalog_uc=catalog_uc,
    )
    await engine.dispose()


async def _seed_confirmed_order(stack, buyer_id: str = "buyer-wf", session_id: str = "sess-wf") -> str:
    from app.domain.order.address import Address
    from app.application.usecases.order_usecases import OrderItemInput

    addr = Address(
        recipient_name="张三",
        country="CN",
        state="Shanghai",
        city="Shanghai",
        address_line="Nanjing Rd 1",
        postal_code="200000",
        phone="13800138000",
    )
    prep = await stack.confirmations.prepare_order(
        buyer_id,
        session_id,
        [OrderItemInput("P1001", "P1001-S1", 1)],
        addr,
    )
    conf = prep["confirmation"]
    resolved = await stack.confirmations.resolve(
        conf["confirmation_id"],
        buyer_id,
        session_id,
        conf["snapshot_hash"],
        True,
    )
    return resolved["confirmation"]["result"]["order_id"]


async def test_trade_workflow_query_and_cancel_enforce_order_with_zero_llm(trade_stack):
    order_id = await _seed_confirmed_order(trade_stack)
    call_log: list[str] = []

    raw_query = build_query_order_tool(trade_stack.query_uc, trade_stack.bus)
    raw_cancel = build_cancel_order_tool(trade_stack.cancel_uc, trade_stack.bus)
    raw_create = build_create_order_tool(trade_stack.place_uc, trade_stack.bus, trade_stack.evidence)

    async def tracked_query(order_id: str):
        call_log.append("query_order_tool")
        return await raw_query(order_id=order_id)

    async def tracked_cancel(order_id: str, reason: str = ""):
        call_log.append("cancel_order_tool")
        return await raw_cancel(order_id=order_id, reason=reason)

    tools = [
        FunctionTool(raw_create, name="create_order_tool"),
        FunctionTool(tracked_query, name="query_order_tool", is_read_only=True),
        FunctionTool(tracked_cancel, name="cancel_order_tool"),
    ]

    def _forbid_fallback():
        raise AssertionError("确定性交易路径不得触发回退 LLM")

    runner = TradeWorkflowRunner(
        name="trade_agent",
        tools=tools,
        fallback_builder=_forbid_fallback,
    )

    with _shopping_ctx():
        query_msg = await runner.reply([UserMsg("commerce_concierge", f"查询订单 {order_id} 状态")])
        assert order_id in query_msg.get_text_content()
        assert call_log == ["query_order_tool"]

        call_log.clear()
        cancel_msg = await runner.reply([UserMsg("commerce_concierge", f"取消订单 {order_id}，原因：临时改期")])
        assert "取消确认卡" in cancel_msg.get_text_content()
        assert call_log == ["query_order_tool", "cancel_order_tool"]
        assert runner._model_uninitialized is True


async def test_trade_workflow_create_order_and_task_dispatch_zero_llm(trade_stack):
    with _shopping_ctx():
        found = await trade_stack.catalog_uc.execute(
            ProductSearchSpec(
                normalized_query="P1001-S1",
                ship_to="CN",
            )
        )
        await trade_stack.evidence.save("buyer-wf", "sess-wf", "products", found)

    tools = [
        FunctionTool(
            build_create_order_tool(trade_stack.place_uc, trade_stack.bus, trade_stack.evidence),
            name="create_order_tool",
        ),
        FunctionTool(
            build_query_order_tool(trade_stack.query_uc, trade_stack.bus),
            name="query_order_tool",
            is_read_only=True,
        ),
        FunctionTool(
            build_cancel_order_tool(trade_stack.cancel_uc, trade_stack.bus),
            name="cancel_order_tool",
        ),
    ]

    def _forbid_fallback():
        raise AssertionError("no fallback")

    class _TradeFactoryStub:
        def build(self):
            return TradeWorkflowRunner(
                name="trade_agent",
                tools=tools,
                fallback_builder=_forbid_fallback,
            )

    dispatch = build_task_dispatch_tool(
        search_factory=SimpleNamespace(),
        trade_factory=_TradeFactoryStub(),
        bus=trade_stack.bus,
    )

    payload_json = json.dumps(
        {
            "product_id": "P1001",
            "sku_id": "P1001-S1",
            "quantity": 1,
            "shipping_address": {
                "recipient_name": "张三",
                "country": "CN",
                "state": "Shanghai",
                "city": "Shanghai",
                "address_line": "Nanjing Rd 1",
                "postal_code": "200000",
                "phone": "13800138000",
            },
        },
        ensure_ascii=False,
    )
    with _shopping_ctx():
        chunk = await dispatch(subagent_type="trade_agent", demands=f"帮我下单 {payload_json}")
    assert chunk.state == ToolResultState.SUCCESS
    result = json.loads(chunk.content[0].text)
    assert result["status"] == "completed"
    assert "下单确认卡" in result["summary"]
    assert "P1001" in result["verified_product_ids"]


async def test_trade_workflow_ambiguous_demands_route_to_fallback(trade_stack):
    called = {"fallback": False}

    class _FakeFallback:
        model = None

        async def reply_stream(self, inputs, *, yield_final_msg=True):
            called["fallback"] = True
            from app.infrastructure.agent_types import AssistantMsg, ReplyFinishedReason, TextBlock

            yield ReplyEndEvent(
                reply_id="r1",
                finished_reason=ReplyFinishedReason.STOP,
                final_msg=AssistantMsg("trade_agent", [TextBlock(text="请先补充收货地址")]),
            )

    runner = TradeWorkflowRunner(
        name="trade_agent",
        tools=[],
        fallback_builder=lambda: _FakeFallback(),
    )
    msg = await runner.reply([UserMsg("commerce_concierge", "帮我把上次看的那个包买了")])
    assert called["fallback"] is True
    assert "收货地址" in msg.get_text_content()
    assert parse_trade_demands("帮我把上次看的那个包买了")["action"] == "fallback"


async def test_automation_workflow_executes_all_builtin_templates_deterministically(trade_stack):
    for tmpl in TEMPLATES:
        assert match_builtin_template_id(tmpl["prompt"]) == tmpl["id"]
    assert match_builtin_template_id("帮我随便挑一个礼物") is None

    prefs = _MemPrefs(
        [
            BuyerPreference(buyer_id="buyer-wf", kind="dislike", statement="不要真皮"),
            BuyerPreference(buyer_id="buyer-wf", kind="like", statement="喜欢极简轻便"),
        ]
    )
    runner = AutomationWorkflowRunner(
        catalog_search=trade_stack.catalog_uc,
        preference_store=prefs,
        bus=trade_stack.bus,
        evidence_store=trade_stack.evidence,
    )

    events: list = []
    with _shopping_ctx(), observe_run_events(events.append):
        picks_text = await runner.execute(
            template_id="weekly-picks",
            buyer_id="buyer-wf",
            session_id="sess-wf",
            locale="zh-CN",
            currency="CNY",
        )
        assert "每周通勤好物" in picks_text
        assert any(e.type == "tool.result" and e.payload.get("tool") == "product_search_tool" for e in events)

        first_hits = next(
            e.payload["hits"]
            for e in events
            if e.type == "tool.result" and e.payload.get("tool") == "product_search_tool"
        )
        assert first_hits
        await trade_stack.evidence.save(
            "buyer-wf",
            "sess-wf",
            "display_batch",
            {"hits": first_hits[:2]},
        )

        compare_text = await runner.execute(
            template_id="compare",
            buyer_id="buyer-wf",
            session_id="sess-wf",
            locale="zh-CN",
            currency="CNY",
            working={"selected": [first_hits[0]["product_id"]], "excluded": []},
        )
        assert "候选实时价格与库存复核" in compare_text
        assert first_hits[0]["product_id"] in compare_text

        review_text = await runner.execute(
            template_id="review",
            buyer_id="buyer-wf",
            session_id="sess-wf",
            locale="zh-CN",
            currency="CNY",
            working={"constraints": {"budget_max": 500}, "selected": [first_hits[0]["product_id"]]},
        )
        assert "选购进展复盘" in review_text
        assert "budget_max=500" in review_text


async def test_short_path_router_bypasses_main_agent_for_order_query_and_product_compare(trade_stack):
    order_id = await _seed_confirmed_order(trade_stack)
    seq = SequencingTracker()
    router = ShortPathWorkflowRouter(
        catalog_search=trade_stack.catalog_uc,
        query_order=trade_stack.query_uc,
        preference_store=_MemPrefs(),
        bus=trade_stack.bus,
        evidence_store=trade_stack.evidence,
        sequencing_tracker=seq,
    )

    class _ExplodingAgent:
        name = "commerce_concierge"

        def __init__(self) -> None:
            self.state = AgentState()

        def reply_stream(self, *args, **kwargs):
            raise AssertionError("确定性短路径不应调用 MainAgent.reply_stream")

    fake_agent = _ExplodingAgent()

    class _SessionsStub:
        async def get_or_create(self, session_id: str, **kwargs):
            return fake_agent

        async def persist(self, session_id: str) -> bool:
            return True

        async def invalidate(self, session_id: str) -> None:
            pass

    orchestrator = MainAgentOrchestrator(
        _SessionsStub(),
        trade_stack.bus,
        _MemPrefs(),
        sequencing_tracker=seq,
        evidence_store=trade_stack.evidence,
        workflow_router=router,
    )

    native_events: list = []
    out_order = await orchestrator.handle_intent(
        SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "CNY", f"查一下订单 {order_id} 的状态"),
        event_observer=native_events.append,
        use_semantic_cache=False,
    )
    assert out_order.error is None
    assert order_id in out_order.final_text
    assert any(isinstance(ev, TextBlockDeltaEvent) for ev in native_events)
    assert any(isinstance(ev, ReplyEndEvent) for ev in native_events)

    out_compare = await orchestrator.handle_intent(
        SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "CNY", "对比一下 P1001-S2 和 P1003-S1"),
        use_semantic_cache=False,
    )
    assert out_compare.error is None
    assert "P1001" in out_compare.final_text
    assert "P1003" in out_compare.final_text
    batches = await trade_stack.evidence.search("buyer-wf", "sess-wf", kind="display_batch", limit=1)
    assert batches and len(batches[0]["data"]["hits"]) == 2

    assert classify_short_path("找一个去日本旅游预算500以内不要真皮的双肩包") is None
    assert classify_short_path("对比 P1001 和 P1003 顺便告诉我寄到中国要交多少关税") is None
    assert classify_short_path("对比 P1001 和 P1003，如果预算 300 以内寄到美国选哪个") is None
    assert classify_short_path("对比 P1001-S1 和 P1001-S2") is None
    assert classify_short_path("对比 P1001 和 P1003 哪个重量更轻") is None
    assert classify_short_path("查一下 ORD-1 状态顺便取消它") is None
    assert classify_short_path("查一下订单 ORD-1 物流到哪了") is None
    bare_hex = "a" * 32
    assert classify_short_path(f"查一下确认编号 {bare_hex} 的状态") is None
    assert classify_short_path(f"查一下 {bare_hex} 的状态") is None
    assert classify_short_path(f"查一下订单 {bare_hex} 的状态") == ("order_query", {"order_id": bare_hex})
    assert parse_trade_demands("别取消订单 ORD-1，先查一下状态")["action"] == "query_order"
    assert parse_trade_demands("订单 ORD-1 还能取消吗？")["action"] == "fallback"
    assert parse_trade_demands("订单 ORD-1 状态怎么查？还能取消吗？")["action"] == "fallback"
    addr_json = '{"product_id": "P1001", "quantity": 1, "shipping_address": {"recipient_name":"a","country":"CN","state":"s","city":"c","address_line":"l","postal_code":"1","phone":"1"}}'
    assert parse_trade_demands(f"不要下单 {addr_json}")["action"] == "fallback"
    assert parse_trade_demands(f"可以买吗 {addr_json}？")["action"] == "fallback"
    assert parse_trade_demands('帮我下单 {"product_id": "P1001", "quantity": "bad", "shipping_address": {"recipient_name":"a","country":"CN","state":"s","city":"c","address_line":"l","postal_code":"1","phone":"1"}}')["action"] == "fallback"


async def test_trade_workflow_parses_json_when_harness_middleware_appends_notice(trade_stack):
    with _shopping_ctx():
        found = await trade_stack.catalog_uc.execute(
            ProductSearchSpec(normalized_query="P1001-S1", ship_to="CN")
        )
        await trade_stack.evidence.save("buyer-wf", "sess-wf", "products", found)

    middleware = HarnessToolMiddleware(
        sequencing=SequencingTracker(),
        loop_detector=LoopDetector(),
        bus=trade_stack.bus,
    )
    tools = [
        FunctionTool(
            build_create_order_tool(trade_stack.place_uc, trade_stack.bus, trade_stack.evidence),
            name="create_order_tool",
            middlewares=[middleware],
        ),
        FunctionTool(
            build_query_order_tool(trade_stack.query_uc, trade_stack.bus),
            name="query_order_tool",
            is_read_only=True,
            middlewares=[middleware],
        ),
        FunctionTool(
            build_cancel_order_tool(trade_stack.cancel_uc, trade_stack.bus),
            name="cancel_order_tool",
            middlewares=[middleware],
        ),
    ]
    runner = TradeWorkflowRunner(
        name="trade_agent",
        tools=tools,
        fallback_builder=lambda: (_ for _ in ()).throw(AssertionError("不应回退")),
    )
    payload_json = json.dumps(
        {
            "product_id": "P1001",
            "sku_id": "P1001-S1",
            "quantity": 1,
            "shipping_address": {
                "recipient_name": "张三",
                "country": "CN",
                "state": "Shanghai",
                "city": "Shanghai",
                "address_line": "Nanjing Rd 1",
                "postal_code": "200000",
                "phone": "13800138000",
            },
        },
        ensure_ascii=False,
    )
    with _shopping_ctx():
        msg = await runner.reply([UserMsg("commerce_concierge", f"帮我下单 {payload_json}")])
    assert "下单确认卡" in msg.get_text_content()


async def test_automation_workflow_working_state_taxonomy_currency_and_missing_id_safety(trade_stack):
    seq = SequencingTracker()
    plastic_runner = AutomationWorkflowRunner(
        catalog_search=trade_stack.catalog_uc,
        preference_store=_MemPrefs([BuyerPreference(buyer_id="buyer-wf", kind="dislike", statement="不要塑料")]),
        bus=trade_stack.bus,
        evidence_store=trade_stack.evidence,
        sequencing_tracker=seq,
    )
    working = {
        "constraints": {
            "budget": {"value": "500", "currency": "CNY", "scope": "本次选购", "source": "预算500元", "message_id": "secret-msg-1"},
            "destination": {"value": "CN", "scope": "本次选购", "source": "寄到中国", "message_id": "secret-msg-2"},
            "purpose": {"source": "通勤", "excerpts": ["通勤"], "message_id": "secret-msg-3"},
        },
        "selected": ["P1001", "P9999"],
        "excluded": ["P1049"],
    }
    with _shopping_ctx():
        empty_picks = await plastic_runner.execute(
            template_id="weekly-picks",
            buyer_id="buyer-wf",
            session_id="sess-wf",
            locale="zh-CN",
            currency="USD",
            working=working,
        )
        assert "已排除材质：合成聚合物" in empty_picks
        assert "500 CNY" in empty_picks

        metal_runner = AutomationWorkflowRunner(
            catalog_search=trade_stack.catalog_uc,
            preference_store=_MemPrefs([BuyerPreference(buyer_id="buyer-wf", kind="dislike", statement="不要金属")]),
            bus=trade_stack.bus,
            evidence_store=trade_stack.evidence,
            sequencing_tracker=seq,
        )
        picks = await metal_runner.execute(
            template_id="weekly-picks",
            buyer_id="buyer-wf",
            session_id="sess-wf",
            locale="zh-CN",
            currency="USD",
            working=working,
        )
        assert "排除材质：金属" in picks
        assert "`P1049`" not in picks
        assert "CNY" in picks
        outcome = seq.check("sess-wf", "create_order_tool")
        assert outcome.failures == [] and outcome.warnings == []

        await trade_stack.evidence.save(
            "buyer-wf",
            "sess-wf",
            "display_batch",
            {"hits": [{"product_id": "P1001", "default_sku_id": "P1001-S1", "price_major": 39.0, "currency": "USD"}]},
        )
        compare = await metal_runner.execute(
            template_id="compare",
            buyer_id="buyer-wf",
            session_id="sess-wf",
            locale="zh-CN",
            currency="CNY",
            working={"selected": ["P1001", "P9999"], "excluded": []},
        )
        assert "币种或规格变化，请核对" in compare
        assert "P9999" in compare

        review = await metal_runner.execute(
            template_id="review",
            buyer_id="buyer-wf",
            session_id="sess-wf",
            locale="zh-CN",
            currency="CNY",
            working=working,
        )
        assert "secret-msg-1" not in review
        assert "budget=500 CNY" in review
        assert "purpose=通勤" in review


async def test_short_path_compare_reports_converted_currency_sku_and_missing_id(trade_stack):
    router = ShortPathWorkflowRouter(
        catalog_search=trade_stack.catalog_uc,
        query_order=trade_stack.query_uc,
        preference_store=_MemPrefs(),
        bus=trade_stack.bus,
        evidence_store=trade_stack.evidence,
    )
    fake_agent = SimpleNamespace(state=AgentState())
    summary = await router.try_handle(
        intent=SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "USD", "对比一下 P1001 和 P9999"),
        agent=fake_agent,
        trade_state={},
    )
    assert summary is not None
    assert "P1001" in summary
    assert "USD" in summary
    assert "P9999" in summary
    assert "未查到可售记录" in summary


async def test_short_path_emits_ag_ui_tool_collapsible_cards_and_redacts_errors(trade_stack):
    order_id = await _seed_confirmed_order(trade_stack)
    router = ShortPathWorkflowRouter(
        catalog_search=trade_stack.catalog_uc,
        query_order=trade_stack.query_uc,
        preference_store=_MemPrefs(),
        bus=trade_stack.bus,
        evidence_store=trade_stack.evidence,
    )

    class _ExplodingAgent:
        name = "commerce_concierge"

        def __init__(self) -> None:
            self.state = AgentState()

        def reply_stream(self, *args, **kwargs):
            raise AssertionError("确定性短路径不应调用 MainAgent.reply_stream")

    fake_agent = _ExplodingAgent()

    class _SessionsStub:
        async def get_or_create(self, session_id: str, **kwargs):
            return fake_agent

        async def persist(self, session_id: str) -> bool:
            return True

        async def invalidate(self, session_id: str) -> None:
            pass

    orchestrator = MainAgentOrchestrator(
        _SessionsStub(),
        trade_stack.bus,
        _MemPrefs(),
        evidence_store=trade_stack.evidence,
        workflow_router=router,
    )

    def _make_adapter(run_id: str, query: str):
        emitted: list = []
        req = RunAgentInput.model_validate(
            {
                "threadId": "sess-wf",
                "runId": run_id,
                "state": {},
                "messages": [{"id": f"m-{run_id}", "role": "user", "content": query}],
                "tools": [],
                "context": [],
                "forwardedProps": {},
            }
        )
        adapter = AGUIRunAdapter(req, emitted.append)
        adapter.start()
        return adapter, emitted

    # 1. 成功查单：完整工具事件与白名单活动摘要
    order_query = f"查一下订单 {order_id} 的状态"
    adapter_ok, events_ok = _make_adapter("run-order-ok", order_query)
    with observe_run_events(adapter_ok.on_trade_event):
        out_ok = await orchestrator.handle_intent(
            SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "CNY", order_query),
            event_observer=adapter_ok.on_agent_event,
            use_semantic_cache=False,
        )
    adapter_ok.finish(out_ok.final_text)
    assert len([e for e in events_ok if isinstance(e, ToolCallStartEvent)]) == 1
    assert len([e for e in events_ok if isinstance(e, ToolCallArgsEvent)]) == 1
    assert len([e for e in events_ok if isinstance(e, ToolCallEndEvent)]) == 1
    assert len([e for e in events_ok if isinstance(e, ToolCallResultEvent)]) == 1
    order_acts = [a for a in adapter_ok.state["activities"] if a["kind"] == "tool"]
    assert len(order_acts) == 1
    assert order_acts[0]["toolName"] == "query_order_tool"
    assert order_acts[0]["status"] == "completed"
    assert order_acts[0]["inputSummary"] == "订单操作；详情见订单卡"
    assert order_acts[0]["resultSummary"] == "订单查询已完成。"

    # 2. 查单失败：工具卡标为 error 且活动摘要不泄露异常原文
    bad_query = "查一下订单 ORD-NOT-EXIST-999 的状态"
    adapter_err, events_err = _make_adapter("run-order-err", bad_query)
    with observe_run_events(adapter_err.on_trade_event):
        out_err = await orchestrator.handle_intent(
            SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "CNY", bad_query),
            event_observer=adapter_err.on_agent_event,
            use_semantic_cache=False,
        )
    adapter_err.finish(out_err.final_text)
    err_acts = [a for a in adapter_err.state["activities"] if a["kind"] == "tool"]
    assert len(err_acts) == 1
    assert err_acts[0]["status"] == "error"
    assert "ORD-NOT-EXIST-999" not in err_acts[0]["resultSummary"]

    # 3. 商品对比：并行发出 2 张商品检索工具折叠卡
    cmp_query = "对比一下 P1001-S2 和 P1003-S1"
    adapter_cmp, events_cmp = _make_adapter("run-cmp", cmp_query)
    with observe_run_events(adapter_cmp.on_trade_event):
        out_cmp = await orchestrator.handle_intent(
            SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "CNY", cmp_query),
            event_observer=adapter_cmp.on_agent_event,
            use_semantic_cache=False,
        )
    adapter_cmp.finish(out_cmp.final_text)
    assert len([e for e in events_cmp if isinstance(e, ToolCallStartEvent)]) == 2
    assert len([e for e in events_cmp if isinstance(e, ToolCallResultEvent)]) == 2
    cmp_acts = [a for a in adapter_cmp.state["activities"] if a["kind"] == "tool"]
    assert len(cmp_acts) == 2
    assert all(a["toolName"] == "product_search_tool" and a["status"] == "completed" for a in cmp_acts)
    assert any("P1001-S2" in (a.get("inputSummary") or "") for a in cmp_acts)
    assert any("P1003-S1" in (a.get("inputSummary") or "") for a in cmp_acts)

    # 4. 内置模板 weekly-picks：发出预算与目的地摘要卡
    adapter_auto, events_auto = _make_adapter("run-auto", TEMPLATES[0]["prompt"])
    with observe_run_events(adapter_auto.on_trade_event):
        out_auto = await orchestrator.handle_intent(
            SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "CNY", TEMPLATES[0]["prompt"], workflow_template_id="weekly-picks"),
            event_observer=adapter_auto.on_agent_event,
            use_semantic_cache=False,
        )
    adapter_auto.finish(out_auto.final_text)
    assert len([e for e in events_auto if isinstance(e, ToolCallStartEvent)]) == 1
    auto_acts = [a for a in adapter_auto.state["activities"] if a["kind"] == "tool"]
    assert len(auto_acts) == 1
    assert "预算上限" in (auto_acts[0].get("inputSummary") or "")

    # 5. 非短路径透传不得提前发射任何原生事件
    seen_miss: list = []
    miss = await router.try_handle(
        intent=SubmitIntentInput("sess-wf", "buyer-wf", "zh-CN", "CNY", "帮我找一个去日本旅行的轻便双肩包"),
        agent=fake_agent,
        trade_state={},
        event_observer=seen_miss.append,
    )
    assert miss is None
    assert seen_miss == []


async def test_harness_workflow_bench_and_impact_cover_deterministic_workflows(tmp_path: Path):
    from scripts.eval.harness.contracts import affected_paths
    from scripts.eval.harness.workflow_routing import run_workflow_benchmark

    assert affected_paths(["app/application/workflows/short_path_router.py"]) == [
        "app/application/workflows/short_path_router.py"
    ]
    out_dir = tmp_path / "wf-bench"
    summary = await run_workflow_benchmark(out_dir, live_baseline=False)
    assert summary["all_passed"] is True
    assert summary["passed_cases"] == 7
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()
