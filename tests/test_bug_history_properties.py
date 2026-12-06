from __future__ import annotations

import asyncio
import copy
import json
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings as h_settings, strategies as st

from app.application.agents.permissions import allow_business_tools
from app.application.agents.product_candidate_projection import (
    ProductCandidateProjection,
    _extract_recommended_product_ids,
)
from app.application.agents.tool_confirmation import (
    MEMORY_WRITE_TOOLS,
    awaiting_event,
    confirmation_inputs,
)
from app.application.agents.turn_streaming import pending_confirmation_notice
from app.application.harness.assertions import SequencingTracker
from app.application.harness.drift_detector import DriftDetector
from app.application.harness.loop_detector import LoopDetector
from app.application.tools.task_dispatch_tool import _unverified_product_ids
from app.domain.catalog.product_attributes import (
    KNOWN_PRODUCT_TYPES,
    _TYPE_ALIASES,
    infer_product_type,
    normalize_product_type,
)
from app.domain.catalog.product_search_spec import ProductSearchSpec
from app.infrastructure.agent_types import (
    AgentState,
    AssistantMsg,
    FunctionTool,
    PermissionBehavior,
    PermissionContext,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    Toolkit,
    UserMsg,
)
from app.infrastructure.langgraph_agent import Agent
from app.infrastructure.budget import estimate_utf8_tokens
from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
from app.infrastructure.llm import BudgetCall
from app.infrastructure.model_protocol import (
    ModelProtocolViolation,
    ResponseContract,
    ValidatedStream,
)
from app.infrastructure.model_recovery import ResponseObservation
from app.infrastructure.security.content_filter import sanitize_tool_output
from app.infrastructure.security.output_guard import (
    REDACTED,
    StreamingOutputGuard,
    audit_output,
)
from app.infrastructure.visible_evidence import visible_answer_request
from app.infrastructure.working_state import update_working_state
from scripts.build_product_media import FAMILIES, _resolve_media_key
from scripts.eval.export_badcases import (
    _collect_run_signals,
    _sanitize_text,
    export_badcases,
)

H_FAST = h_settings(max_examples=40, deadline=None)


class _StubAgent:
    def __init__(self, name: str = "commerce_concierge") -> None:
        self.name = name
        self.state = AgentState()


@contextmanager
def _shopping_ctx(buyer_id: str, session_id: str):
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


@H_FAST
@given(
    budgets=st.lists(st.integers(min_value=50, max_value=5000), min_size=1, max_size=4),
    materials=st.lists(
        st.sampled_from(["真皮", "皮革", "金属", "塑料", "尼龙"]),
        min_size=0,
        max_size=3,
    ),
)
def test_b03_working_state_replay_is_idempotent(budgets: list[int], materials: list[str]) -> None:
    agent = _StubAgent()
    messages = []
    for idx, budget in enumerate(budgets):
        excl = f"，不要{materials[idx % len(materials)]}" if materials else ""
        msg = UserMsg("buyer-1", f"预算 {budget} 元以内，寄到中国，轻便背包{excl}")
        msg.id = f"m-{idx}"
        messages.append(msg)

    with _shopping_ctx("buyer-1", "sess-b03"):
        update_working_state(agent, messages)
        after_first = copy.deepcopy(agent.state.middle_context["globex_context"])
        update_working_state(agent, messages)
        after_second = copy.deepcopy(agent.state.middle_context["globex_context"])

    assert after_second["working"] == after_first["working"]
    assert after_second.get("latest_user_id") == after_first.get("latest_user_id")


@H_FAST
@given(
    batch_num=st.integers(min_value=1, max_value=20),
    price=st.integers(min_value=10, max_value=999),
    stock=st.integers(min_value=0, max_value=100),
)
def test_b05_visible_answer_request_preserves_prefix_identity(
    batch_num: int,
    price: int,
    stock: int,
) -> None:
    agent = _StubAgent()
    product_id = "P1001"
    sku_id = "P1001-S1"
    source_ref = f"ref-{batch_num}"
    payload = {
        "result_ref": source_ref,
        "observed_at": "2026-12-06T00:00:00Z",
        "hits": [
            {
                "product_id": product_id,
                "skus": [
                    {
                        "sku_id": sku_id,
                        "spec": "30L",
                        "price_major": price,
                        "currency": "CNY",
                        "stock": stock,
                    }
                ],
            }
        ],
    }

    call_block = ToolCallBlock(id="tc-1", name="product_search_tool", input={"query": "bag"})
    result_block = ToolResultBlock(
        id="tc-1",
        name="product_search_tool",
        output=json.dumps(payload, ensure_ascii=False),
    )
    history = [
        UserMsg("buyer-1", "找一个轻便背包"),
        AssistantMsg("commerce_concierge", [call_block]),
        UserMsg("tool", [result_block]),
        UserMsg("buyer-1", f"查看第{batch_num}批的历史SKU和单价"),
    ]
    tools = [{"type": "function", "function": {"name": "product_search_tool"}}]

    class _LocatorStore:
        async def batch_locator(self, buyer_id: str, session_id: str, number: int) -> dict:
            assert number == batch_num
            return {
                "source_ref": source_ref,
                "products": [{"product_id": product_id, "sku_ids": [sku_id]}],
            }

    async def _run() -> dict | None:
        with _shopping_ctx("buyer-1", "sess-b05"):
            return await visible_answer_request(
                agent,
                history,
                _LocatorStore(),
                preserve_prefix=True,
                tools=tools,
            )

    req = asyncio.run(_run())
    assert req is not None
    assert req["messages"][: len(history)] == history
    for orig, kept in zip(history, req["messages"][: len(history)]):
        assert kept is orig
    assert req["tools"] is tools
    assert req["tool_choice"].mode == "none"


@H_FAST
@given(
    tool_name=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz_",
        min_size=3,
        max_size=24,
    ).filter(
        lambda name: name
        not in {
            "show_shopping_form",
            "create_order_tool",
            "cancel_order_tool",
            "task_dispatch",
            "TaskCreate",
            "TaskUpdate",
            "TaskList",
            "TaskGet",
        }
    ),
    is_read_only=st.booleans(),
    repeat_setup=st.integers(min_value=1, max_value=4),
)
def test_b08_unlisted_non_readonly_tools_default_to_ask(
    tool_name: str,
    is_read_only: bool,
    repeat_setup: int,
) -> None:
    def _probe() -> str:
        return "ok"

    tool = FunctionTool(_probe, name=tool_name, is_read_only=is_read_only)
    agent = Agent(name="commerce_concierge", model=None, toolkit=Toolkit(tools=[tool]))
    for _ in range(repeat_setup):
        allow_business_tools(agent)

    perm_ctx: PermissionContext = agent.state.permission_context
    assert perm_ctx.enforce_allowlist is True
    for allowed_name, rules in perm_ctx.allow_rules.items():
        project_rules = [r for r in rules if r.source == "projectSettings"]
        assert len(project_rules) == 1, allowed_name

    call = ToolCallBlock(id="c-b08", name=tool_name, input={})
    decision = asyncio.run(agent._check_permission(call, {}))
    expected = PermissionBehavior.ALLOW if is_read_only else PermissionBehavior.ASK
    assert decision.behavior == expected


@H_FAST
@given(
    tool_names=st.lists(
        st.sampled_from(
            [
                *sorted(MEMORY_WRITE_TOOLS),
                "custom_write_tool",
                "external_sync_tool",
            ]
        ),
        min_size=1,
        max_size=5,
    ),
    reminder=st.booleans(),
)
def test_b09_partial_batch_confirm_rejected_and_notice_matches_tools(
    tool_names: list[str],
    reminder: bool,
) -> None:
    agent = _StubAgent()
    calls = [
        ToolCallBlock(
            id=f"call-{i}",
            name=name,
            input={"idx": i},
            state=ToolCallState.ASKING,
        )
        for i, name in enumerate(tool_names)
    ]
    agent.state.context.append(AssistantMsg(agent.name, calls))
    pending_ev = awaiting_event(agent)
    assert pending_ev is not None
    ids = [f"{pending_ev.reply_id}:{c.id}" for c in pending_ev.tool_calls]

    if len(calls) > 1:
        partial = [{"interrupt_id": ids[0], "approved": True}]
        with pytest.raises(ValueError):
            confirmation_inputs(agent, partial)

        duplicate = [{"interrupt_id": ids[0], "approved": True} for _ in ids]
        with pytest.raises(ValueError):
            confirmation_inputs(agent, duplicate)

    full = [{"interrupt_id": iid, "approved": (i % 2 == 0)} for i, iid in enumerate(ids)]
    event = confirmation_inputs(agent, full)
    assert len(event.confirm_results) == len(calls)
    assert all(r.rules is None for r in event.confirm_results)

    notice = pending_confirmation_notice(pending_ev, reminder=reminder)
    all_memory = all(c.name in MEMORY_WRITE_TOOLS for c in calls)
    assert ("长期记忆" in notice) == all_memory


@H_FAST
@given(
    max_sessions=st.integers(min_value=1, max_value=12),
    extra_sessions=st.integers(min_value=1, max_value=15),
    tools=st.lists(
        st.sampled_from(["product_search_tool", "query_order_tool", "category_insight_tool"]),
        min_size=1,
        max_size=6,
    ),
)
def test_b10_harness_lru_bound_and_cross_pod_roundtrip(
    max_sessions: int,
    extra_sessions: int,
    tools: list[str],
) -> None:
    seq = SequencingTracker(max_sessions=max_sessions)
    loop = LoopDetector(max_sessions=max_sessions)
    drift = DriftDetector(max_sessions=max_sessions)

    total = max_sessions + extra_sessions
    for i in range(total):
        sid = f"s-{i}"
        seq.record(sid, tools[i % len(tools)])
        loop.record(sid, tools[i % len(tools)])
        drift.start_turn(sid, f"轻便背包需求 {i}")

    assert len(seq._called) <= max_sessions
    assert len(loop._calls) <= max_sessions
    assert len(drift._traces) <= max_sessions

    target_sid = f"s-{total - 1}"
    for tool_name in tools:
        seq.record(target_sid, tool_name)
    drift.observe_action(
        target_sid,
        "product_search_tool",
        result_empty=False,
        blacklist_hits=["真皮"],
    )

    state = AgentState()
    seq.snapshot_to_state(target_sid, state)
    drift.snapshot_to_state(target_sid, state)

    restored_seq = SequencingTracker(max_sessions=max_sessions)
    restored_seq.hydrate_from_state(target_sid, state, replace=True)
    assert restored_seq.called(target_sid) == list(dict.fromkeys(seq.called(target_sid)))

    restored_drift = DriftDetector(max_sessions=max_sessions)
    restored_drift.hydrate_from_state(target_sid, state)
    assert restored_drift.original_query(target_sid) == drift.original_query(target_sid)
    assert restored_drift.export_session(target_sid) == drift.export_session(target_sid)


@H_FAST
@given(
    k_interleaved=st.integers(min_value=1, max_value=4),
    repeat_threshold=st.integers(min_value=2, max_value=4),
    extra_hard=st.integers(min_value=1, max_value=3),
    use_offset=st.booleans(),
)
def test_b11_loop_detector_interleaved_hard_stop_and_empty_streak(
    k_interleaved: int,
    repeat_threshold: int,
    extra_hard: int,
    use_offset: bool,
) -> None:
    hard_limit = repeat_threshold + extra_hard
    detector = LoopDetector(
        repeat_threshold=repeat_threshold,
        hard_limit=hard_limit,
        empty_streak_limit=3,
    )
    sid = "sess-b11"
    for cycle in range(1, hard_limit + 1):
        for tool_idx in range(k_interleaved):
            name = f"tool_{tool_idx}"
            args = {"q": f"item_{tool_idx}"}
            assert detector.should_block(sid, name, args) is None
            hint = detector.observe(sid, name, args, {"hits": [tool_idx]}, "success")
            if cycle < repeat_threshold:
                assert hint is None
            else:
                assert hint is not None

    for tool_idx in range(k_interleaved):
        assert detector.should_block(sid, f"tool_{tool_idx}", {"q": f"item_{tool_idx}"}) is not None

    empty_detector = LoopDetector(repeat_threshold=10, hard_limit=20, empty_streak_limit=3)
    sid2 = "sess-b11-empty"
    last_hint = None
    for i in range(3):
        args = {"query": f"q-{i}"}
        if use_offset:
            args["offset"] = i * 5
        last_hint = empty_detector.observe(sid2, "product_search_tool", args, {"hits": []}, "success")
    assert (last_hint is not None) == (not use_offset)


@H_FAST
@given(
    interval=st.integers(min_value=1, max_value=5),
    hits_seq=st.lists(
        st.lists(st.sampled_from(["真皮", "皮革", "金属"]), min_size=0, max_size=2),
        min_size=1,
        max_size=5,
    ),
)
def test_b12_drift_blacklist_accumulates_and_check_is_idempotent_same_round(
    interval: int,
    hits_seq: list[list[str]],
) -> None:
    detector = DriftDetector(check_interval=interval)
    sid = "sess-b12"
    detector.start_turn(sid, "不要真皮的轻便双肩包")

    expected_union: set[str] = set()
    for step in range(interval):
        step_hits = hits_seq[step % len(hits_seq)]
        expected_union.update(step_hits)
        detector.observe_action(
            sid,
            "product_search_tool",
            result_empty=False,
            blacklist_hits=step_hits,
        )

    assert detector.due(sid) is True
    signals_before = detector.computational_signals(sid)
    if expected_union:
        joined = " ".join(signals_before)
        assert all(tag in joined for tag in expected_union)

    report1 = asyncio.run(detector.check(sid))
    assert detector.due(sid) is False
    report2 = asyncio.run(detector.check(sid))
    assert report2.drifted is False
    if expected_union:
        assert report1.drifted is True


@H_FAST
@given(
    tag=st.sampled_from(
        [
            "system-reminder",
            "system-hint",
            "system-info",
            "shopping-state",
            "reviewed-capabilities",
            "skill-catalog",
            "buyer-preferences",
        ]
    ),
    closing=st.booleans(),
    ws_before=st.text(alphabet=" \t", max_size=3),
    ws_after=st.text(alphabet=" \t", max_size=3),
    upper=st.booleans(),
    prefix=st.text(alphabet="abcde12345 ", max_size=15),
    suffix=st.text(alphabet="abcde12345 ", max_size=15),
)
def test_b14_content_filter_strips_forged_boundary_tags(
    tag: str,
    closing: bool,
    ws_before: str,
    ws_after: str,
    upper: bool,
    prefix: str,
    suffix: str,
) -> None:
    rendered_tag = tag.upper() if upper else tag
    slash = "/" if closing else ""
    raw_tag = f"<{slash}{ws_before}{rendered_tag}{ws_after}>"
    hit, cleaned = sanitize_tool_output(f"{prefix}{raw_tag}{suffix}")
    assert hit is True
    assert raw_tag.lower() not in cleaned.lower()


@H_FAST
@given(
    secret=st.one_of(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",
            min_size=20,
            max_size=40,
        ).map(lambda s: "sk-" + s),
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/=_-",
            min_size=24,
            max_size=48,
        ).map(lambda s: "Bearer " + s),
        st.sampled_from(
            [
                "postgres://admin:pass#123@db.internal:5432/shop",
                "redis://:secret!pwd@cache.local:6379/0",
                "redis://default:secret!pwd@cache.local:6379/0",
                "mysql://root:pw$99@127.0.0.1:3306/app",
                "product_search_tool",
                "task_dispatch",
                "remember_preference_tool",
            ]
        ),
    ),
    prefix=st.text(alphabet="正常商品说明文字 ", max_size=20),
    closer=st.sampled_from(['"', ")", ",", "。", " ", ""]),
    cut_positions=st.lists(st.integers(min_value=0, max_value=120), min_size=1, max_size=12),
)
def test_b15_streaming_output_guard_redacts_under_arbitrary_chunking(
    secret: str,
    prefix: str,
    closer: str,
    cut_positions: list[int],
) -> None:
    full_text = f"{prefix}{secret}{closer}"
    full_safe, _ = audit_output(full_text)
    assert full_safe is False

    cuts = sorted({0, len(full_text), *(p % (len(full_text) + 1) for p in cut_positions)})
    chunks = [full_text[a:b] for a, b in zip(cuts, cuts[1:]) if a < b]

    guard = StreamingOutputGuard(enabled=True)
    streamed = "".join(guard.feed(chunk) for chunk in chunks) + guard.flush()
    assert guard.triggered is True
    assert secret not in streamed
    assert REDACTED in streamed
    if closer in {'"', ")", ",", "。"}:
        assert streamed.endswith(closer)


@H_FAST
@given(
    text=st.text(max_size=200),
    explicit_limit=st.integers(min_value=1, max_value=131072),
)
def test_b16_utf8_token_estimate_and_budget_call_output_limit(
    text: str,
    explicit_limit: int,
) -> None:
    expected = 0 if not text else max(1, math.ceil(len(text.encode("utf-8")) / 3))
    assert estimate_utf8_tokens(text) == expected

    call = BudgetCall(
        messages=[],
        tools=None,
        kwargs={"max_completion_tokens": explicit_limit},
    )
    assert call.output_limit == explicit_limit


@H_FAST
@given(
    requested_ids=st.lists(
        st.integers(min_value=1000, max_value=1020).map(lambda n: f"P{n}"),
        min_size=1,
        max_size=4,
        unique=True,
    ),
    extra_unverified=st.lists(
        st.integers(min_value=2000, max_value=2010).map(lambda n: f"P{n}"),
        min_size=0,
        max_size=3,
        unique=True,
    ),
    has_errors=st.booleans(),
)
def test_b18_trade_agent_error_does_not_mark_demanded_ids_unverified(
    requested_ids: list[str],
    extra_unverified: list[str],
    has_errors: bool,
) -> None:
    demands = " ".join(requested_ids)
    output = " ".join([*requested_ids, *extra_unverified])
    tool_errors = ["stock_error"] if has_errors else []
    unverified = _unverified_product_ids(
        output=output,
        demands=demands,
        verified_ids=set(),
        subagent_type="trade_agent",
        tool_errors=tool_errors,
    )
    if has_errors:
        assert unverified == set(extra_unverified)
    else:
        assert unverified == set(requested_ids) | set(extra_unverified)


@H_FAST
@given(
    finish_reason=st.sampled_from(["tool_calls", "stop", "length"]),
    has_tools=st.booleans(),
    has_text=st.booleans(),
)
def test_b19_response_contract_and_validated_stream_handle_stop_and_empty_length(
    finish_reason: str,
    has_tools: bool,
    has_text: bool,
) -> None:
    observed: list[dict] = []
    request = {
        "tools": [{"type": "function", "function": {"name": "product_search_tool"}}],
        "tool_choice": "auto",
    }
    contract = ResponseContract(request, lambda **kw: observed.append(kw))
    tool_calls = (
        [SimpleNamespace(function=SimpleNamespace(name="product_search_tool"))]
        if has_tools
        else []
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(
                    content="ok" if has_text else "",
                    tool_calls=tool_calls,
                ),
            )
        ]
    )

    if has_tools and finish_reason == "length":
        with pytest.raises(ModelProtocolViolation) as exc:
            contract.completion(response)
        assert exc.value.code == "incomplete_tool_response"
    else:
        contract.completion(response)
        statuses = [o["protocol_status"] for o in observed if "protocol_status" in o]
        assert len(statuses) == 1
        if finish_reason == "length" and not has_tools and not has_text:
            assert statuses[0] == "empty_truncated_response"
            obs = ResponseObservation(
                reason="length",
                saw_tool=False,
                saw_text=False,
                protocol_status=statuses[0],
            )
            assert obs.empty_truncated is True
        else:
            assert statuses[0] == "valid"

    if has_tools and finish_reason in {"tool_calls", "stop"}:
        class _Chunk:
            def __init__(self, fr: str | None, name_part: str) -> None:
                self.choices = [
                    SimpleNamespace(
                        index=0,
                        finish_reason=fr,
                        delta=SimpleNamespace(
                            content="",
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    function=SimpleNamespace(name=name_part),
                                )
                            ]
                            if name_part
                            else [],
                        ),
                    )
                ]

            def model_copy(self, deep: bool = True):
                return copy.deepcopy(self)

        class _CloseableStream:
            def __init__(self, items: list) -> None:
                self._items = items
                self.closed = False

            def __aiter__(self):
                async def _gen():
                    for item in self._items:
                        yield item

                return _gen()

            async def close(self) -> None:
                self.closed = True

        async def _consume() -> tuple[list, bool]:
            src = _CloseableStream(
                [_Chunk(None, "product_"), _Chunk(finish_reason, "search_tool")]
            )
            stream = ValidatedStream(src, ResponseContract(request, lambda **kw: None))
            emitted = [c async for c in stream]
            return emitted, src.closed

        emitted, closed = asyncio.run(_consume())
        assert len(emitted) == 2
        assert closed is True


@H_FAST
@given(
    buyer_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=6, max_size=14).map(lambda s: "buyer_" + s),
    session_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=6, max_size=14).map(lambda s: "sess_" + s),
    run_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=6, max_size=14).map(lambda s: "run_" + s),
    phone=st.from_regex(r"1[3-9]\d{9}", fullmatch=True),
    email_user=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=3, max_size=8),
    status=st.sampled_from(["completed", "stopped", "failed"]),
)
def test_b21_badcase_sanitization_and_signal_collection(
    buyer_id: str,
    session_id: str,
    run_id: str,
    phone: str,
    email_user: str,
    status: str,
) -> None:
    email = f"{email_user}@example.com"
    raw = f"buyer={buyer_id} session={session_id} run={run_id} tel={phone} mail={email}"
    cleaned = _sanitize_text(raw, sensitive_ids=(buyer_id, session_id, run_id))
    assert buyer_id not in cleaned
    assert session_id not in cleaned
    assert run_id not in cleaned
    assert phone not in cleaned
    assert email not in cleaned

    events = [
        {"type": "CUSTOM", "name": "model.fallback", "value": {"reason": "timeout"}},
    ]
    signals, _, _ = _collect_run_signals(
        status,
        events,
        sensitive_ids=(buyer_id, session_id, run_id),
    )
    assert "event:model_fallback" in signals
    if status == "stopped":
        assert "status:stopped" in signals


def test_b21_export_badcases_filters_before_limit(tmp_path: Path) -> None:
    db_path = tmp_path / "journal.db"
    out_path = tmp_path / "badcases.jsonl"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE agui_runs (run_id TEXT, session_id TEXT, buyer_id TEXT, input_json TEXT, status TEXT, created_at REAL)"
    )
    conn.execute(
        "CREATE TABLE agui_events (run_id TEXT, seq INTEGER, event_json TEXT)"
    )
    for i in range(10):
        conn.execute(
            "INSERT INTO agui_runs VALUES (?, ?, ?, ?, ?, ?)",
            (f"ok-{i}", f"t-ok-{i}", "buyer_ok_1", "{}", "completed", 100.0 + i),
        )
    for i in range(4):
        conn.execute(
            "INSERT INTO agui_runs VALUES (?, ?, ?, ?, ?, ?)",
            (f"bad-{i}", f"t-bad-{i}", "buyer_bad_1", "{}", "stopped", 10.0 + i),
        )
    conn.commit()
    conn.close()

    exported = export_badcases(db_path, out_path, limit=3)
    assert len(exported) == 3
    text = out_path.read_text(encoding="utf-8")
    assert "buyer_bad_1" not in text
    assert "t-bad-0" not in text


@H_FAST
@given(
    alias=st.sampled_from(_TYPE_ALIASES["水壶"]),
    upper=st.booleans(),
    pad_left=st.text(alphabet=" \t", max_size=2),
    pad_right=st.text(alphabet=" \t", max_size=2),
)
def test_b23_water_bottle_aliases_and_unknown_type_error(
    alias: str,
    upper: bool,
    pad_left: str,
    pad_right: str,
) -> None:
    variant = f"{pad_left}{alias.upper() if upper else alias}{pad_right}"
    assert normalize_product_type(variant) == "水壶"
    assert infer_product_type(f"轻便 {variant}") == "水壶"

    with pytest.raises(ValueError) as exc:
        ProductSearchSpec(normalized_query="杯子", product_type="完全不存在的未知品类XYZ")
    msg = str(exc.value)
    for known in KNOWN_PRODUCT_TYPES:
        assert known in msg


@H_FAST
@given(
    good_ids=st.lists(
        st.integers(min_value=1001, max_value=1015).map(lambda n: f"P{n}"),
        min_size=2,
        max_size=5,
        unique=True,
    ),
    filtered_ids=st.lists(
        st.integers(min_value=1020, max_value=1030).map(lambda n: f"P{n}"),
        min_size=1,
        max_size=3,
        unique=True,
    ),
)
def test_b24_candidate_projection_reconciles_verified_and_excludes_filtered(
    good_ids: list[str],
    filtered_ids: list[str],
) -> None:
    proj = ProductCandidateProjection("找轻便背包")
    first_hits = [{"product_id": pid, "default_sku_id": f"{pid}-S1"} for pid in good_ids]
    assert proj.apply(
        {
            "tool": "product_search_tool",
            "recall_strategy": "vector",
            "result_ref": "ref-1",
            "hits": first_hits,
            "filtered_out": [{"product_id": pid} for pid in filtered_ids],
        }
    )
    assert proj.apply(
        {
            "tool": "product_search_tool",
            "recall_strategy": "vector",
            "result_ref": "ref-empty",
            "hits": [],
        }
    )

    assert proj.result is not None

    chosen = [good_ids[-1], good_ids[0]]
    reply = (
        f"推荐 {chosen[0]} 和 {chosen[1]}。\n\n"
        f"### 不推荐\n- {filtered_ids[0]}\n"
    )
    extracted = _extract_recommended_product_ids(reply, set(good_ids) | set(filtered_ids))
    assert extracted == chosen

    assert proj.reconcile_with_reply(reply) is True
    reconciled_ids = [h["product_id"] for h in proj.result["hits"]]
    assert reconciled_ids == chosen
    assert set(reconciled_ids).isdisjoint(filtered_ids)


@H_FAST
@given(
    family_idx=st.integers(min_value=0, max_value=len(FAMILIES) - 1),
    accessory_suffix=st.sampled_from(["带收纳盒", "送收纳袋", "含防雨罩", "附充电线"]),
)
def test_b25_media_key_brand_isolation_and_gx_suffix_stripping(
    family_idx: int,
    accessory_suffix: str,
) -> None:
    lingua_record = {
        "brand": "Lingua",
        "evaluation_family": family_idx,
        "title": "Lingua Generic Item",
    }
    assert _resolve_media_key(lingua_record) == FAMILIES[family_idx]

    roamix_record = {
        "brand": "Roamix",
        "evaluation_family": family_idx,
        "title": f"Roamix 轻便双肩包 GX-30L {accessory_suffix}",
    }
    assert _resolve_media_key(roamix_record) == "backpack"
