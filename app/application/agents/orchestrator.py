# -*- coding: utf-8 -*-
"""MainAgentOrchestrator

应用层编排入口：
    1. 把会话快照写入 ShoppingContext（ContextVar，工具与子 Agent 透明可读）；
    2. 长期记忆读路径：买家偏好经 PreferenceSelector 按本轮 query 相关性挑选后，
       有变化时随本轮输入注入一条 <buyer-preferences> hint 消息（dislike 不参与截断）；
    3. 消费 MainAgent 的 reply_stream 类型化事件流并映射到 TradeEventBus：
       TextBlockDeltaEvent → token.delta
       Task* 工具结果      → plan.update（从 AgentState.tasks_context 快照）
       （业务工具的 tool.invoke / tool.result 与 agent.dispatch 由工具自身发布）
    4. 上下文压缩检测：本轮结束后 AgentState.summary 发生变化即发布 context.compressed；
    5. 上游瞬时错误（限流/并发/5xx）有界重试；
    6. 结束后发布 final.result / error，落盘 AgentState，返回最终文本。

为何重试要放在这一层：模型层只对"建流阶段"的异常重试，而 OpenAI 兼容网关常把
限流错误写在 SSE 流中间（报 openai.APIError），此时已经走出模型层重试范围，不兜底就会
整轮失败。重试期间前端可能看到重复的流式片段，final.result 到达时会被覆盖。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Optional

from app.infrastructure.agent_types import (
    AssistantMsg,
    Msg,
    ReplyEndEvent,
    ReplyFinishedReason,
    TextBlock,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    UserConfirmResultEvent,
    UserMsg,
)
from app.infrastructure.context_governance import ContextCapacityError
from app.infrastructure.langgraph_agent import Agent
from app.infrastructure.model_recovery import IncompleteModelResponse

from app.application.agents.main_agent import SessionRegistry
from app.application.agents.product_candidate_projection import ProductCandidateProjection
from app.application.agents.selected_skill import SelectedSkill, SELECTION_ERROR, preload_selected_skill
from app.application.agents.turn_hydration import build_preference_inputs, hydrate_turn_inputs
from app.application.agents.turn_streaming import (
    consume_agent_reply,
    pending_confirmation_notice as _pending_confirmation_notice,
)
from app.application.harness.assertions import SequencingTracker
from app.application.harness.drift_detector import DriftDetector
from app.application.harness.loop_detector import LoopDetector
from app.application.memory.preference_selector import (
    PreferenceSelector,
    render_preference_lines,
)
from app.domain.buyer.preference import PreferenceStore
from app.domain.session.ports.conversation_store import (
    ConversationEventRecord,
    ConversationStore,
    ConversationTurn,
)
from app.domain.session.ports.session_store import SessionStore  # noqa: F401 —— 保留类型引用
from app.infrastructure.cache.semantic_cache import SemanticCache
from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
from app.infrastructure.eventbus import TradeEventBus, observe_run_events
from app.infrastructure.budget import estimate_utf8_tokens, init_budget, remember_verified_result, get_budget, rule_fallback_text
from app.infrastructure.security.output_guard import audit_output
from app.infrastructure.transient import is_transient_error
from app.infrastructure.capability_registry import CapabilityVersionChanged
from app.infrastructure.prompt_registry import PromptContractChanged

from app.infrastructure.operational_metrics import begin_request, finish_request

logger = logging.getLogger(__name__)

# 上游瞬时故障判据与模型层共用同一份（app/infrastructure/transient.py），避免两处标记表漂移。
# 模型层已做一轮退避重试 + 备用模型回退，这里是最外层兜底：覆盖模型层之外
# （工具、子 Agent 调度、事件消费）招致的瞬时失败。
_MAX_TURN_RETRIES = 2
_RETRY_BASE_SECONDS = 6.0


@dataclass(frozen=True)
class SubmitIntentInput:
    shopping_session_id: str
    buyer_id: str
    locale: str
    currency: str
    raw_query: str
    selected_skill: SelectedSkill | None = None
    confirmations: tuple[dict, ...] = ()
    model_override: dict | None = None  # 仅后台可信入口可提供，HTTP 不解析此字段。
    workflow_template_id: str | None = None


@dataclass(frozen=True)
class SubmitIntentOutput:
    shopping_session_id: str
    final_text: str
    error: str | None = None
    error_code: str | None = None


class MainAgentOrchestrator:
    def __init__(
        self,
        sessions: SessionRegistry,
        bus: TradeEventBus,
        preference_store: PreferenceStore,
        conversation_store: Optional[ConversationStore] = None,
        semantic_cache: Optional[SemanticCache] = None,
        output_guard_enabled: bool = True,
        sequencing_tracker: Optional[SequencingTracker] = None,
        loop_detector: Optional[LoopDetector] = None,
        token_budget_total: int = 0,
        drift_detector: Optional[DriftDetector] = None,
        observe_drift_in_orchestrator: bool = True,
        preference_selector: Optional[PreferenceSelector] = None,
        preference_top_k: int = 5,
        session_lease_factory: Callable[..., Any] | None = None,
        trade_state_provider: Callable[[str, str], Awaitable[dict]] | None = None,
        evidence_store: Any = None,
        workflow_router: Any = None,
    ) -> None:
        self._workflow_router = workflow_router
        self._evidence_store = evidence_store
        self._trade_state_provider = trade_state_provider
        self._session_lease_factory = session_lease_factory
        self._sessions = sessions
        self._bus = bus
        self._preference_store = preference_store
        self._conversation_store = conversation_store
        self._semantic_cache = semantic_cache
        self._output_guard_enabled = output_guard_enabled
        self._sequencing_tracker = sequencing_tracker
        self._loop_detector = loop_detector
        self._token_budget_total = token_budget_total
        self._drift_detector = drift_detector
        self._observe_drift_in_orchestrator = observe_drift_in_orchestrator
        self._preference_selector = preference_selector or PreferenceSelector()
        self._preference_top_k = preference_top_k
        # 两种 HTTP 入口共用锁，防止同进程并发修改同一个 AgentState。
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._native_observer: ContextVar[Callable[[Any], None] | None] = ContextVar(
            "globex_native_event_observer", default=None,
        )

    async def available_skills(self, buyer_id: str | None = None) -> dict:
        """买家只读目录：与主 Agent 的实际业务工具集合及资料版本保持一致。"""
        factory = getattr(self._sessions, "_main_factory", None)
        registry = getattr(factory, "capability_registry", None)
        if registry is None:
            raise RuntimeError("选购方案服务尚未配置")
        available = {tool.name for tool in [*factory._search_factory.build_tools(), *factory._trade_factory.build_tools()]}

        def read():
            digest = registry.version_fingerprint()
            # metadata 在同一个读取事务中复核 digest；发布竞争不可返回错配的版本。
            metadata = registry.metadata(available_tools=available, expected_digest=digest)
            fields = ("id", "version", "title", "description", "scope", "content_hash", "expires_at")
            return {"capability_digest": digest,
                    "skills": [{key: item[key] for key in fields} for item in metadata]}

        result = await asyncio.to_thread(read)
        personal = getattr(factory, "buyer_skill_store", None)
        if buyer_id and personal is not None:
            result["skills"] = [*await asyncio.to_thread(personal.list, buyer_id), *result["skills"]]
        return result

    def _emit_workflow_reply(
        self,
        session_id: str,
        agent: Any,
        intent: SubmitIntentInput,
        final_text: str,
        *,
        reply_id: str | None = None,
    ) -> None:
        agent.state.context.append(UserMsg(intent.buyer_id, intent.raw_query))
        assistant_msg = AssistantMsg(agent.name, [TextBlock(text=final_text)])
        agent.state.context.append(assistant_msg)
        observer = self._native_observer.get()
        reply_id = reply_id or uuid.uuid4().hex
        block_id = uuid.uuid4().hex
        if observer is not None:
            observer(TextBlockStartEvent(reply_id=reply_id, block_id=block_id))
            if final_text:
                observer(TextBlockDeltaEvent(reply_id=reply_id, block_id=block_id, delta=final_text))
            observer(TextBlockEndEvent(reply_id=reply_id, block_id=block_id, text=final_text))
            observer(
                ReplyEndEvent(
                    reply_id=reply_id,
                    finished_reason=ReplyFinishedReason.STOP,
                    final_msg=assistant_msg,
                )
            )
        if final_text:
            self._bus.publish(session_id, "token.delta", {"name": agent.name, "token": final_text})

    def _guard_final_text(self, session_id: str, text: str) -> str:
        """L4 输出审核：最终回复推给买家前脱敏内部信息。

        命中只脱敏并发一条告警事件，**不阻断回复**：
        一条误判不应让整轮对话失败。
        """
        if not self._output_guard_enabled or not text:
            return text
        safe, cleaned = audit_output(text)
        if not safe:
            logger.warning("L4 输出审核命中敏感内容，已脱敏（会话 %s）", session_id)
            self._bus.publish(session_id, "error", {"message": "输出审核命中内部信息，已脱敏后下发"})
        return cleaned

    async def handle_intent(
        self,
        intent: SubmitIntentInput,
        event_observer: Callable[[Any], None] | None = None,
        use_semantic_cache: bool = True,
        fresh_session: bool = False,
        persistence_guard: Callable[[], bool] | None = None,
    ) -> SubmitIntentOutput:
        lock = self._session_locks.setdefault(intent.shopping_session_id, asyncio.Lock())
        async with lock, AsyncExitStack() as stack:
            if self._session_lease_factory is not None:
                lease = await stack.enter_async_context(self._session_lease_factory(intent.shopping_session_id))
                caller_guard = persistence_guard
                persistence_guard = lambda: lease.is_valid() and (caller_guard is None or caller_guard())
                fresh_session = True
            if fresh_session:
                await self._sessions.invalidate(intent.shopping_session_id)
            observer_token = self._native_observer.set(event_observer)
            metrics = begin_request()
            metrics_status = "error"
            try:
                result = await self._handle_intent(
                    intent,
                    use_semantic_cache=use_semantic_cache,
                    fresh_session=fresh_session,
                    persistence_guard=persistence_guard,
                )
                metrics_status = "error" if result.error else "success"
                return result
            except asyncio.CancelledError:
                metrics_status = "cancelled"
                raise
            finally:
                self._native_observer.reset(observer_token)
                summary = finish_request(metrics, metrics_status)
                self._bus.publish(intent.shopping_session_id, "usage.summary", summary)

    async def _handle_intent(
        self, intent: SubmitIntentInput, *, use_semantic_cache: bool = True,
        fresh_session: bool = False,
        persistence_guard: Callable[[], bool] | None = None,
    ) -> SubmitIntentOutput:
        session_id = intent.shopping_session_id
        snapshot = ShoppingContextSnapshot(
            shopping_session_id=session_id,
            buyer_id=intent.buyer_id,
            locale=intent.locale,
            currency=intent.currency,
        )
        token = ShoppingContext.set(snapshot)
        started_at = time.monotonic()
        # 本轮 Token 预算（TOKEN_BUDGET_TOTAL=0时为 None，不启用四档降级）
        init_budget(self._token_budget_total)
        # 开始录事件轨迹（本轮结束后批量入库）
        trace = self._bus.subscribe(session_id) if self._conversation_store else None
        final_text = ""
        agent = None
        pre_turn_state = None
        state_rolled_back = False
        persisted_ok = False
        selected_reference = None
        selection_loaded = False
        selection_id = uuid.uuid4().hex if intent.selected_skill else None
        def selected_event(status, **details):
            if intent.selected_skill:
                self._bus.publish(session_id, "skill.preload", {
                    "operationId": selection_id, "source": "server_preload", "status": status,
                    **intent.selected_skill.payload(), **details})
        candidate_projection = ProductCandidateProjection(intent.raw_query)
        def collect_candidates(event):
            if event.shopping_session_id == session_id and event.type == "tool.result":
                if candidate_projection.apply(event.payload):
                    remember_verified_result("products", candidate_projection.result)
        try:
            selected_event("reading")
            agent = await self._sessions.get_or_create(session_id, **({"model_override": intent.model_override} if intent.model_override else {}))
            if self._sequencing_tracker is not None:
                self._sequencing_tracker.hydrate_from_state(session_id, agent.state, replace=True)
            if self._drift_detector is not None:
                self._drift_detector.hydrate_from_state(session_id, agent.state, replace=True)
                self._drift_detector.start_turn(session_id, intent.raw_query)
            pre_turn_state = agent.state.model_copy(deep=True) if hasattr(agent.state, "model_copy") else None
            from app.application.agents.tool_confirmation import awaiting_event, confirmation_inputs
            pending=awaiting_event(agent)
            if intent.confirmations:
                incoming=confirmation_inputs(agent,intent.confirmations)
                final_text=self._guard_final_text(session_id, await self._consume_reply(session_id,agent,incoming))
                self._bus.publish(session_id,"final.result",{"text":final_text})
                return SubmitIntentOutput(shopping_session_id=session_id,final_text=final_text)
            if pending is not None:
                observer=self._native_observer.get()
                if observer is not None:observer(pending)
                final_text=_pending_confirmation_notice(pending, reminder=True)
                return SubmitIntentOutput(shopping_session_id=session_id,final_text=final_text)
            if intent.selected_skill:
                factory = getattr(self._sessions, "_main_factory", None)
                selected_reference, metadata = await preload_selected_skill(intent.selected_skill,
                    registry=getattr(factory, "capability_registry", None), agent=agent,
                    buyer_id=intent.buyer_id, session_id=session_id, persistence_guard=persistence_guard,
                    personal_store=getattr(factory, "buyer_skill_store", None))
                selection_loaded = True
                selected_event("used", **metadata)
            summary_before = agent.state.summary
            # 语义缓存：仅首轮（无历史上下文）且非写操作意图时尝试命中，命中则零模型调用
            has_history = bool(agent.state.context)
            trade_state = await self._trade_state_provider(intent.buyer_id, session_id) if self._trade_state_provider else {}
            remember_verified_result("trade", trade_state)
            has_trade_state = bool(trade_state.get("orders") or trade_state.get("pending_confirmations"))
            private_store = getattr(getattr(self._sessions, "_main_factory", None), "buyer_skill_store", None)
            has_private_skills = bool(await asyncio.to_thread(private_store.list, intent.buyer_id)) if private_store is not None else False
            use_semantic_cache = use_semantic_cache and not has_trade_state and intent.selected_skill is None and not has_private_skills
            cached = await self._lookup_cache(intent, has_history) if use_semantic_cache else None
            if cached is not None:
                final_text = self._guard_final_text(session_id, cached)
                self._bus.publish(session_id, "final.result", {"text": final_text})
                return SubmitIntentOutput(shopping_session_id=session_id, final_text=final_text)

            if self._workflow_router is not None:
                workflow_reply_id = uuid.uuid4().hex
                with observe_run_events(collect_candidates):
                    routed_text = await self._workflow_router.try_handle(
                        intent=intent,
                        agent=agent,
                        trade_state=trade_state,
                        event_observer=self._native_observer.get(),
                        reply_id=workflow_reply_id,
                    )
                if routed_text is not None:
                    final_text = self._guard_final_text(session_id, routed_text)
                    self._emit_workflow_reply(
                        session_id,
                        agent,
                        intent,
                        final_text,
                        reply_id=workflow_reply_id,
                    )
                    if candidate_projection.reconcile_with_reply(final_text):
                        remember_verified_result("products", candidate_projection.result)
                    self._bus.publish(session_id, "final.result", {"text": final_text})
                    return SubmitIntentOutput(shopping_session_id=session_id, final_text=final_text)

            inputs = await hydrate_turn_inputs(
                agent=agent,
                buyer_id=intent.buyer_id,
                session_id=session_id,
                main_factory=getattr(self._sessions, "_main_factory", None),
                build_inputs=lambda: self._build_inputs(intent, session_id),
                selected_reference=selected_reference,
                evidence_store=self._evidence_store,
                trade_state=trade_state,
                has_trade_state=has_trade_state,
                has_trade_provider=self._trade_state_provider is not None,
            )

            pre_turn_state = agent.state.model_copy(deep=True) if hasattr(agent.state, "model_copy") else None
            with observe_run_events(collect_candidates):
                final_text = await self._reply_with_retry(session_id, agent, inputs)
            final_text = self._guard_final_text(session_id, final_text)
            if candidate_projection.reconcile_with_reply(final_text):
                remember_verified_result("products", candidate_projection.result)
            await self._check_drift(session_id)

            self._publish_compression(session_id, agent, summary_before)
            self._bus.publish(session_id, "final.result", {"text": final_text})
            if use_semantic_cache:
                await self._remember_cache(intent, final_text, has_history)
            return SubmitIntentOutput(shopping_session_id=session_id, final_text=final_text)
        except IncompleteModelResponse as err:
            final_text = self._guard_final_text(
                session_id,
                err.partial_text + ('\n\n' if err.partial_text else '') + str(err),
            )
            return SubmitIntentOutput(shopping_session_id=session_id, final_text=final_text,
                error=str(err), error_code='MODEL_RESPONSE_INCOMPLETE')
        except ContextCapacityError:
            if agent is not None and pre_turn_state is not None:
                agent.state = pre_turn_state
                state_rolled_back = True
            final_text="本次比较的内容超过安全上下文容量。原始记录已保留，请缩小商品范围或分批比较；不会自动重放交易操作。"
            return SubmitIntentOutput(shopping_session_id=session_id,final_text=final_text,error=final_text,error_code="CONTEXT_CAPACITY_EXCEEDED")
        except (CapabilityVersionChanged, PromptContractChanged):
            final_text="选购环境已更新，旧记录仍保留。请在新会话中继续本次需求。"
            return SubmitIntentOutput(shopping_session_id=session_id,final_text=final_text,error=final_text,error_code="SESSION_VERSION_CHANGED")
        except asyncio.CancelledError:
            if not selection_loaded:
                selected_event("error", error="所选方案读取已中断，请重新选择后重试。")
            # 断开 SSE 连接会取消本轮；保留中断事实，不能继续后台生成或记成成功。
            final_text = "[cancelled] 本轮执行已中断"
            self._bus.publish(session_id, "error", {"message": "本轮执行已中断", "cancelled": True})
            raise
        except Exception as err:  # noqa: BLE001 —— 兜底转事件，避免长任务静默失败
            if intent.selected_skill and not selection_loaded:
                selected_event("error", error=SELECTION_ERROR)
                final_text = "[error] " + SELECTION_ERROR
                self._bus.publish(session_id, "error", {"message": SELECTION_ERROR})
                return SubmitIntentOutput(shopping_session_id=session_id, final_text=final_text, error=SELECTION_ERROR)
            budget = get_budget()
            if budget is not None and budget.fallback_used:
                # SDK 的摘要工具模式可能拒绝规则文本；退出摘要流程后仍给出确定的规则结果。
                final_text = self._guard_final_text(session_id, rule_fallback_text())
                if candidate_projection.reconcile_with_reply(final_text):
                    remember_verified_result("products", candidate_projection.result)
                self._bus.publish(session_id, "final.result", {"text": final_text, "budget_fallback": True})
                return SubmitIntentOutput(shopping_session_id=session_id, final_text=final_text)
            if intent.confirmations and agent is not None:
                # 恢复失败时重新投影尚未决议的原生调用，避免页面丢失确认入口。
                pending=awaiting_event(agent)
                observer=self._native_observer.get()
                if pending is not None and observer is not None:observer(pending)
            logger.exception("MainAgent 异常")
            self._bus.publish(session_id, "error", {"message": str(err)})
            final_text = f"[error] {err}"
            return SubmitIntentOutput(shopping_session_id=session_id, final_text=final_text, error=str(err))
        finally:
            try:
                # 租约有效性只是快速拦截；持久 store 在事务内以 fence/revision 拒绝旧写。
                if persistence_guard is None or persistence_guard():
                    if agent is not None and not state_rolled_back:
                        if self._sequencing_tracker is not None:
                            self._sequencing_tracker.snapshot_to_state(session_id, agent.state)
                        if self._drift_detector is not None:
                            self._drift_detector.snapshot_to_state(session_id, agent.state)
                    persisted = await self._sessions.persist(session_id)
                    persisted_ok = persisted is not False
                    if persisted_ok and (persistence_guard is None or persistence_guard()):
                        await self._record_conversation(intent, final_text, int((time.monotonic() - started_at) * 1000), trace)
                        if self._evidence_store is not None:
                            if candidate_projection.has_result:
                                # 与本轮前端卡片共享投影规则，精确多商品对比不会被最后一个工具结果覆盖。
                                await self._evidence_store.save(intent.buyer_id, session_id, "products", candidate_projection.result)
                                await self._evidence_store.save(intent.buyer_id, session_id, "display_batch", candidate_projection.result)
                            await self._evidence_store.save(intent.buyer_id, session_id, "conversation", {"buyer": intent.raw_query, "agent": final_text})
                else:
                    await self._sessions.invalidate(session_id)
            finally:
                if trace is not None:
                    self._bus.unsubscribe(session_id, trace)
                if self._sequencing_tracker is not None and (state_rolled_back or not persisted_ok):
                    self._sequencing_tracker.reset(session_id)
                if self._loop_detector is not None:
                    self._loop_detector.reset(session_id)
                if self._drift_detector is not None:
                    self._drift_detector.reset(session_id)
                ShoppingContext.reset(token)

    async def _preference_scope(self, buyer_id: str) -> str | None:
        """买家当前偏好的指纹，作为语义缓存的分桶维度。

        用**全量偏好**而不是本轮选中的子集：选中子集随 query 变，拿它做 key
        会让缓存碎成一盘沙。全量偏好只在真正新增/撤回时变，恰好是正确的失效时机。
        """
        try:
            preferences = await self._preference_store.list_by_buyer(buyer_id)
        except Exception as err:  # noqa: BLE001
            logger.warning("读取偏好指纹失败，本轮跳过缓存：%s", type(err).__name__)
            return None
        if not preferences:
            return ""
        return hashlib.sha256(
            render_preference_lines(preferences).encode(),
        ).hexdigest()[:16]

    @staticmethod
    def _model_cache_scope():
        context = ShoppingContext.current()
        snapshot = getattr(context, 'model_snapshot', None)
        return ':' + snapshot['fingerprint'] if snapshot else ''

    async def _lookup_cache(self, intent: SubmitIntentInput, has_history: bool) -> Optional[str]:
        """语义缓存查询；命中时发 cache.hit 事件让过程可见（不静默复用）。"""
        if self._semantic_cache is None:
            return None
        scope = await self._preference_scope(intent.buyer_id)
        if scope is None:
            return None
        hit = await self._semantic_cache.lookup(
            intent.buyer_id,
            intent.raw_query,
            has_history,
            scope=scope + self._model_cache_scope(),
        )
        if hit is None:
            return None
        logger.info("语义缓存命中（%.4f）：%s", hit.similarity, intent.raw_query)
        self._bus.publish(
            intent.shopping_session_id,
            "cache.hit",
            {"similarity": hit.similarity, "matched_query": hit.matched_query},
        )
        return hit.reply

    async def _remember_cache(
        self, intent: SubmitIntentInput, final_text: str, has_history: bool,
    ) -> None:
        if self._semantic_cache is None:
            return
        scope = await self._preference_scope(intent.buyer_id)
        if scope is None:
            return
        await self._semantic_cache.remember(
            intent.buyer_id,
            intent.raw_query,
            final_text,
            has_history,
            scope=scope + self._model_cache_scope(),
        )

    async def _record_conversation(
        self,
        intent: SubmitIntentInput,
        final_text: str,
        latency_ms: int,
        trace: Optional[asyncio.Queue],
    ) -> None:
        """对话流水 + 事件轨迹入库。写库失败只告警，不影响已经返回给买家的结果。"""
        if self._conversation_store is None:
            return
        session_id = intent.shopping_session_id
        events: list[ConversationEventRecord] = []
        if trace is not None:
            self._bus.unsubscribe(session_id, trace)
            while not trace.empty():
                event = trace.get_nowait()
                # token.delta 量大且已被 final.result 汇总，不入库
                if event.type == "token.delta":
                    continue
                events.append(
                    ConversationEventRecord(
                        session_id=session_id,
                        type=event.type,
                        payload=event.payload if isinstance(event.payload, dict) else {"value": event.payload},
                        occurred_at=event.occurred_at,
                    ),
                )
        try:
            await self._conversation_store.touch_session(
                session_id, intent.buyer_id, intent.locale, intent.currency,
            )
            await self._conversation_store.append_turn(
                ConversationTurn(
                    session_id=session_id,
                    buyer_id=intent.buyer_id,
                    role="buyer",
                    content=intent.raw_query,
                ),
            )
            await self._conversation_store.append_turn(
                ConversationTurn(
                    session_id=session_id,
                    buyer_id=intent.buyer_id,
                    role="agent",
                    content=final_text,
                    latency_ms=latency_ms,
                ),
            )
            await self._conversation_store.append_events(events)
        except Exception as err:  # noqa: BLE001
            logger.warning("对话记录写入失败：%s（%s）", session_id, err)

    async def _reply_with_retry(self, session_id: str, agent: Agent, inputs: list[Msg]) -> str:
        """跑一轮 Agent 并映射事件流；上游瞬时错误按指数退避重试。"""
        if getattr(getattr(agent, 'model', None), '_recovery_mode', 'off') == 'bounded':
            # 恢复已收敛到单次模型请求；不能在外层重跑整轮 Agent 或交易工具。
            return await self._consume_reply(session_id, agent, inputs)
        last_error: Exception | None = None
        for attempt in range(_MAX_TURN_RETRIES + 1):
            try:
                return await self._consume_reply(session_id, agent, inputs)
            except Exception as err:  # noqa: BLE001
                if not is_transient_error(err) or attempt >= _MAX_TURN_RETRIES:
                    raise
                last_error = err
                # 指数退避：网关速率类限流对固定间隔重试不敏感
                delay = _RETRY_BASE_SECONDS * (3**attempt)
                logger.warning(
                    "上游瞬时故障，%.0fs 后重试（第 %d/%d 次）：%s",
                    delay,
                    attempt + 1,
                    _MAX_TURN_RETRIES,
                    err,
                )
                self._bus.publish(
                    session_id,
                    "error",
                    {"message": f"上游瞬时故障，正在重试：{err}", "retrying": True},
                )
                # 重试时不再重复送入 inputs，避免上下文里出现两次买家发言
                inputs = []
                await asyncio.sleep(delay)
        raise last_error if last_error else RuntimeError("reply 重试耗尽")

    async def _consume_reply(self, session_id: str, agent: Agent, inputs: list[Msg] | UserConfirmResultEvent) -> str:
        return await consume_agent_reply(
            session_id=session_id,
            agent=agent,
            inputs=inputs,
            bus=self._bus,
            get_observer=self._native_observer.get,
            output_guard_enabled=self._output_guard_enabled,
            on_tool_result=self._observe_for_drift,
        )

    def _observe_for_drift(self, session_id: str, tool_name: Optional[str], event: Any) -> None:
        if self._drift_detector is None or not self._observe_drift_in_orchestrator or not tool_name:
            return
        text = ""
        try:
            blocks = getattr(event, "output", None) or []
            text = "\n".join(
                str(getattr(block, "text", "") or (block.get("text", "") if isinstance(block, dict) else ""))
                for block in blocks
            )
        except Exception:  # noqa: BLE001 —— 观测不能影响主链路
            text = ""
        # “无候选”的判据：检索类工具返回的 hits 为空
        result_empty = bool(text) and ('"hits": []' in text or '"hits":[]' in text)
        self._drift_detector.observe_action(
            session_id, f"{tool_name} {text[:200]}", result_empty=result_empty, tokens=estimate_utf8_tokens(text),
        )

    async def _check_drift(self, session_id: str) -> None:
        """轮末漂移判定：命中只发事件 + 记日志。

        不在这里改写回复——本轮已结束，注入纠正提示已经来不及了；
        漂移信号的价值在于**被看见**（进事件流与 trace，供 bad case 回收）。
        """
        if self._drift_detector is None:
            return
        try:
            report = await self._drift_detector.check(session_id)
        except Exception as err:  # noqa: BLE001
            logger.warning("漂移检测异常，忽略：%s", err)
            return
        if report.drifted:
            logger.warning("检测到静默漂移（会话 %s）：%s", session_id, report.reasons or report.verdict)
            self._bus.publish(
                session_id,
                "error",
                {
                    "message": "检测到可能的目标漂移",
                    "reasons": report.reasons,
                    "verdict": report.verdict,
                },
            )

    def _publish_compression(self, session_id: str, agent: Agent, summary_before: str | None) -> None:
        summary_after = agent.state.summary
        governance = getattr(agent.state, 'middle_context', {}).get('globex_context', {})
        report = governance.get('last_compaction', {})
        if summary_after == summary_before and not report.get('archived_results'):
            return
        self._bus.publish(session_id, 'context.compressed', {
            'summary_length':len(summary_after or ''), 'context_messages':len(agent.state.context),
            'checkpoint_id':governance.get('checkpoint_id'), **report})

    async def _build_inputs(self, intent: SubmitIntentInput, session_id: str) -> list[Msg]:
        return await build_preference_inputs(
            buyer_id=intent.buyer_id,
            raw_query=intent.raw_query,
            session_id=session_id,
            preference_store=self._preference_store,
            preference_selector=self._preference_selector,
            preference_top_k=self._preference_top_k,
            evidence_store=self._evidence_store,
        )
