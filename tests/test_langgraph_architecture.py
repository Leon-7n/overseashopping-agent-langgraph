# -*- coding: utf-8 -*-
"""LangGraph 架构级集成单测。

验证项目已完成向单一 LangGraph / LangChain 编排架构的重构：
- CompiledStateGraph 拓扑与节点完整性
- OpenAIChatModel(BaseChatModel) 与 FunctionTool -> StructuredTool 双向桥接
- ReAct 多步循环（prepare_turn -> decide -> reasoning -> acting -> decide -> reasoning -> finalize）
- 原生 langgraph.types.interrupt(...) 挂起与 Command(resume=...) 检查点恢复
"""
from __future__ import annotations

import json

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.application.agents.tool_confirmation import MemoryPermissionMiddleware
from app.infrastructure.agent_types import (
    ChatResponse,
    FunctionTool,
    OpenAICredential,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolChunk,
    Toolkit,
    UserMsg,
)
from app.infrastructure.langgraph_agent import Agent, GraphTurnState, LangGraphAgent
from app.infrastructure.llm import ThrottledChatModel
from app.infrastructure.throttle import GatewayThrottle


class _StubReActModel(ThrottledChatModel):
    """本地无网络桩模型：首轮发出指定工具调用，次轮返回最终答复。"""

    def __init__(self, tool_name: str, tool_args: dict, final_text: str = "已完成") -> None:
        super().__init__(
            credential=OpenAICredential(api_key="test-key", base_url="http://127.0.0.1:9/v1"),
            model="langgraph-test-model",
            throttle=GatewayThrottle(max_concurrency=2, min_interval_seconds=0),
            max_transient_retries=0,
            max_retries=0,
        )
        self._tool_name = tool_name
        self._tool_args = tool_args
        self._final_text = final_text
        self.calls = 0

    async def _invoke_upstream(self, messages, tools, tool_choice, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return ChatResponse(
                content=[
                    ToolCallBlock(
                        id="lg-call-1",
                        name=self._tool_name,
                        input=json.dumps(self._tool_args, ensure_ascii=False),
                    ),
                ],
                is_last=True,
            )
        return ChatResponse(content=[TextBlock(text=self._final_text)], is_last=True)


class _SimpleChatStub(_StubReActModel):
    """仅返回纯文本的 BaseChatModel 桩，用于验证 LangChain ainvoke 协议。"""

    async def _invoke_upstream(self, messages, tools, tool_choice, **kwargs):
        self.calls += 1
        return ChatResponse(content=[TextBlock(text=self._final_text)], is_last=True)


def test_langgraph_compiled_graph_topology_and_nodes():
    model = _SimpleChatStub("unused", {})
    agent = Agent("main", "系统提示词", model)
    assert isinstance(agent, LangGraphAgent)
    assert isinstance(agent.graph, CompiledStateGraph)
    assert isinstance(agent.checkpointer, MemorySaver)

    graph_nodes = set(agent.graph.get_graph().nodes.keys())
    expected_nodes = {
        "__start__",
        "prepare_turn",
        "decide",
        "compress",
        "reasoning",
        "acting",
        "hitl_interrupt",
        "finalize",
        "__end__",
    }
    assert expected_nodes <= graph_nodes


async def test_langgraph_react_multistep_loop_and_langchain_bridges():
    # 1. 验证 LangChain BaseChatModel 与 StructuredTool 桥接契约
    chat_stub = _SimpleChatStub("unused", {}, final_text="LangChain接口正常")
    assert isinstance(chat_stub, BaseChatModel)
    ai_reply = await chat_stub.ainvoke([HumanMessage(content="你好")])
    assert isinstance(ai_reply, AIMessage)
    assert ai_reply.content == "LangChain接口正常"

    executed: list[str] = []

    async def lookup_sku(sku_id: str) -> ToolChunk:
        """按 SKU 查询测试库存。

        Args:
            sku_id (`str`): SKU 编码。
        """
        executed.append(sku_id)
        return ToolChunk(content=[TextBlock(text=json.dumps({"sku_id": sku_id, "stock": 12}))])

    fn_tool = FunctionTool(lookup_sku, is_read_only=True, is_concurrency_safe=True)
    lc_tool = fn_tool.as_langchain_tool()
    assert isinstance(lc_tool, StructuredTool)
    direct_out = await lc_tool.ainvoke({"sku_id": "SKU-CHECK"})
    assert json.loads(direct_out) == {"sku_id": "SKU-CHECK", "stock": 12}

    # 2. 验证真实 StateGraph 多步 ReAct 执行路径
    executed.clear()
    react_model = _StubReActModel(
        tool_name="lookup_sku",
        tool_args={"sku_id": "P1003-S1"},
        final_text="P1003-S1 库存充足。",
    )
    agent = Agent(
        "search_worker",
        "严格核对库存",
        react_model,
        toolkit=Toolkit(tools=[fn_tool]),
    )

    try:
        visited_nodes: list[str] = []
        initial: GraphTurnState = {
            "inputs": UserMsg("buyer", "查 P1003-S1 库存"),
            "iteration": 0,
            "pending_tool_calls": [],
            "last_assistant_msg": None,
            "final_msg": None,
            "finished_reason": "stop",
            "awaiting_confirmation": False,
            "compressed_once": False,
            "enable_langgraph_interrupt": False,
            "route": "decide",
        }
        config = {"configurable": {"thread_id": "react-loop-trace"}}
        async for update in agent.graph.astream(initial, config=config, stream_mode="updates"):
            visited_nodes.extend(update.keys())

        assert visited_nodes == [
            "prepare_turn",
            "decide",
            "reasoning",
            "acting",
            "decide",
            "reasoning",
            "finalize",
        ]
        assert executed == ["P1003-S1"]
        assert react_model.calls == 2
        assert "库存充足" in agent.state.context[-1].get_text_content()
    finally:
        await chat_stub.client.close()
        await react_model.client.close()


@pytest.mark.parametrize("approved", [True, False])
async def test_langgraph_native_interrupt_and_command_resume(approved: bool):
    writes: list[str] = []

    async def remember_preference_tool(statement: str) -> ToolChunk:
        """保存测试长期偏好。

        Args:
            statement (`str`): 偏好描述。
        """
        writes.append(statement)
        return ToolChunk(content=[TextBlock(text="偏好已保存")])

    model = _StubReActModel(
        tool_name="remember_preference_tool",
        tool_args={"statement": "喜欢亚麻材质"},
        final_text="已处理您的偏好请求。",
    )
    checkpointer = MemorySaver()
    agent = Agent(
        "main_agent",
        "需要买家确认长期记忆写入",
        model,
        toolkit=Toolkit(tools=[FunctionTool(remember_preference_tool)]),
        middlewares=[MemoryPermissionMiddleware()],
        checkpointer=checkpointer,
    )
    config = {"configurable": {"thread_id": f"hitl-thread-{approved}"}}
    initial: GraphTurnState = {
        "inputs": UserMsg("buyer", "记住我喜欢亚麻材质"),
        "iteration": 0,
        "pending_tool_calls": [],
        "last_assistant_msg": None,
        "final_msg": None,
        "finished_reason": "stop",
        "awaiting_confirmation": False,
        "compressed_once": False,
        "enable_langgraph_interrupt": True,
        "route": "decide",
    }

    try:
        # 第一阶段：触发 MemoryPermissionMiddleware -> ASK -> langgraph.types.interrupt 挂起
        first_updates: list[dict] = []
        async for chunk in agent.graph.astream(initial, config=config, stream_mode="updates"):
            first_updates.append(chunk)

        assert writes == [], "审批前不能执行敏感工具"
        assert any("__interrupt__" in chunk for chunk in first_updates)
        interrupt_payload = next(c["__interrupt__"][0].value for c in first_updates if "__interrupt__" in c)
        assert interrupt_payload["tool_calls"][0]["name"] == "remember_preference_tool"

        snapshot = await agent.graph.aget_state(config)
        assert snapshot.next == ("hitl_interrupt",)

        # 第二阶段：通过 LangGraph Command(resume=...) 恢复执行直到 finalize
        resumed_updates: list[dict] = []
        async for chunk in agent.graph.astream(
            Command(resume={"approved": approved}),
            config=config,
            stream_mode="updates",
        ):
            resumed_updates.append(chunk)

        resumed_nodes = [name for chunk in resumed_updates for name in chunk.keys()]
        assert "hitl_interrupt" in resumed_nodes
        assert "finalize" in resumed_nodes

        if approved:
            assert "acting" in resumed_nodes
            assert writes == ["喜欢亚麻材质"]
        else:
            assert "acting" not in resumed_nodes
            assert writes == []

        call_blocks = [
            b
            for m in agent.state.context
            for b in m.content
            if isinstance(b, ToolCallBlock) and b.id == "lg-call-1"
        ]
        assert len(call_blocks) == 1
        assert call_blocks[0].state == (
            ToolCallState.FINISHED if approved else ToolCallState.DENIED
        )
        assert model.calls == 2
    finally:
        await model.client.close()
