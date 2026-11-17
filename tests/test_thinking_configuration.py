# -*- coding: utf-8 -*-
"""Thinking 开关为三态；在真实 SDK 的 HTTP 请求边界验证主模型和回退模型。"""
from dataclasses import replace
import json

import httpx
import pytest
from app.infrastructure.agent_types import UserMsg

from app.infrastructure.llm import create_chat_model
from app.infrastructure.settings import load_settings
from app.infrastructure.throttle import GatewayThrottle
from tests.test_retrieval import _settings


@pytest.mark.parametrize("value,expected", [
    (None, None), ("", None), ("  ", None), ("1", True), ("true", True),
    (" TRUE ", True), ("0", False), ("false", False), ("False", False),
])
def test_thinking_configuration_is_explicit_and_optional(monkeypatch, tmp_path, value, expected):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    if value is None:
        monkeypatch.delenv("LLM_ENABLE_THINKING", raising=False)
    else:
        monkeypatch.setenv("LLM_ENABLE_THINKING", value)
    assert load_settings(require_llm_key=False).llm_enable_thinking is expected


@pytest.mark.parametrize("value", ["yes", "2", "invalid-sensitive-value"])
def test_invalid_thinking_configuration_is_rejected_without_echo(monkeypatch, value):
    monkeypatch.setenv("LLM_ENABLE_THINKING", value)
    with pytest.raises(ValueError, match="LLM_ENABLE_THINKING") as error:
        load_settings(require_llm_key=False)
    assert value not in str(error.value)


@pytest.mark.parametrize("enabled", [None, True, False])
@pytest.mark.parametrize("fallback", [False, True])
async def test_factory_sends_only_explicit_thinking_choice_to_primary_and_fallback(tmp_path, enabled, fallback):
    requests = []
    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if fallback and payload["model"] == "fixture-primary":
            return httpx.Response(429, json={"error": {"message": "rate limit", "type": "rate_limit"}})
        return httpx.Response(200, json={
            "id": "response", "object": "chat.completion", "created": 1, "model": payload["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "完成"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        })
    config = replace(_settings(tmp_path), llm_model="fixture-primary", llm_api_key="fixture-key",
                     llm_base_url="https://fixture.invalid/v1", llm_fallback_model="fixture-backup" if fallback else "",
                     llm_max_retries=0, llm_enable_thinking=enabled)
    model = create_chat_model(config, stream=False, throttle=GatewayThrottle(1, 0))
    clients = [model, *([model._fallback] if model._fallback else [])]
    try:
        for candidate in clients:
            await candidate.client.close()
            candidate.client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await model([UserMsg("buyer", "挑选通勤背包")])
        assert [request["model"] for request in requests] == ["fixture-primary", *(["fixture-backup"] if fallback else [])]
        for request in requests:
            assert "enable_thinking" in request if enabled is not None else "enable_thinking" not in request
            if enabled is not None:
                assert request["enable_thinking"] is enabled
            assert "reasoning_effort" not in request
    finally:
        for candidate in clients:
            await candidate.client.close()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "base_url,model_name,expect_disabled",
    [
        ("https://api.deepseek.com/v1", "deepseek-flash", True),
        ("https://proxy.example.invalid/v1", "deepseek-chat", True),
        ("https://fixture.invalid/v1", "fixture-primary", False),
        ("https://dashscope.aliyuncs.com/compatible-mode/v1", "deepseek-v3.2", False),
    ],
)
async def test_deepseek_forced_tool_choice_disables_thinking_without_mutating_shared_config(
    tmp_path, stream, base_url, model_name, expect_disabled
):
    from app.infrastructure.agent_types import ToolChoice

    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "product_search_tool", "arguments": "{}"},
                    }
                ],
            }
            finish = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "已完成"}
            finish = "stop"
        body = {
            "id": f"resp-{len(requests)}",
            "object": "chat.completion",
            "created": 1,
            "model": payload["model"],
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        if payload.get("stream"):
            chunks = [
                {
                    "id": f"resp-{len(requests)}",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": payload["model"],
                    "choices": [{"index": 0, "delta": {"content": "已完成"}, "finish_reason": "stop"}],
                },
                {
                    "id": f"resp-{len(requests)}",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": payload["model"],
                    "choices": [],
                    "usage": body["usage"],
                },
            ]
            sse = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json=body)

    config = replace(
        _settings(tmp_path),
        llm_model=model_name,
        llm_api_key="fixture-key",
        llm_base_url=base_url,
        llm_fallback_model="",
        llm_max_retries=0,
        llm_enable_thinking=None,
    )
    model = create_chat_model(config, stream=stream, throttle=GatewayThrottle(1, 0))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "product_search_tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    try:
        await model.client.close()
        model.client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        first = await model(
            [UserMsg("buyer", "重新查询 P1003-S1")],
            tools=tools,
            tool_choice=ToolChoice(mode="product_search_tool"),
        )
        if hasattr(first, "__aiter__"):
            async for _ in first:
                pass
        second = await model([UserMsg("buyer", "继续说明")], tools=tools, tool_choice=ToolChoice(mode="auto"))
        if hasattr(second, "__aiter__"):
            async for _ in second:
                pass
        assert len(requests) == 2
        if expect_disabled:
            assert requests[0]["thinking"] == {"type": "disabled"}
        else:
            assert "thinking" not in requests[0]
        assert "thinking" not in requests[1]
        assert model.extra_body is None
    finally:
        await model.client.close()


async def test_deepseek_structured_output_succeeds_on_first_forced_attempt(tmp_path):
    from pydantic import BaseModel

    class Summary(BaseModel):
        goal: str

    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "id": "resp-structured",
                "object": "chat.completion",
                "created": 1,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-structured",
                                    "type": "function",
                                    "function": {
                                        "name": "generate_structured_output",
                                        "arguments": '{"goal":"背包"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )

    config = replace(
        _settings(tmp_path),
        llm_model="deepseek-flash",
        llm_api_key="fixture-key",
        llm_base_url="https://api.deepseek.com/v1",
        llm_fallback_model="",
        llm_max_retries=0,
    )
    model = create_chat_model(config, stream=False, throttle=GatewayThrottle(1, 0))
    try:
        await model.client.close()
        model.client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        result = await model.generate_structured_output([UserMsg("buyer", "整理目标")], Summary)
        assert result.content == {"goal": "背包"}
        assert len(requests) == 1
        assert requests[0]["tool_choice"] == {"type": "function", "function": {"name": "generate_structured_output"}}
        assert requests[0]["thinking"] == {"type": "disabled"}
    finally:
        await model.client.close()


@pytest.mark.parametrize(
    "base_url,model_name,expect_reasoning_field",
    [
        ("https://api.deepseek.com/v1", "deepseek-flash", True),
        ("https://proxy.example.invalid/v1", "deepseek-chat", True),
        ("https://fixture.invalid/v1", "fixture-primary", False),
        ("https://dashscope.aliyuncs.com/compatible-mode/v1", "deepseek-v3.2", False),
    ],
)
async def test_deepseek_tool_calls_backfill_reasoning_content_and_isolate_other_gateways(
    tmp_path, base_url, model_name, expect_reasoning_field
):
    from copy import deepcopy
    from app.infrastructure.agent_types import (
        Msg,
        TextBlock,
        ThinkingBlock,
        ToolCallBlock,
        ToolResultBlock,
        ToolResultState,
    )

    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "id": "resp-followup",
                "object": "chat.completion",
                "created": 1,
                "model": payload["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
            },
        )

    history = [
        UserMsg("buyer", "查 P1003-S1"),
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ThinkingBlock(thinking="先核验石墨黑"),
                ToolCallBlock(id="call-with-think", name="product_search_tool", input='{"sku_id":"P1003-S1"}'),
            ],
        ),
        Msg(
            name="tool",
            role="assistant",
            content=[
                ToolResultBlock(
                    id="call-with-think",
                    name="product_search_tool",
                    output='{"stock":80}',
                    state=ToolResultState.SUCCESS,
                ),
            ],
        ),
        Msg(name="assistant", role="assistant", content=[TextBlock(text="第一轮已完成")]),
        UserMsg("buyer", "再核对一次"),
        Msg(
            name="assistant",
            role="assistant",
            content=[
                ToolCallBlock(id="call-no-think", name="product_search_tool", input='{"sku_id":"P1003-S1"}'),
            ],
        ),
        Msg(
            name="tool",
            role="assistant",
            content=[
                ToolResultBlock(
                    id="call-no-think",
                    name="product_search_tool",
                    output='{"stock":79}',
                    state=ToolResultState.SUCCESS,
                ),
            ],
        ),
    ]
    snapshot = deepcopy([m.model_dump() for m in history])
    config = replace(
        _settings(tmp_path),
        llm_model=model_name,
        llm_api_key="fixture-key",
        llm_base_url=base_url,
        llm_fallback_model="",
        llm_max_retries=0,
    )
    model = create_chat_model(config, stream=False, throttle=GatewayThrottle(1, 0))
    try:
        await model.client.close()
        model.client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await model(history)
        assert len(requests) == 1
        sent = requests[0]["messages"]
        tool_assistants = [m for m in sent if m.get("role") == "assistant" and m.get("tool_calls")]
        plain_assistants = [m for m in sent if m.get("role") == "assistant" and not m.get("tool_calls")]
        assert len(tool_assistants) == 2
        assert len(plain_assistants) == 1
        assert "reasoning_content" not in plain_assistants[0]
        if expect_reasoning_field:
            assert tool_assistants[0]["reasoning_content"] == "先核验石墨黑"
            assert tool_assistants[1]["reasoning_content"] == ""
        else:
            assert all("reasoning_content" not in m for m in tool_assistants)
        assert [m.model_dump() for m in history] == snapshot
    finally:
        await model.client.close()


@pytest.mark.parametrize("prompt_layout", ["legacy_system", "stable_prefix"])
async def test_deepseek_forced_recheck_followup_carries_reasoning_content_and_keeps_prefix_append(
    tmp_path, prompt_layout
):
    from app.infrastructure.agent_types import FunctionTool, TextBlock, ToolChunk, Toolkit
    from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
    from app.infrastructure.context_governance import ContextAwareAgent, LayeredContextMiddleware
    from app.infrastructure.context_usage import context_usage_sink

    requests = []
    usage = []

    def sse_response(chunks):
        body = "".join("data: " + json.dumps(c, ensure_ascii=False) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        call_no = len(requests)
        model_id = payload["model"]
        u = {"prompt_tokens": 100 + call_no * 10, "completion_tokens": 10, "total_tokens": 110 + call_no * 10}
        if call_no == 1:
            return sse_response([
                {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": model_id,
                 "choices": [{"index": 0, "delta": {"reasoning_content": "step1思考"}, "finish_reason": None}]},
                {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": model_id,
                 "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call-t1", "type": "function", "function": {"name": "product_search_tool", "arguments": '{"sku_id":"P1003-S1"}'}}]}, "finish_reason": "tool_calls"}]},
                {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": model_id, "choices": [], "usage": u},
            ])
        if call_no == 2:
            return sse_response([
                {"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": model_id,
                 "choices": [{"index": 0, "delta": {"content": "首轮库存 80"}, "finish_reason": "stop"}]},
                {"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": model_id, "choices": [], "usage": u},
            ])
        if call_no == 3:
            assert payload["stream"] is False
            assert payload["thinking"] == {"type": "disabled"}
            assert payload["tool_choice"] == {"type": "function", "function": {"name": "product_search_tool"}}
            return httpx.Response(
                200,
                json={
                    "id": "c3",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call-t2",
                                "type": "function",
                                "function": {"name": "product_search_tool", "arguments": '{"sku_id":"P1003-S1"}'},
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }],
                    "usage": u,
                },
            )
        return sse_response([
            {"id": "c4", "object": "chat.completion.chunk", "created": 1, "model": model_id,
             "choices": [{"index": 0, "delta": {"reasoning_content": "复查完成"}, "finish_reason": None}]},
            {"id": "c4", "object": "chat.completion.chunk", "created": 1, "model": model_id,
             "choices": [{"index": 0, "delta": {"content": '{"stock":79}'}, "finish_reason": "stop"}]},
            {"id": "c4", "object": "chat.completion.chunk", "created": 1, "model": model_id, "choices": [], "usage": u},
        ])

    async def product_search_tool(sku_id: str) -> ToolChunk:
        return ToolChunk(content=[TextBlock(text=json.dumps({"sku_id": sku_id, "stock": 80 - len(requests) // 2}))])

    config = replace(
        _settings(tmp_path),
        llm_model="deepseek-flash",
        llm_api_key="fixture-key",
        llm_base_url="https://api.deepseek.com/v1",
        llm_fallback_model="",
        llm_max_retries=0,
    )
    model = create_chat_model(config, stream=True, throttle=GatewayThrottle(1, 0))
    ctx_token = ShoppingContext.set(ShoppingContextSnapshot("s-deepseek", "buyer", "zh-CN", "CNY"))
    usage_token = context_usage_sink.set(usage.append)
    try:
        await model.client.close()
        model.client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        agent = ContextAwareAgent(
            "agent",
            "只读导购",
            model,
            toolkit=Toolkit(tools=[FunctionTool(product_search_tool, is_read_only=True)]),
            middlewares=[LayeredContextMiddleware(None, prompt_layout=prompt_layout)],
        )
        await agent.reply(UserMsg("buyer", "查 P1003-S1 库存"))
        out = await agent.reply(UserMsg("buyer", "重新调用商品工具查询 P1003-S1 当前库存，仅返回 JSON"))
        assert "79" in out.get_text_content()
        assert len(requests) == 4
        call4_tool_assistants = [
            m for m in requests[3]["messages"] if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        assert len(call4_tool_assistants) == 2
        assert call4_tool_assistants[0]["reasoning_content"] == "step1思考"
        assert call4_tool_assistants[1]["reasoning_content"] == ""
        expected_comparisons = (
            ["first_request", "append", "append", "append"]
            if prompt_layout == "stable_prefix"
            else ["first_request", "append", "rewrite", "append"]
        )
        assert [u["prompt_cache"]["prefix_comparison"] for u in usage] == expected_comparisons
        assert model.stream is True
    finally:
        context_usage_sink.reset(usage_token)
        ShoppingContext.reset(ctx_token)
        await model.client.close()

