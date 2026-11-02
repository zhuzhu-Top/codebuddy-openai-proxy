from __future__ import annotations

import asyncio
import json

from codebuddy_openai_proxy.responses import (
    chat_stream_to_response_sse,
    chat_to_response,
    response_sse,
    responses_to_chat,
)


def test_responses_request_converts_messages_tools_and_results() -> None:
    chat = responses_to_chat(
        {
            "model": "zhuzhu-model-1",
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "Be concise"}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "add"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "add",
                    "arguments": '{"a":1,"b":2}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "3",
                },
                {"type": "additional_tools", "tools": []},
                {"type": "configuration_update", "reasoning_effort": "high"},
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "add",
                    "description": "Add",
                    "parameters": {"type": "object"},
                },
                {"type": "namespace", "name": "ignored"},
            ],
            "reasoning": {"effort": "high", "summary": "auto"},
            "max_output_tokens": 123,
        }
    )
    assert chat["messages"][0] == {"role": "system", "content": "Be concise"}
    assert chat["messages"][2]["tool_calls"][0]["id"] == "call_1"
    assert chat["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "3",
    }
    assert chat["tools"][0]["function"]["name"] == "add"
    assert len(chat["tools"]) == 1
    assert chat["reasoning_effort"] == "high"
    assert chat["reasoning_summary"] == "auto"
    assert chat["max_tokens"] == 123


def test_reasoning_is_forwarded_without_tools() -> None:
    chat = responses_to_chat(
        {
            "model": "zhuzhu-model-1",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "think"}],
                }
            ],
            "reasoning": {"effort": "high"},
        }
    )
    assert chat["reasoning_effort"] == "high"


def test_codex_boilerplate_is_not_forwarded_upstream() -> None:
    chat = responses_to_chat(
        {
            "model": "zhuzhu-model-1",
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "You are a coding agent running in the Codex CLI, "
                                "a terminal-based coding assistant."
                            ),
                        }
                    ],
                },
                {
                    "type": "message",
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "<skills_instructions>large catalog",
                        }
                    ],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Keep me"}],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {"type": "object"},
                },
                {
                    "type": "function",
                    "name": "request_plugin_install",
                    "parameters": {"type": "object"},
                },
                {"type": "namespace", "name": "ignored"},
            ],
        }
    )
    assert chat["messages"] == [{"role": "user", "content": "Keep me"}]
    assert [tool["function"]["name"] for tool in chat["tools"]] == ["exec_command"]


def test_chat_completion_converts_to_responses_sse() -> None:
    response = chat_to_response(
        {
            "id": "chatcmpl-1",
            "created": 123,
            "model": "real-model",
            "choices": [
                {
                    "message": {
                        "content": "done",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "write",
                                    "arguments": '{"path":"a"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
            },
        },
        {"model": "zhuzhu-model-1", "stream": True},
    )
    assert response["model"] == "zhuzhu-model-1"
    assert response["output"][0]["content"][0]["text"] == "done"
    assert response["output"][1]["call_id"] == "call_1"
    assert response["usage"]["total_tokens"] == 5

    payload = b"".join(response_sse(response)).decode()
    assert "event: response.output_text.delta" in payload
    assert "event: response.function_call_arguments.done" in payload
    assert "event: response.completed" in payload
    completed = [
        json.loads(line[6:])
        for line in payload.splitlines()
        if line.startswith("data: ")
    ][-1]
    assert completed["response"]["status"] == "completed"


async def test_chat_stream_is_translated_incrementally_with_reasoning() -> None:
    chunks = [
        {"choices": [{"delta": {"reasoningContent": "check "}}]},
        {"choices": [{"delta": {"reasoning_content": "done"}}]},
        {"choices": [{"delta": {"content": "answer"}}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 0},
                "prompt_cache_hit_tokens": 2,
            },
        },
    ]

    async def lines():
        for chunk in chunks:
            yield f"data: {json.dumps(chunk)}"
            yield ""
        yield "data: [DONE]"
        yield ""

    events = [
        json.loads(part.decode().split("data: ", 1)[1])
        async for part in chat_stream_to_response_sse(
            lines(), {"model": "test", "reasoning": {"effort": "high"}}
        )
    ]

    types = [event["type"] for event in events]
    assert types.index("response.reasoning_summary_text.delta") < types.index(
        "response.output_text.delta"
    )
    assert [
        event["delta"]
        for event in events
        if event["type"] == "response.reasoning_summary_text.delta"
    ] == ["check ", "done"]
    assert events[-1]["response"]["usage"]["total_tokens"] == 5
    assert events[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] == 2


def test_prompt_cache_key_is_forwarded_to_chat() -> None:
    chat = responses_to_chat({"model": "m", "input": [], "prompt_cache_key": "run_1"})
    assert chat["prompt_cache_key"] == "run_1"


async def test_response_stream_sends_heartbeat_while_upstream_is_quiet() -> None:
    async def lines():
        await asyncio.sleep(0.12)
        yield "data: [DONE]"
        yield ""

    stream = chat_stream_to_response_sse(
        lines(),
        {"model": "test"},
        heartbeat_seconds=0.1,
    )
    assert b"response.created" in await anext(stream)
    assert await anext(stream) == b": keepalive\n\n"
    await stream.aclose()
