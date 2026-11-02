from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

import httpx

from .config import (
    DEFAULT_REASONING_SUMMARY,
    REASONING_EFFORTS,
    REASONING_SUMMARIES,
    Settings,
)
from .credentials import CredentialProvider, Credentials

REASONING_KEYS = ("reasoning_effort", "reasoningEffort", "reasoning_summary")


class RequestValidationError(ValueError):
    pass


def conversation_id(body: dict[str, Any]) -> str:
    """Return the CodeBuddy conversation id that keys its prompt cache.

    CodeBuddy only reuses a cached prefix within one X-Conversation-ID, so a
    random id per request never hits. Clients may pin it with OpenAI's
    ``prompt_cache_key``; otherwise the opening system and user messages,
    which stay fixed for one conversation, identify it.
    """
    key = body.get("prompt_cache_key")
    if not isinstance(key, str) or not key:
        opening: list[Any] = []
        for role in ("system", "user"):
            message = next(
                (
                    item
                    for item in body.get("messages") or []
                    if isinstance(item, dict) and item.get("role") == role
                ),
                None,
            )
            opening.append(message.get("content") if message else None)
        key = json.dumps([body.get("model"), *opening], ensure_ascii=False)
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def prepare_upstream_body(body: dict[str, Any]) -> dict[str, Any]:
    result = {**body, "stream": True}
    result.pop("prompt_cache_key", None)
    _validate_openai_options(result)
    options = result.get("stream_options")
    if not isinstance(options, dict):
        options = {}
    result["stream_options"] = {**options, "include_usage": True}

    reasoning = result.pop("reasoning", None)
    if isinstance(reasoning, dict):
        for source, target in (
            ("effort", "reasoning_effort"),
            ("summary", "reasoning_summary"),
        ):
            if reasoning.get(source) is not None and target not in result:
                result[target] = reasoning[source]
    effort = result.get("reasoning_effort", result.get("reasoningEffort"))
    if effort is not None:
        if not isinstance(effort, str) or effort not in REASONING_EFFORTS:
            supported = ", ".join(sorted(REASONING_EFFORTS))
            raise RequestValidationError(
                f"reasoning_effort must be one of: {supported}"
            )
        result["reasoning_effort"] = effort
        result["reasoningEffort"] = effort
    summary = result.get("reasoning_summary")
    if summary is None:
        result.pop("reasoning_summary", None)
        if effort not in (None, "none"):
            result["reasoning_summary"] = DEFAULT_REASONING_SUMMARY
    elif not isinstance(summary, str) or summary not in REASONING_SUMMARIES:
        supported = ", ".join(sorted(REASONING_SUMMARIES))
        raise RequestValidationError(f"reasoning_summary must be one of: {supported}")

    tool_choice = result.get("tool_choice")
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function = tool_choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        tools = result.get("tools")
        if not isinstance(name, str) or not name:
            raise RequestValidationError(
                "tool_choice.function.name must be a non-empty string"
            )
        if not isinstance(tools, list):
            raise RequestValidationError(
                "A function tool_choice requires a tools array"
            )
        selected = [
            tool
            for tool in tools
            if isinstance(tool, dict)
            and isinstance(tool.get("function"), dict)
            and tool["function"].get("name") == name
        ]
        if not selected:
            raise RequestValidationError(
                f"tool_choice refers to unknown function: {name}"
            )
        # CodeBuddy rejects OpenAI's named-choice object. Requiring the sole
        # selected tool preserves the same behavior.
        result["tools"] = selected
        result["tool_choice"] = "required"

    messages = result.get("messages")
    if isinstance(messages, list):
        result["messages"] = [_normalize_message(message) for message in messages]
    return result


def _normalize_message(message: Any) -> Any:
    if not isinstance(message, dict):
        return message
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return message
    # CodeBuddy rejects tool call arguments that are not JSON strings, while
    # several OpenAI clients replay them as decoded objects.
    normalized_calls = []
    for call in tool_calls:
        function = call.get("function") if isinstance(call, dict) else None
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(function, dict) and not isinstance(arguments, str):
            encoded = json.dumps(
                {} if arguments is None else arguments, ensure_ascii=False
            )
            call = {**call, "function": {**function, "arguments": encoded}}
        normalized_calls.append(call)
    return {**message, "tool_calls": normalized_calls}


def _validate_openai_options(body: dict[str, Any]) -> None:
    n = body.get("n", 1)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise RequestValidationError("n must be a positive integer")
    if n != 1:
        raise RequestValidationError(
            "CodeBuddy only supports n=1; multiple choices are unavailable"
        )
    if body.get("stop") is not None:
        raise RequestValidationError(
            "CodeBuddy does not reliably support stop sequences"
        )
    if body.get("logprobs") is True or body.get("top_logprobs") is not None:
        raise RequestValidationError("CodeBuddy does not provide log probabilities")
    response_format = body.get("response_format")
    if response_format is not None:
        if not isinstance(response_format, dict):
            raise RequestValidationError("response_format must be an object")
        format_type = response_format.get("type")
        if format_type not in {"text", "json_object"}:
            raise RequestValidationError(
                "response_format.type must be 'text' or 'json_object'"
            )


def build_headers(
    settings: Settings,
    credentials: Credentials,
    model: str,
    conversation: str | None = None,
) -> dict[str, str]:
    request_id = uuid.uuid4().hex
    headers = {
        "Authorization": f"Bearer {credentials.access_token}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "X-Requested-With": "XMLHttpRequest",
        "X-Agent-Intent": "craft",
        "X-Model-ID": model,
        "X-Request-ID": request_id,
        "X-Trace-ID": request_id,
        "X-Conversation-ID": conversation or request_id,
        "X-Conversation-Request-ID": request_id,
        "X-Conversation-Message-ID": uuid.uuid4().hex,
        "X-Request-Trace-Id": str(uuid.uuid4()),
        "X-IDE-Type": "CodeBuddyIDE",
        "X-IDE-Name": "CodeBuddyIDE",
        "X-IDE-Version": settings.ide_version,
        "X-Product-Version": settings.product_version,
        "X-Product": "SaaS",
        "X-Env-ID": "production",
        "User-Agent": f"CodeBuddyIDE/{settings.ide_version}",
    }
    if credentials.user_id:
        headers["X-User-Id"] = credentials.user_id
    if credentials.enterprise_id:
        headers["X-Enterprise-Id"] = credentials.enterprise_id
        headers["X-Tenant-Id"] = credentials.enterprise_id
    if credentials.domain:
        headers["X-Domain"] = credentials.domain
    if credentials.device_token:
        headers["X-Device-Token"] = credentials.device_token
    return headers


class UpstreamClient:
    def __init__(
        self,
        settings: Settings,
        credentials: CredentialProvider,
        client: httpx.AsyncClient,
    ) -> None:
        self.settings = settings
        self.credentials = credentials
        self.client = client

    async def send(
        self,
        body: dict[str, Any],
        *,
        stream: bool,
    ) -> httpx.Response:
        model = body["model"]
        conversation = conversation_id(body)
        upstream_body = prepare_upstream_body(body)
        response = await self._send_once(
            upstream_body,
            model=model,
            stream=stream,
            force_credentials=False,
            conversation=conversation,
        )
        if response.status_code == 401:
            await response.aclose()
            response = await self._send_once(
                upstream_body,
                model=model,
                stream=stream,
                force_credentials=True,
                conversation=conversation,
            )
        if response.status_code == 400 and any(
            key in upstream_body for key in REASONING_KEYS
        ):
            detail = await response.aread()
            if b"11150" not in detail:
                return response
            # Some model/tool combinations reject explicit reasoning; the
            # model still reasons with its default settings without it.
            await response.aclose()
            fallback = {
                key: value
                for key, value in upstream_body.items()
                if key not in REASONING_KEYS
            }
            return await self._send_once(
                fallback,
                model=model,
                stream=stream,
                force_credentials=False,
                conversation=conversation,
            )
        return response

    async def _send_once(
        self,
        body: dict[str, Any],
        *,
        model: str,
        stream: bool,
        force_credentials: bool,
        conversation: str | None = None,
    ) -> httpx.Response:
        credentials = self.credentials.get(force=force_credentials)
        timeout = (
            httpx.Timeout(
                connect=self.settings.connect_timeout,
                read=self.settings.stream_stall_seconds,
                write=self.settings.timeout,
                pool=self.settings.timeout,
            )
            if stream
            else httpx.Timeout(
                self.settings.timeout,
                connect=self.settings.connect_timeout,
            )
        )
        request = self.client.build_request(
            "POST",
            self.settings.upstream,
            headers=build_headers(self.settings, credentials, model, conversation),
            json=body,
            timeout=timeout,
        )
        return await self.client.send(request, stream=stream)
