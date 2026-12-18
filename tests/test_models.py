from __future__ import annotations

from typing import Any

import httpx
import pytest

from codebuddy_openai_proxy.config import Settings
from codebuddy_openai_proxy.credentials import Credentials
from codebuddy_openai_proxy.models import ModelCatalog, ModelCatalogError, model_alias


class FakeCredentials:
    def get(self, *, force: bool = False) -> Credentials:
        return Credentials(access_token="token", enterprise_id="tenant")

    def diagnose(self) -> dict[str, Any]:
        return {"authenticated": True}


def test_model_alias_is_cursor_safe() -> None:
    model = "custom:gpt-5.6-sol|gpt-5.6-sol"
    assert model_alias(model) == "zhuzhu-gpt-5.6-sol"


@pytest.mark.asyncio
async def test_resolves_codex_bare_model_name() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/console/"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(500)

    settings = Settings(
        models=("custom:gpt-5.6-sol|gpt-5.6-sol",),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        catalog = ModelCatalog(settings, FakeCredentials(), client)
        assert await catalog.resolve("gpt-5.6-sol") == (
            "custom:gpt-5.6-sol|gpt-5.6-sol"
        )


@pytest.mark.asyncio
async def test_fetches_enterprise_models_from_console_endpoint() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/console/enterprises/tenant/config/models":
            assert request.headers["x-enterprise-id"] == "tenant"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "custom:ent-model|ent-model"},
                        {"id": "disabled-model", "disabled": True},
                    ]
                },
            )
        return httpx.Response(200, json={"data": {"models": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await ModelCatalog(Settings(), FakeCredentials(), client).get()

    assert "custom:ent-model|ent-model" in models
    assert "disabled-model" not in models


@pytest.mark.asyncio
async def test_enterprise_model_failure_is_raised_not_hidden() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/console/"):
            return httpx.Response(503)
        return httpx.Response(200, json={"data": {"models": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ModelCatalogError):
            await ModelCatalog(Settings(), FakeCredentials(), client).get()


@pytest.mark.asyncio
async def test_personal_account_has_no_enterprise_models() -> None:
    class PersonalCredentials(FakeCredentials):
        def get(self, *, force: bool = False) -> Credentials:
            return Credentials(access_token="token", device_token="device")

    async def handler(request: httpx.Request) -> httpx.Response:
        assert not request.url.path.startswith("/console/")
        return httpx.Response(200, json={"data": {"models": [{"id": "m"}]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await ModelCatalog(Settings(), PersonalCredentials(), client).get()

    assert "m" in models


@pytest.mark.asyncio
async def test_fetches_account_models_from_remote_config() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/console/"):
            return httpx.Response(200, json={"data": []})
        assert request.url.path == "/v3/config"
        assert request.headers["user-agent"].startswith("CodeBuddyIDE/")
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "models": [
                        {"id": "account-model"},
                        {"id": "disabled-model", "disabled": True},
                    ]
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await ModelCatalog(Settings(), FakeCredentials(), client).get()

    assert "account-model" in models
    assert "custom:gpt-6-sol|gpt-6-sol" in models
    assert "disabled-model" not in models


@pytest.mark.asyncio
async def test_resolve_force_refreshes_catalog_after_cache_miss() -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        if request.url.path.startswith("/console/"):
            return httpx.Response(200, json={"data": []})
        requests += 1
        model = "old-model" if requests == 1 else "new-model"
        return httpx.Response(200, json={"data": {"models": [{"id": model}]}})

    settings = Settings(models=("configured-model",))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        catalog = ModelCatalog(settings, FakeCredentials(), client)
        assert await catalog.get() == ("configured-model", "old-model")
        assert await catalog.resolve("zhuzhu-new-model") == "new-model"

    assert requests == 2


@pytest.mark.asyncio
async def test_enterprise_uid_models_use_readable_name_alias_and_resolve_back() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/console/enterprises/tenant/config/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "custom:uid:YFWxwxm06Fp", "name": "gpt-6.2-sol"},
                        {"id": "custom:uid:YFWxwxm06Fh", "name": "gpt-6.1-terra"},
                    ]
                },
            )
        return httpx.Response(200, json={"data": {"models": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        catalog = ModelCatalog(Settings(), FakeCredentials(), client)
        pub = await catalog.public_ids()
        assert "zhuzhu-gpt-6.2-sol" in pub
        assert "zhuzhu-gpt-6.1-terra" in pub
        assert "zhuzhu-uid:YFWxwxm06Fp" not in pub
        assert await catalog.resolve("zhuzhu-gpt-6.2-sol") == "custom:uid:YFWxwxm06Fp"
        assert await catalog.resolve("gpt-6.2-sol") == "custom:uid:YFWxwxm06Fp"
        assert (
            await catalog.resolve("zhuzhu-uid:YFWxwxm06Fp") == "custom:uid:YFWxwxm06Fp"
        )
