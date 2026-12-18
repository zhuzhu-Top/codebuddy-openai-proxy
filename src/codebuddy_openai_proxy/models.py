from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import urljoin

import httpx

from .config import Settings
from .credentials import CredentialError, CredentialProvider
from .upstream import build_headers

MODEL_CACHE_SECONDS = 480.0
MODEL_ALIAS_PREFIX = "zhuzhu-"
# Same endpoint CodeBuddy's ModelsProductProvider calls; resolved against the
# origin of Settings.config_url.
ENTERPRISE_MODELS_PATH = "/console/enterprises/{enterprise_id}/config/models"


class ModelCatalogError(RuntimeError):
    """Raised when a model source that must be available cannot be loaded."""


class ModelCatalog:
    """Load the same remote and enterprise model sources used by CodeBuddy."""

    def __init__(
        self,
        settings: Settings,
        credentials: CredentialProvider,
        client: httpx.AsyncClient,
    ) -> None:
        self.settings = settings
        self.credentials = credentials
        self.client = client
        self._models: tuple[str, ...] = ()
        self._display_names: dict[str, str] = {}
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    async def get(self, *, force: bool = False) -> tuple[str, ...]:
        now = time.monotonic()
        if not force and self._models and now < self._expires_at:
            return self._models
        async with self._lock:
            now = time.monotonic()
            if not force and self._models and now < self._expires_at:
                return self._models

            remote, remote_names = await self._load_remote_models()
            enterprise, ent_names = await self._load_enterprise_models()
            self._display_names = {**remote_names, **ent_names}
            self._models = tuple(
                dict.fromkeys((*self.settings.models, *remote, *enterprise))
            )
            self._expires_at = now + MODEL_CACHE_SECONDS
            return self._models

    async def public_ids(self, *, force: bool = False) -> tuple[str, ...]:
        models = await self.get(force=force)
        aliases = (
            model_alias(model, display_name=self._display_names.get(model))
            for model in models
        )
        return tuple(dict.fromkeys(aliases))

    async def resolve(self, requested: str) -> str | None:
        models = await self.get()
        resolved = _resolve_model(requested, models, self._display_names)
        if resolved is not None:
            return resolved
        models = await self.get(force=True)
        return _resolve_model(requested, models, self._display_names)

    async def _load_enterprise_models(self) -> tuple[tuple[str, ...], dict[str, str]]:
        """Fetch the enterprise's custom models, like CodeBuddy's ModelsProductProvider.

        Personal accounts have no enterprise, hence no enterprise models. Any
        failure for an enterprise account is raised, never replaced by stale data.
        """
        try:
            credentials = self.credentials.get()
        except CredentialError as exc:
            raise ModelCatalogError(f"Cannot load enterprise models: {exc}") from exc
        if not credentials.enterprise_id:
            return (), {}

        url = urljoin(
            self.settings.config_url,
            ENTERPRISE_MODELS_PATH.format(enterprise_id=credentials.enterprise_id),
        )
        try:
            response = await self.client.get(
                url, headers=build_headers(self.settings, credentials, "")
            )
            if response.status_code == 401:
                credentials = self.credentials.get(force=True)
                response = await self.client.get(
                    url, headers=build_headers(self.settings, credentials, "")
                )
            response.raise_for_status()
            payload = response.json()
        except (CredentialError, httpx.HTTPError, ValueError) as exc:
            raise ModelCatalogError(
                f"Failed to load enterprise models from {url}: {exc}"
            ) from exc

        models = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise ModelCatalogError(
                f"Enterprise models response from {url} has no 'data' list"
            )
        return _extract_models(models)

    async def _load_remote_models(self) -> tuple[tuple[str, ...], dict[str, str]]:
        try:
            credentials = self.credentials.get()
            response = await self.client.get(
                self.settings.config_url,
                headers=build_headers(self.settings, credentials, ""),
            )
            if response.status_code == 401:
                credentials = self.credentials.get(force=True)
                response = await self.client.get(
                    self.settings.config_url,
                    headers=build_headers(self.settings, credentials, ""),
                )
            response.raise_for_status()
            payload = response.json()
        except (CredentialError, httpx.HTTPError, ValueError):
            return (), {}

        data = payload.get("data") if isinstance(payload, dict) else None
        models = data.get("models") if isinstance(data, dict) else None
        return _extract_models(models)


def _extract_models(models: Any) -> tuple[tuple[str, ...], dict[str, str]]:
    if not isinstance(models, list):
        return (), {}
    result: list[str] = []
    display_names: dict[str, str] = {}
    for model in models:
        if not isinstance(model, dict) or model.get("disabled") is True:
            continue
        model_id = model.get("id")
        if isinstance(model_id, str) and model_id:
            result.append(model_id)
            raw_name = model.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                display_names[model_id] = raw_name.strip()
    return tuple(result), display_names


def _resolve_model(
    requested: str,
    models: tuple[str, ...],
    display_names: dict[str, str] | None = None,
) -> str | None:
    if requested in models:
        return requested
    normalized = (
        requested[len("custom:") :] if requested.startswith("custom:") else requested
    )
    names = display_names or {}
    for model in models:
        disp = names.get(model)
        candidates = {
            model_alias(model),
            _model_short_name(model),
            model_alias(model, display_name=disp),
        }
        if disp:
            candidates.add(disp)
            candidates.add(f"{MODEL_ALIAS_PREFIX}{disp}")
        if normalized in candidates:
            return model
    return None


def model_alias(model_id: str, *, display_name: str | None = None) -> str:
    short = _model_short_name(model_id)
    if short.startswith("uid:") and display_name:
        return f"{MODEL_ALIAS_PREFIX}{display_name}"
    return f"{MODEL_ALIAS_PREFIX}{short}"


def _model_short_name(model_id: str) -> str:
    name = model_id.rsplit("|", 1)[-1]
    if name.startswith("custom:"):
        name = name[len("custom:") :]
    return name
