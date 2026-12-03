"""Waveformer AI as a Hermes model provider: pick Waveformer in ``hermes model`` or pass ``--provider waveformer``.

Waveformer AI (https://waveformer.ai) serves open-weight frontier models over an OpenAI-compatible
Chat Completions API at https://api.waveformer.ai/v1 with strict Zero Data Retention.

What the plugin does:

* Registers the ``waveformer`` model provider profile on the ``chat_completions`` wire using
  ``WAVEFORMER_API_KEY`` (and optional ``WAVEFORMER_BASE_URL``).
* Fetches the live public model list from ``GET /v1/models`` (unauthenticated, cached 10 minutes),
  keeping only ready chat models that support tool calling, with fallback to the published lineup.
* Reports each model's exact context window (e.g. 1,048,576 for ``waveformer/kimi-k3.1-pro`` and
  524,288 for ``waveformer/deepseek-v4.1-flash``) and max output tokens from the catalog so Hermes
  sizes context compression accurately.
* Sets ``waveformer/deepseek-v4.1-flash`` as the lightweight auxiliary model for side tasks.

The plugin registers one model provider at import and nothing else (no tools, hooks, middleware,
background jobs, shell commands, or local file access).
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

PROVIDER_ID = "waveformer"
API_KEY_ENV = "WAVEFORMER_API_KEY"
BASE_URL_ENV = "WAVEFORMER_BASE_URL"
BASE_URL = "https://api.waveformer.ai/v1"
SIGNUP_URL = "https://waveformer.ai/console"
CATALOG_TTL_SECONDS = 600
MAX_CATALOG_BYTES = 2 * 1024 * 1024

FALLBACK_MODELS: tuple[str, ...] = (
    "waveformer/kimi-k3.1-pro",
    "waveformer/deepseek-v4.1-flash",
)

FALLBACK_CONTEXT_WINDOWS: dict[str, int] = {
    "waveformer/kimi-k3.1-pro": 1_048_576,
    "waveformer/deepseek-v4.1-flash": 524_288,
}

FALLBACK_MAX_OUTPUT_TOKENS: dict[str, int] = {
    "waveformer/kimi-k3.1-pro": 262_144,
    "waveformer/deepseek-v4.1-flash": 131_072,
}


def runs_in_hermes(entry: dict[str, Any]) -> bool:
    """Return True if a Waveformer catalog entry is a ready chat model with tool calling."""
    model_id = str(entry.get("id") or "").strip()
    if not model_id:
        return False
    if entry.get("available") is False or entry.get("is_ready") is False:
        return False
    caps = entry.get("capabilities")
    if isinstance(caps, list) and "tool_calling" not in caps:
        return False
    return True


def context_limit(entry: dict[str, Any]) -> int | None:
    """Extract positive integer context_length from a catalog entry."""
    value = entry.get("context_length")
    return value if type(value) is int and value > 0 else None


def output_limit(entry: dict[str, Any]) -> int | None:
    """Extract positive integer max_output_tokens from a catalog entry."""
    value = entry.get("max_output_tokens")
    return value if type(value) is int and value > 0 else None


class WaveformerProfile(ProviderProfile):
    """Waveformer AI OpenAI-compatible provider with live catalog context/output limits."""

    def __init__(self, **fields: Any) -> None:
        super().__init__(**fields)
        self._catalog: dict[str, dict[str, Any]] = {}
        self._catalog_at = 0.0
        self._lock = threading.Lock()

    def _load_catalog(
        self, *, base_url: str | None = None, timeout: float = 8.0
    ) -> dict[str, dict[str, Any]] | None:
        """GET {base}/models (public, no key) cached for CATALOG_TTL_SECONDS."""
        with self._lock:
            if self._catalog and (time.monotonic() - self._catalog_at) < CATALOG_TTL_SECONDS:
                return self._catalog
        url = (base_url or self.base_url).rstrip("/") + "/models"
        if not url.startswith(("https://", "http://")):
            return None
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "hermes-waveformer/1.0.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                raw = response.read(MAX_CATALOG_BYTES)
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return None
        items = data.get("data", []) if isinstance(data, dict) else []
        catalog = {
            str(item["id"]): item
            for item in items
            if isinstance(item, dict) and item.get("id")
        }
        if not catalog:
            return None
        with self._lock:
            self._catalog = catalog
            self._catalog_at = time.monotonic()
        return catalog

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        del api_key  # Waveformer /v1/models is public; no key needed.
        catalog = self._load_catalog(base_url=base_url, timeout=timeout)
        if catalog is None:
            return None
        models = [model_id for model_id, entry in catalog.items() if runs_in_hermes(entry)]
        return models or None

    def get_model_context_length(self, model: str) -> int | None:
        catalog = self._load_catalog(timeout=5.0) or {}
        entry = catalog.get(model)
        if entry is not None:
            limit = context_limit(entry)
            if limit is not None:
                return limit
        return FALLBACK_CONTEXT_WINDOWS.get(model)

    def get_max_tokens(self, model: str | None) -> int | None:
        model_id = model or ""
        entry = self._catalog.get(model_id)
        if entry is not None:
            limit = output_limit(entry)
            if limit is not None:
                return limit
        return FALLBACK_MAX_OUTPUT_TOKENS.get(model_id, self.default_max_tokens)


waveformer = WaveformerProfile(
    name=PROVIDER_ID,
    aliases=("waveformer-ai",),
    display_name="Waveformer",
    description="Waveformer AI — strict Zero Data Retention open-weight inference (Kimi-K3.1-Pro 1M, DeepSeek-V4.1-Flash)",
    signup_url=SIGNUP_URL,
    env_vars=(API_KEY_ENV, BASE_URL_ENV),
    base_url=BASE_URL,
    models_url=f"{BASE_URL}/models",
    auth_type="api_key",
    hostname="api.waveformer.ai",
    default_aux_model="waveformer/deepseek-v4.1-flash",
    fallback_models=FALLBACK_MODELS,
)

register_provider(waveformer)
