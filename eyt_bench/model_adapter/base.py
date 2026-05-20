"""Adapter base class + registry."""
from __future__ import annotations
import abc
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

ChatMessage = dict  # {"role": "system|user|assistant", "content": str}

_REGISTRY: dict[str, type["ModelAdapter"]] = {}


def register(name: str) -> Callable[[type], type]:
    def deco(cls):
        _REGISTRY[name] = cls
        cls.provider_name = name
        return cls
    return deco


@dataclass
class ModelAdapter(abc.ABC):
    """Abstract chat backend.

    A subclass declares its provider and any default sampling params; per-call
    kwargs override these. The adapter must be **stateless** between calls;
    state belongs to the simulator / target / judge layer above.
    """

    model_id: str
    api_base: str | None = None
    api_key_env: str = "API_KEY"
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout: int = 90
    max_retries: int = 4
    extra: dict[str, Any] = field(default_factory=dict)

    # --- public ---------------------------------------------------------
    def chat(self, messages: list[ChatMessage], **kw) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._call(messages, **kw)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                # 4xx (except 429) are non-transient — retrying wastes budget.
                status = getattr(exc, "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    break
                time.sleep(2 ** attempt)
        raise RuntimeError(
            f"{type(self).__name__} failed after {self.max_retries} retries: "
            f"{type(last_exc).__name__}: {last_exc}"
        ) from last_exc

    # --- subclass hook --------------------------------------------------
    @abc.abstractmethod
    def _call(self, messages: list[ChatMessage], **kw) -> str: ...

    # --- helpers --------------------------------------------------------
    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"env var {self.api_key_env} not set for adapter {self.model_id}")
        return key


def build_from_config(cfg: dict) -> ModelAdapter:
    """`cfg` example:

        provider: openai
        model_id: gpt-4o
        api_base: https://api.openai.com/v1
        api_key_env: OPENAI_API_KEY
        temperature: 0.3
    """
    cfg = dict(cfg)
    provider = cfg.pop("provider")
    # `name` is only a human-readable label used by configs/models/all.yaml;
    # it must not reach the adapter constructor (which has no such field).
    cfg.pop("name", None)
    if provider not in _REGISTRY:
        raise KeyError(f"unknown provider '{provider}'. registered: {list(_REGISTRY)}")
    return _REGISTRY[provider](**cfg)
