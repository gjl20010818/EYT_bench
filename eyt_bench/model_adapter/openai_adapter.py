"""OpenAI-compatible adapter.

Covers any backend that speaks the OpenAI /v1/chat/completions schema:
OpenAI, DeepSeek, Doubao (volc), Qwen DashScope, Together, Groq, vLLM serving.
"""
from __future__ import annotations
from typing import Any
from .base import ModelAdapter, register


@register("openai")
class OpenAIChatAdapter(ModelAdapter):
    def _client(self):  # lazy import — keep import cost low
        from openai import OpenAI
        return OpenAI(api_key=self._api_key(), base_url=self.api_base, timeout=self.timeout)

    def _call(self, messages, **kw) -> str:
        params: dict[str, Any] = dict(
            model=self.model_id,
            messages=messages,
            temperature=kw.get("temperature", self.temperature),
            max_tokens=kw.get("max_tokens", self.max_tokens),
        )
        params.update(self.extra)
        params.update({k: v for k, v in kw.items() if k not in {"temperature", "max_tokens"}})
        resp = self._client().chat.completions.create(**params)
        return resp.choices[0].message.content or ""
