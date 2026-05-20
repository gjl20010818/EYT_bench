"""Gemini adapter — OpenAI-compatible flavour.

The hosted gateway used in this project exposes Gemini through the OpenAI
``/v1/chat/completions`` schema (see api_call/gemini_api.py). We therefore
talk to it with the OpenAI SDK and pass ``reasoning_effort`` for thinking-
level control. The adapter still uses its own provider key (``gemini``) so
configs and judge ensembles can route correctly.

For native google-genai usage, point ``api_base`` to ``None`` and switch the
provider to a future ``gemini-native`` adapter.
"""
from __future__ import annotations
from typing import Any
from .base import ModelAdapter, register


@register("gemini")
class GeminiAdapter(ModelAdapter):
    def _client(self):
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
