"""Anthropic Claude adapter (Messages API).

Supports proxy / self-hosted Anthropic-compatible gateways via ``api_base``
and adaptive thinking via ``extra: {thinking: {type: adaptive}}``.
"""
from __future__ import annotations
from .base import ModelAdapter, register


@register("anthropic")
class AnthropicAdapter(ModelAdapter):
    def _client(self):
        from anthropic import Anthropic
        kw = dict(api_key=self._api_key(), timeout=self.timeout)
        if self.api_base:
            kw["base_url"] = self.api_base
        return Anthropic(**kw)

    def _call(self, messages, **kw) -> str:
        # Anthropic's Messages API splits the system message out.
        system = next((m["content"] for m in messages if m["role"] == "system"), None)
        user_assistant = [m for m in messages if m["role"] != "system"]

        params = dict(
            model=self.model_id,
            messages=user_assistant,
            temperature=kw.get("temperature", self.temperature),
            max_tokens=kw.get("max_tokens", self.max_tokens),
        )
        if system:
            params["system"] = system
        params.update(self.extra)
        params.update({k: v for k, v in kw.items() if k not in {"temperature", "max_tokens"}})

        resp = self._client().messages.create(**params)
        return "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
