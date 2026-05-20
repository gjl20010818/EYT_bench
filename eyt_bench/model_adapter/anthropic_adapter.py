"""Anthropic Claude adapter (Messages API).

Supports proxy / self-hosted Anthropic-compatible gateways via ``api_base``
and adaptive thinking via ``extra: {thinking: {type: adaptive}}``.

Gateway quirk: the proxy at 34.96.214.178:3000 only accepts ``temperature``
when ``thinking`` is enabled (and even then only ``1.0``). Set
``extra: {drop_temperature: true}`` to force the adapter to omit the
temperature kwarg entirely — needed when callers like ``LLMJudge`` always
pass ``temperature=0.0`` for reproducibility but the gateway rejects it.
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

        # ``drop_temperature`` is a gateway-only flag, not an API field —
        # consume it locally so it doesn't leak into the request payload.
        extra = dict(self.extra)
        drop_temperature = bool(extra.pop("drop_temperature", False))

        params = dict(
            model=self.model_id,
            messages=user_assistant,
            max_tokens=kw.get("max_tokens", self.max_tokens),
        )
        if not drop_temperature:
            params["temperature"] = kw.get("temperature", self.temperature)
        if system:
            params["system"] = system
        params.update(extra)
        excluded = {"max_tokens"} if drop_temperature else {"temperature", "max_tokens"}
        params.update({k: v for k, v in kw.items() if k not in excluded})
        if drop_temperature:
            params.pop("temperature", None)

        resp = self._client().messages.create(**params)
        return "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
