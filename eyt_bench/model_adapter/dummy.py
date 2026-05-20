"""In-process dummy adapter for offline tests / dry-runs."""
from __future__ import annotations
import hashlib
from .base import ModelAdapter, register


@register("dummy")
class DummyAdapter(ModelAdapter):
    """Returns deterministic short echoes — used by tests and `--dry-run`."""

    def _call(self, messages, **kw) -> str:
        last = messages[-1]["content"] if messages else ""
        digest = hashlib.md5(last.encode()).hexdigest()[:6]
        return f"[dummy:{self.model_id}:{digest}] " + last[:120]
