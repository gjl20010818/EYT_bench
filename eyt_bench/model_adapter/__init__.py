"""Unified chat-completion interface across providers."""
from __future__ import annotations
from .base import ModelAdapter, ChatMessage, register, build_from_config
from . import openai_adapter, anthropic_adapter, gemini_adapter, dummy  # noqa: F401

__all__ = ["ModelAdapter", "ChatMessage", "register", "build_from_config"]
