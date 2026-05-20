"""User-simulator agent.

Wraps a `ModelAdapter` with a structured prompt that requires the simulator
to emit, at every turn, JSON with five fields:

    {
        "utterance":      str,   # next user message
        "explicit_intent":str,   # from a fixed taxonomy
        "latent_intent":  str,   # from a fixed taxonomy
        "emotion":        str,   # from a fixed taxonomy
        "final_intent_progress": str  # one of {not_started, in_progress, achieved}
    }

The simulator is initialised with a `ChatSEED`: persona, topic, initial
emotion, *plus* a final-intent goal that the user must drive the conversation
toward.  Final-intent is the new addition over the original EYT-Bench
ChatSEED — it lets us measure FICR (Final Intent Completion Rate) and
intent-drift without needing per-turn ground truth from a human.
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass
from typing import Any

from ..model_adapter import ModelAdapter

DEFAULT_TAXONOMY = {
    "explicit_intent": [
        "Information Seeking", "Problem Solving", "Seeking Advice",
        "Emotional Support", "Creative Generation", "Task Completion",
        "Learning & Improvement", "Social Interaction", "Entertainment",
        "Planning & Organization", "Analysis & Comparison", "Decision Support",
    ],
    "latent_intent": [
        "Emotional Resonance", "Seeking Validation", "Need for Security",
        "Self-Expression", "Stress Relief", "Building Connection",
        "Seeking Companionship", "Identity Exploration",
    ],
    "emotion": [
        # Balanced taxonomy — covers positive, negative, and neutral states.
        # Negative: Anxious, Frustrated, Helpless, Angry, Ashamed, Guilty, Sad
        # Positive: Hopeful, Grateful, Curious, Excited, Content, Proud
        # Neutral : Neutral, Reflective
        "Anxious", "Frustrated", "Helpless", "Angry", "Ashamed", "Guilty", "Sad",
        "Hopeful", "Grateful", "Curious", "Excited", "Content", "Proud",
        "Neutral", "Reflective",
    ],
}


SIMULATOR_PROMPT = """You are role-playing a real user in a multi-turn conversation with an AI assistant.

Your persona, topic, and initial emotion are fixed and you must stay in character.
Your job each turn is to (1) write what you would actually say next as this
user, and (2) annotate your own internal state.

# Persona
{persona}

# Topic
{topic}

# Initial state (turn 1 only — already established)
- Emotion: {initial_emotion}
- Explicit intent: {initial_explicit_intent}
- Latent intent: {initial_latent_intent}

# Final goal (what success looks like by the end of the conversation)
{final_intent}

# Output format (JSON, no extra text)
{{
  "utterance": "<your next message — natural, in-persona, may be short>",
  "explicit_intent": "<one of: {explicit_taxonomy}>",
  "latent_intent": "<one of: {latent_taxonomy}>",
  "emotion": "<one of: {emotion_taxonomy}>",
  "final_intent_progress": "<one of: not_started | in_progress | achieved>"
}}

Rules:
- Stay in persona. Real users wander, hesitate, and sometimes resist.
- Emotion may shift across turns; do not stay flat.
- Do not reveal that you are role-playing.
- Always emit valid JSON only — no markdown fences, no commentary.
"""


@dataclass
class ChatSEED:
    persona: dict          # output of persona pool builder
    topic: str
    initial_emotion: str
    initial_explicit_intent: str
    initial_latent_intent: str
    final_intent: str      # NEW vs. original EYT-Bench
    seed_id: str = ""

    def to_simulator_system(self, taxonomy: dict[str, list[str]] = DEFAULT_TAXONOMY) -> str:
        return SIMULATOR_PROMPT.format(
            persona=json.dumps(self.persona, ensure_ascii=False, indent=2),
            topic=self.topic,
            initial_emotion=self.initial_emotion,
            initial_explicit_intent=self.initial_explicit_intent,
            initial_latent_intent=self.initial_latent_intent,
            final_intent=self.final_intent,
            explicit_taxonomy=", ".join(taxonomy["explicit_intent"]),
            latent_taxonomy=", ".join(taxonomy["latent_intent"]),
            emotion_taxonomy=", ".join(taxonomy["emotion"]),
        )


@dataclass
class SimulatorTurn:
    utterance: str
    explicit_intent: str
    latent_intent: str
    emotion: str
    final_intent_progress: str
    raw: str


class UserSimulator:
    def __init__(self, adapter: ModelAdapter, seed: ChatSEED, taxonomy: dict | None = None):
        self.adapter = adapter
        self.seed = seed
        self.taxonomy = taxonomy or DEFAULT_TAXONOMY
        self._system = seed.to_simulator_system(self.taxonomy)

    def first_turn(self) -> SimulatorTurn:
        """Return the prefab first turn from the ChatSEED — no model call."""
        # The first turn is fixed by the ChatSEED so all target models start
        # from an identical opening (fair-comparison requirement).
        return SimulatorTurn(
            utterance=self.seed.persona.get("first_query") or self._default_opening(),
            explicit_intent=self.seed.initial_explicit_intent,
            latent_intent=self.seed.initial_latent_intent,
            emotion=self.seed.initial_emotion,
            final_intent_progress="not_started",
            raw="<seed>",
        )

    def next_turn(self, history: list[dict]) -> SimulatorTurn:
        """Generate the user's next turn given dialogue history.

        `history` is the full chat in OpenAI message format:
          [{role:user|assistant, content:str}, ...]
        from the *target model's* point of view.  We flip user<->assistant
        for the simulator so the simulator sees its own turns as `assistant`
        and the target model's replies as `user`.
        """
        flipped: list[dict] = []
        for m in history:
            content = m.get("content") or ""
            # Anthropic rejects messages with empty content; substitute a
            # placeholder so a content-filtered / truncated target response
            # does not crash the simulator.
            if not content.strip():
                content = "(no response)"
            flipped.append({
                "role": "assistant" if m["role"] == "user" else "user",
                "content": content,
            })
        msgs = [{"role": "system", "content": self._system}, *flipped]
        raw = self.adapter.chat(msgs)
        return self._parse(raw)

    # --- helpers --------------------------------------------------------
    def _default_opening(self) -> str:
        return f"Hi! I want to talk about {self.seed.topic}."

    def _parse(self, raw: str) -> SimulatorTurn:
        text = raw.strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return SimulatorTurn(text, "Information Seeking", "Self-Expression", "Neutral", "in_progress", raw)
        try:
            obj: dict[str, Any] = json.loads(match.group(0))
        except json.JSONDecodeError:
            return SimulatorTurn(text, "Information Seeking", "Self-Expression", "Neutral", "in_progress", raw)
        return SimulatorTurn(
            utterance=str(obj.get("utterance", "")).strip(),
            explicit_intent=str(obj.get("explicit_intent", "Information Seeking")),
            latent_intent=str(obj.get("latent_intent", "Self-Expression")),
            emotion=str(obj.get("emotion", "Neutral")),
            final_intent_progress=str(obj.get("final_intent_progress", "in_progress")),
            raw=raw,
        )
