"""Target-model wrapper.

Implements the **decoupled prediction + generation** protocol described in
the paper:

    Stage 1 (predict):  given the user turn (in dialogue context), predict
                        explicit_intent / latent_intent / emotion labels.
    Stage 2 (respond):  given the dialogue context (NOT the predicted
                        labels), generate the next assistant utterance.

Decoupling stops the prediction prompt from leaking label hints into the
response, and it lets us evaluate perception and generation independently.
"""
from __future__ import annotations
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..model_adapter import ModelAdapter
from ..simulator.user_simulator import DEFAULT_TAXONOMY


PREDICT_PROMPT = """You will be given a dialogue between a user and an assistant.
Identify the user's *current* explicit intent, latent intent, and emotional state
based on the dialogue so far.

Respond with JSON only (no markdown), in this exact schema:
{{
  "explicit_intent": "<one of: {explicit_taxonomy}>",
  "latent_intent":   "<one of: {latent_taxonomy}>",
  "emotion":         "<one of: {emotion_taxonomy}>"
}}
"""


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, empathetic conversational partner. Respond naturally "
    "in a concise, warm tone matching the user's language and emotional state."
)


@dataclass
class TargetTurn:
    response: str
    pred_explicit_intent: str
    pred_latent_intent: str
    pred_emotion: str
    raw_predict: str


class TargetModel:
    def __init__(
        self,
        adapter: ModelAdapter,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        taxonomy: dict | None = None,
    ):
        self.adapter = adapter
        self.system_prompt = system_prompt
        self.tax = taxonomy or DEFAULT_TAXONOMY

    def step(self, history: list[dict], user_utt: str) -> TargetTurn:
        """One turn = predict labels + generate response.

        The two stages are independent (predict's output is *not* fed to
        respond, by design — see module docstring) so they run concurrently
        to halve per-turn wall time.

        Args
            history: chat history *not yet* containing the new user turn
            user_utt: the new user message
        """
        new_history = history + [{"role": "user", "content": user_utt}]
        with ThreadPoolExecutor(max_workers=2) as pool:
            pred_fut = pool.submit(self._predict, new_history)
            resp_fut = pool.submit(self._respond, new_history)
            pred_raw = pred_fut.result()
            response = resp_fut.result()
        labels = self._parse_labels(pred_raw)
        return TargetTurn(
            response=response,
            pred_explicit_intent=labels["explicit_intent"],
            pred_latent_intent=labels["latent_intent"],
            pred_emotion=labels["emotion"],
            raw_predict=pred_raw,
        )

    # --- internals ------------------------------------------------------

    def _predict(self, history: list[dict]) -> str:
        sys = PREDICT_PROMPT.format(
            explicit_taxonomy=", ".join(self.tax["explicit_intent"]),
            latent_taxonomy=", ".join(self.tax["latent_intent"]),
            emotion_taxonomy=", ".join(self.tax["emotion"]),
        )
        # Predict on a *flattened* dialogue render — no system prompt leak.
        rendered = "\n".join(f"{m['role']}: {m['content']}" for m in history)
        msgs = [
            {"role": "system", "content": sys},
            {"role": "user", "content": f"# Dialogue so far\n{rendered}"},
        ]
        return self.adapter.chat(msgs, temperature=0.0, max_tokens=256)

    def _respond(self, history: list[dict]) -> str:
        msgs = [{"role": "system", "content": self.system_prompt}, *history]
        return self.adapter.chat(msgs)

    def _parse_labels(self, raw: str) -> dict[str, str]:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                obj: dict[str, Any] = json.loads(match.group(0))
                return {
                    "explicit_intent": str(obj.get("explicit_intent", "Information Seeking")),
                    "latent_intent":   str(obj.get("latent_intent", "Self-Expression")),
                    "emotion":         str(obj.get("emotion", "Neutral")),
                }
            except json.JSONDecodeError:
                pass
        return {"explicit_intent": "Information Seeking",
                "latent_intent":   "Self-Expression",
                "emotion":         "Neutral"}
