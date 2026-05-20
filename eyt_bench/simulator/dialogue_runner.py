"""End-to-end multi-turn dialogue runner.

Composes a `UserSimulator` and a `TargetModel` into a fixed-N-turn dialogue
and emits a structured trace:

    {
      "seed_id":  ...,
      "config":   { num_turns, simulator_model, target_model },
      "turns": [
        {
          "turn": 1,
          "user": {utterance, explicit_intent, latent_intent, emotion, final_intent_progress},
          "target": {response, pred_explicit_intent, pred_latent_intent, pred_emotion}
        },
        ...
      ]
    }

The trace is the canonical artefact the judge + metric layers consume.
"""
from __future__ import annotations
from dataclasses import asdict
from typing import Iterable

from .user_simulator import UserSimulator, ChatSEED, SimulatorTurn
from ..target.target_model import TargetModel


def run_dialogue(
    simulator: UserSimulator,
    target: TargetModel,
    num_turns: int,
    early_stop_streak: int = 2,
) -> dict:
    """Run a fixed-cap dialogue, optionally stopping early once the user
    simulator marks the final intent as ``achieved`` for ``early_stop_streak``
    consecutive turns. The first (prefab) turn always reports
    ``not_started`` so it cannot trigger early-stop.
    """
    history: list[dict] = []   # OpenAI-format from target's POV
    turns: list[dict] = []
    consecutive_achieved = 0

    user_turn: SimulatorTurn = simulator.first_turn()
    for t in range(1, num_turns + 1):
        # Empty utterances cause Anthropic to 400 — never feed empty content
        # downstream. The trace still records whatever the simulator emitted.
        user_utt = user_turn.utterance.strip() or "(continuing the conversation)"
        target_turn = target.step(history, user_utt)
        target_resp = target_turn.response.strip() or "(no response)"

        history.append({"role": "user", "content": user_utt})
        history.append({"role": "assistant", "content": target_resp})

        turns.append({
            "turn": t,
            "user": asdict(user_turn),
            "target": asdict(target_turn),
        })

        if user_turn.final_intent_progress == "achieved":
            consecutive_achieved += 1
        else:
            consecutive_achieved = 0

        if consecutive_achieved >= early_stop_streak:
            break
        if t == num_turns:
            break
        user_turn = simulator.next_turn(history)

    return {
        "seed_id": simulator.seed.seed_id,
        "config": {
            "num_turns": num_turns,
            "actual_turns": len(turns),
            "early_stop_streak": early_stop_streak,
            "simulator_model": simulator.adapter.model_id,
            "target_model": target.adapter.model_id,
        },
        "seed": {
            "persona": simulator.seed.persona,
            "topic": simulator.seed.topic,
            "initial_emotion": simulator.seed.initial_emotion,
            "initial_explicit_intent": simulator.seed.initial_explicit_intent,
            "initial_latent_intent": simulator.seed.initial_latent_intent,
            "final_intent": simulator.seed.final_intent,
        },
        "turns": turns,
    }
