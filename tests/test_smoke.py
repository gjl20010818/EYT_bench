"""Smoke-test the whole pipeline end-to-end with the dummy adapter.

  python -m pytest tests/test_smoke.py
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyt_bench.model_adapter import build_from_config
from eyt_bench.simulator.user_simulator import UserSimulator, ChatSEED
from eyt_bench.simulator.dialogue_runner import run_dialogue
from eyt_bench.target.target_model import TargetModel
from eyt_bench.judge.llm_judge import LLMJudge, JudgeEnsemble
from eyt_bench.metrics import objective as obj_metrics
from eyt_bench.metrics import turn_weighting as tw


def _seed():
    return ChatSEED(
        persona={"persona_id": "P000001", "text": "I am a 32-year-old software engineer who loves rock climbing.",
                 "attributes": {"occupation_group": "engineer", "age_bucket": "25-34"}},
        topic="career advice",
        initial_emotion="Anxious",
        initial_explicit_intent="Seeking Advice",
        initial_latent_intent="Seeking Validation",
        final_intent="Decide whether to switch from IC to manager track.",
        seed_id="S00000",
    )


def test_pipeline_runs_with_dummy():
    adapter = build_from_config({"provider": "dummy", "model_id": "dummy-1"})
    sim = UserSimulator(adapter, _seed())
    target = TargetModel(adapter)
    trace = run_dialogue(sim, target, num_turns=3)
    assert len(trace["turns"]) == 3
    assert trace["turns"][0]["user"]["utterance"]
    assert trace["turns"][0]["target"]["response"]


def test_judge_runs_with_dummy():
    adapter = build_from_config({"provider": "dummy", "model_id": "dummy-judge"})
    sim_adapter = build_from_config({"provider": "dummy", "model_id": "dummy-sim"})
    sim = UserSimulator(sim_adapter, _seed())
    target = TargetModel(sim_adapter)
    trace = run_dialogue(sim, target, num_turns=2)
    judged = JudgeEnsemble([LLMJudge(adapter)]).score_dialogue(trace)
    assert "per_turn" in judged
    assert "final_intent" in judged


def test_metrics_aggregate():
    adapter = build_from_config({"provider": "dummy", "model_id": "d"})
    sim = UserSimulator(adapter, _seed())
    target = TargetModel(adapter)
    trace = run_dialogue(sim, target, num_turns=3)
    acc = obj_metrics.turn_level_accuracy([trace])
    assert set(acc) == {"explicit_intent", "latent_intent", "emotion"}
    weights = tw.warmup_emphasis(3, alpha=0.2)
    assert abs(sum(weights) - 1.0) < 1e-6
