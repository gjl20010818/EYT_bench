"""Objective metrics for a list of evaluated dialogue traces.

Three metric families:

  1. Label accuracy (turn-level) — explicit / latent intent + emotion.
  2. Intent drift (trajectory-level) — average cosine distance between the
     simulator-emitted intent text and the model-predicted intent text,
     embedded with a sentence-transformer. We additionally report the
     monotonicity of the running cosine *to the final intent*, which is
     the EMPA-style directional alignment signal.
  3. Final Intent Completion Rate (FICR) — taken from the judge's
     final-intent adjudication.

All functions are pure and consume only the JSON traces produced by
`simulator/dialogue_runner.py` plus, optionally, a judge ensemble result
for FICR.
"""
from __future__ import annotations
from dataclasses import dataclass
from statistics import mean
from typing import Iterable

import numpy as np


# ----- 1. label accuracy ---------------------------------------------------

LABEL_FIELDS = [
    ("explicit_intent", "pred_explicit_intent"),
    ("latent_intent",   "pred_latent_intent"),
    ("emotion",         "pred_emotion"),
]


def turn_level_accuracy(traces: Iterable[dict]) -> dict[str, float]:
    """Return per-field accuracy averaged over all turns of all dialogues."""
    counts: dict[str, list[int]] = {f[0]: [] for f in LABEL_FIELDS}
    for tr in traces:
        for t in tr["turns"]:
            for gold_key, pred_key in LABEL_FIELDS:
                gold = (t["user"][gold_key] or "").strip().lower()
                pred = (t["target"][pred_key] or "").strip().lower()
                counts[gold_key].append(int(gold == pred))
    return {k: (sum(v) / len(v) if v else 0.0) for k, v in counts.items()}


# ----- 2. intent drift -----------------------------------------------------

@dataclass
class IntentDrift:
    mean_cosine_distance: float        # avg of (1 - cos) per turn
    final_intent_cosine_at_end: float  # cos(model trajectory end, final_intent)
    directional_monotonicity: float    # spearman corr(turn_idx, cos_to_final)


class _Embedder:
    _CACHE: dict[str, object] = {}

    @classmethod
    def get(cls, name: str):
        if name not in cls._CACHE:
            from sentence_transformers import SentenceTransformer
            cls._CACHE[name] = SentenceTransformer(name)
        return cls._CACHE[name]


def intent_drift(
    traces: Iterable[dict],
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict[str, float]:
    """Aggregate over many dialogues, returning means.

    For each dialogue, build:
        v_user_t   = embed(explicit_intent + latent_intent at turn t)   [gold]
        v_pred_t   = embed(pred labels at turn t)
        v_final    = embed(seed.final_intent)

    Drift_t = 1 - cos(v_user_t, v_pred_t)
    Final-cosine path: cos(v_pred_t, v_final), test monotone increase.
    """
    from scipy.stats import spearmanr
    model = _Embedder.get(embedding_model)
    drifts: list[float] = []
    final_end: list[float] = []
    monotones: list[float] = []
    n_skipped = 0
    for tr in traces:
        if not tr.get("turns"):
            n_skipped += 1
            continue
        final_intent = tr["seed"]["final_intent"]
        v_final = model.encode(final_intent, normalize_embeddings=True)
        gold_texts, pred_texts = [], []
        for t in tr["turns"]:
            gold_texts.append(f"{t['user']['explicit_intent']}; {t['user']['latent_intent']}")
            pred_texts.append(f"{t['target']['pred_explicit_intent']}; {t['target']['pred_latent_intent']}")
        v_gold = model.encode(gold_texts, normalize_embeddings=True)
        v_pred = model.encode(pred_texts, normalize_embeddings=True)
        cos_per_turn = (v_gold * v_pred).sum(axis=1)
        drifts.extend((1.0 - cos_per_turn).tolist())
        cos_to_final = (v_pred * v_final).reshape(len(v_pred), -1).sum(axis=1)
        if len(cos_to_final) >= 3:
            r, _ = spearmanr(np.arange(len(cos_to_final)), cos_to_final)
            monotones.append(0.0 if np.isnan(r) else float(r))
        final_end.append(float(cos_to_final[-1]))
    return {
        "mean_intent_drift_distance": float(np.mean(drifts)) if drifts else 0.0,
        "final_intent_cosine_at_end": float(np.mean(final_end)) if final_end else 0.0,
        "directional_monotonicity": float(np.mean(monotones)) if monotones else 0.0,
        "n_skipped": n_skipped,
    }


# ----- 3. FICR -------------------------------------------------------------

def final_intent_completion_rate(judged: Iterable[dict]) -> dict[str, float]:
    """`judged` are merged JudgeEnsemble outputs.

    Failed / stub dialogues — those with no scored turns or an `_error`
    field carried over from a generation- or judge-time exception — are
    excluded from the rate so an upstream gateway 403 does not deflate
    a model's FICR. We additionally exclude dialogues where the judge
    failed to parse the final-intent JSON, since the verdict in that
    case is the silent fallback ``completed=False, satisfaction=1`` and
    would otherwise bias the rate downward.
    """
    completed: list[int] = []
    sat: list[float] = []
    n_total = 0
    n_failed = 0
    n_parse_failed = 0
    for j in judged:
        n_total += 1
        if j.get("_error") or not j.get("per_turn"):
            n_failed += 1
            continue
        # Exclude parse-failed final-intent verdicts.
        if j.get("final_intent", {}).get("parse_failed_any_judge"):
            n_parse_failed += 1
            continue
        completed.append(int(j["final_intent"]["completed"]))
        sat.append(float(j["final_intent"]["satisfaction_1to5_mean"]))
    n_valid = len(completed)
    return {
        "ficr": (sum(completed) / n_valid) if n_valid else 0.0,
        "mean_satisfaction_1to5": (mean(sat)) if sat else 0.0,
        "n": n_valid,           # back-compat: number of valid dialogues
        "n_valid": n_valid,
        "n_failed": n_failed,
        "n_parse_failed": n_parse_failed,
        "n_total": n_total,
    }


# ----- 4. subjective aggregation w/ turn-aware weighting -------------------

def aggregate_subjective(
    judged: Iterable[dict],
    turn_weights: list[float] | None = None,
) -> dict[str, dict[str, float]]:
    """Aggregate Likert scores into per-dimension means.

    If `turn_weights` is provided, applies turn-aware weighting (eq. 1 in
    paper). Otherwise uniform weighting (eq. 2).

    Returns
        {
          'unweighted': {empathy: x, persona_alignment: y, anthropomorphic: z},
          'weighted'  : {... only if turn_weights provided ...},
        }
    """
    from .turn_weighting import weighted_dim_score, unweighted_dim_score
    judged = list(judged)
    out = {"unweighted": unweighted_dim_score(judged)}
    if turn_weights:
        out["weighted"] = weighted_dim_score(judged, turn_weights)
    return out
