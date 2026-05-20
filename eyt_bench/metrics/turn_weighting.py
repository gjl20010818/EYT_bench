"""Turn-aware weighting for the subjective score aggregation.

The original paper assigned w_1, w_2 > w_t (t > 2) ad-hoc. In v2 we expose
the weight vector explicitly so it can be reported (eq. 1 in paper) and
ablated (sensitivity over w_1 ∈ {0.1, 0.15, 0.2, 0.25, 0.3}).

Concrete schemes:

  uniform              w_t = 1/T for all t
  warmup_emphasis(α)   w_1 = w_2 = α; remaining 1-2α split uniformly over t>=3
  exponential(λ)       w_t ∝ exp(-λ(t-1))
"""
from __future__ import annotations
from statistics import mean
from typing import Callable, Iterable, Sequence, Union

from ..judge.llm_judge import SUBDIMS

WeightsLike = Union[Sequence[float], Callable[[int], Sequence[float]]]


# ----- weighting schemes ---------------------------------------------------

def uniform(T: int) -> list[float]:
    return [1.0 / T] * T


def warmup_emphasis(T: int, alpha: float = 0.20) -> list[float]:
    """w_1 = w_2 = alpha; remaining (1 - 2*alpha) split uniformly across t>=3.

    Default alpha = 0.20 → w_1=w_2=0.20, w_t = (0.6/(T-2)) for t>=3.
    For T=10 this gives weights [0.20, 0.20, 0.075, ..., 0.075].
    """
    if T < 2:
        return [1.0]
    if T == 2:
        return [0.5, 0.5]
    rest = (1.0 - 2 * alpha) / (T - 2)
    return [alpha, alpha] + [rest] * (T - 2)


def exponential(T: int, lam: float = 0.3) -> list[float]:
    raw = [pow(2.71828, -lam * t) for t in range(T)]
    s = sum(raw)
    return [r / s for r in raw]


# ----- aggregations --------------------------------------------------------

def _dim_score_per_turn(turn: dict) -> dict[str, float]:
    """A turn's per-dimension score = sum of its 5 sub-scores (range 0..5).

    For dimensions flagged as parse-failed by the judge, return ``None``
    so the aggregator can skip them (zeroes from a failed-to-parse JSON
    must not be averaged in — that's exactly what makes the silent
    parse-fail bug bias scores downward).
    """
    out: dict[str, float | None] = {}
    s = turn["scores_mean"]
    failed = set(turn.get("parse_failed_dims", []))
    for dim in SUBDIMS:
        if dim in failed:
            out[dim] = None
        else:
            out[dim] = sum(s[dim][sub] for sub in SUBDIMS[dim])
    return out


def unweighted_dim_score(judged: Iterable[dict]) -> dict[str, float]:
    judged = list(judged)
    sums: dict[str, list[float]] = {d: [] for d in SUBDIMS}
    for j in judged:
        for t in j["per_turn"]:
            scs = _dim_score_per_turn(t)
            for d, v in scs.items():
                if v is not None:
                    sums[d].append(v)
    return {d: (mean(v) if v else 0.0) for d, v in sums.items()}


def weighted_dim_score(judged: Iterable[dict], weights: WeightsLike) -> dict[str, float]:
    """Weighted per-dimension mean.

    `weights` may be either:
      - a concrete sequence (legacy path: applied to every dialogue, truncated
        + renormalized when the dialogue's actual_turns differs from the
        sequence length), or
      - a callable ``T -> list[float]`` that produces a fresh weight vector
        sized to the dialogue's actual_turns. This is the correct path for
        early-stopped dialogues: regenerating weights at the right T keeps
        the warm-up alpha semantically equal to its config value, instead of
        being silently inflated by truncate+renormalize.

    Per-dim parse failures are skipped at the turn level: a dialogue whose
    Empathy parse failed at turn 7 contributes turns {1..6, 8..T} to the
    Empathy weighted mean (with weights renormalized over the surviving
    turns), and contributes nothing on Empathy if every turn failed.
    """
    judged = list(judged)
    out: dict[str, list[float]] = {d: [] for d in SUBDIMS}
    for j in judged:
        per_turn_dims = [_dim_score_per_turn(t) for t in j["per_turn"]]
        T = len(per_turn_dims)
        if T == 0:
            continue
        if callable(weights):
            w_full = list(weights(T))
        else:
            w_full = list(weights)[:T]
            if abs(sum(w_full) - 1.0) > 1e-3:
                w_full = [x / sum(w_full) for x in w_full]
        for d in SUBDIMS:
            # Restrict to turns where this dim parsed successfully.
            kept = [(w_full[i], per_turn_dims[i][d])
                    for i in range(T) if per_turn_dims[i][d] is not None]
            if not kept:
                continue
            ws, vs = zip(*kept)
            s = sum(ws)
            if s <= 0:
                continue
            out[d].append(sum(w * v for w, v in kept) / s)
    return {d: (mean(v) if v else 0.0) for d, v in out.items()}


def warmup_effect_size(judged: Iterable[dict]) -> dict[str, float]:
    """Δ_warmup_d = mean(score_d at t=1..2) - mean(score_d at t>=3).

    Positive ⇒ models perform better in early turns (no warm-up).
    Negative ⇒ classic warm-up effect (early turns drag the score).
    Skips per-dim parse failures.
    """
    judged = list(judged)
    out = {}
    for d in SUBDIMS:
        early, late = [], []
        for j in judged:
            for t in j["per_turn"]:
                failed = set(t.get("parse_failed_dims", []))
                if d in failed:
                    continue
                v = sum(t["scores_mean"][d][sub] for sub in SUBDIMS[d])
                (early if t["turn"] <= 2 else late).append(v)
        out[d] = (mean(early) - mean(late)) if early and late else 0.0
    return out
