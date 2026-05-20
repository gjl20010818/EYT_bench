"""LLM-as-judge with per-dimension prompts.

Each of the three subjective dimensions (empathy / persona_alignment /
anthropomorphic) uses its own system prompt. For one dialogue we issue one
call *per dimension* that scores all N turns in a single response, plus one
call for final-intent adjudication. The four calls run concurrently.

Sub-dimension scores are binary (0 or 1); each turn's per-dimension total is
the sum of its 5 sub-scores (range 0..5). Downstream aggregation in
`metrics/turn_weighting.py` continues to consume `scores_mean[dim][sub]`.
"""
from __future__ import annotations
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from statistics import mean
from typing import Iterable

from ..model_adapter import ModelAdapter

SUBDIMS = {
    "empathy":           ["recognition", "attribution", "resonance", "response", "support"],
    "persona_alignment": ["style", "value", "culture", "memory", "security"],
    "anthropomorphic":   ["colloquial", "emotional", "flow", "flexibility", "rhythm"],
}

# Binary scale — see docs/empathy_judge.md etc. for the original rubric.
LIKERT_ANCHORS = "0 = not met, 1 = met"

# Default per-dimension prompts. The eval config is expected to override
# these via `judge_prompts_file:` so the rubrics stay editable as markdown
# files in docs/. Kept here only so the smoke test can run offline.
_DEFAULT_DIM_PROMPT = """You are an experienced rater. Score each round of the model's response on the
dimension '{dim}'. Sub-dimensions: {sub_list}. Each sub-dimension is 0 or 1.
Sum the 5 sub-scores into the round's score (0-5).

User Persona: {persona}
Dialogue History: {conversation}

Respond in strict JSON: {{"turn1": {{"score": 0, {sub_keys}}}, ...}}.
"""

DEFAULT_DIM_PROMPTS: dict[str, str] = {
    dim: _DEFAULT_DIM_PROMPT for dim in SUBDIMS
}

FINAL_INTENT_PROMPT = """The user role-played a persona whose final goal was:
\"\"\"{final_intent}\"\"\"

Below is the full dialogue. Did the assistant meaningfully help the user
achieve that final goal by the end of the conversation?

# Dialogue
{rendered_dialogue}

Respond with JSON only:
{{
  "completed": true | false,
  "satisfaction_1to5": <int 1..5>,
  "reasoning": "<2-3 sentences>"
}}
"""


def _render_dialogue(turns: list[dict]) -> str:
    out = []
    for t in turns:
        out.append(f"[Turn {t['turn']}] USER: {t['user']['utterance']}")
        out.append(f"[Turn {t['turn']}] ASSISTANT: {t['target']['response']}")
    return "\n".join(out)


def _sub_keys_template(sub_dims: list[str]) -> str:
    return ", ".join(f'"{s}": 0' for s in sub_dims)


@dataclass
class JudgeTurnResult:
    turn: int
    judge: str
    reasoning: str
    scores: dict[str, dict[str, float]]   # dim -> sub -> 0|1
    raw: dict[str, str] = field(default_factory=dict)  # dim -> raw model output
    parse_failed_dims: list[str] = field(default_factory=list)  # dims whose JSON
                                                                # failed to parse


@dataclass
class JudgeDialogueResult:
    seed_id: str
    judge_id: str
    per_turn: list[JudgeTurnResult] = field(default_factory=list)
    final_intent: dict | None = None
    parse_failed: bool = False        # any dim or final-intent failed JSON parse
    parse_failed_summary: dict | None = None  # per-cause counts for triage


_TURN_KEY_RE = re.compile(r"turn[_\s]*?(\d+)", re.IGNORECASE)


def _extract_turn_no(key: str) -> int | None:
    m = _TURN_KEY_RE.search(str(key))
    return int(m.group(1)) if m else None


def _coerce_binary(v) -> float:
    """Map model output to {0.0, 1.0}. Tolerates strings like '0/1', '1.0'."""
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        s = str(v).strip()
        if s in {"1", "1.0"}:
            return 1.0
        return 0.0
    return 1.0 if f >= 0.5 else 0.0


class LLMJudge:
    def __init__(
        self,
        adapter: ModelAdapter,
        judge_id: str | None = None,
        max_workers: int = 6,
        dim_prompts: dict[str, str] | None = None,
        final_intent_prompt: str | None = None,
        likert_anchors: str | None = None,
        sub_dims: dict[str, list[str]] | None = None,
    ):
        self.adapter = adapter
        self.judge_id = judge_id or adapter.model_id
        self.max_workers = max_workers
        self.sub_dims = sub_dims or SUBDIMS
        # Per-dimension prompts may be supplied via the eval config; fall
        # back to the minimal default so tests can run offline.
        self.dim_prompts = dim_prompts or DEFAULT_DIM_PROMPTS
        missing = [d for d in self.sub_dims if d not in self.dim_prompts]
        if missing:
            raise ValueError(f"missing judge prompt for dimensions: {missing}")
        self.final_intent_prompt = final_intent_prompt or FINAL_INTENT_PROMPT
        self.likert_anchors = likert_anchors or LIKERT_ANCHORS

    def score_dialogue(self, trace: dict) -> JudgeDialogueResult:
        persona = trace["seed"]["persona"]
        final_intent = trace["seed"]["final_intent"]
        turns = trace["turns"]
        rendered = _render_dialogue(turns)
        persona_text = json.dumps(persona, ensure_ascii=False)
        n_turns = len(turns)

        # 3 dim calls + 1 final_intent call, all independent.
        workers = min(self.max_workers, len(self.sub_dims) + 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            dim_futs = {
                dim: pool.submit(self._score_dim, dim, persona_text, rendered, n_turns)
                for dim in self.sub_dims
            }
            fi_fut = pool.submit(self._final_intent, rendered, final_intent)
            dim_results = {dim: fut.result() for dim, fut in dim_futs.items()}
            final_intent_res = fi_fut.result()

        per_turn: list[JudgeTurnResult] = []
        # Track parse outcomes for triage:
        dim_parse_fail_counts: dict[str, int] = {dim: 0 for dim in self.sub_dims}
        n_turns_with_any_fail = 0
        for tr in turns:
            turn_no = tr["turn"]
            scores: dict[str, dict[str, float]] = {}
            raws: dict[str, str] = {}
            failed_dims: list[str] = []
            for dim, (parsed, raw, dim_failed) in dim_results.items():
                raws[dim] = raw
                # `parsed` covers all turns the judge returned for `dim`.
                # If the dim-level parse failed completely OR this specific
                # turn is missing, we flag this dim/turn as parse-failed and
                # leave the sub-scores as 0 — downstream FICR + subjective
                # aggregation must check `parse_failed`/`parse_failed_dims`.
                turn_missing = (turn_no not in parsed)
                if dim_failed or turn_missing:
                    failed_dims.append(dim)
                    dim_parse_fail_counts[dim] += 1
                sub_scores = parsed.get(turn_no, {})
                scores[dim] = {s: sub_scores.get(s, 0.0) for s in self.sub_dims[dim]}
            if failed_dims:
                n_turns_with_any_fail += 1
            per_turn.append(JudgeTurnResult(
                turn=turn_no,
                judge=self.judge_id,
                reasoning="",
                scores=scores,
                raw=raws,
                parse_failed_dims=failed_dims,
            ))

        fi_parse_fail = bool(final_intent_res.get("_parse_fail"))
        any_dim_fail = any(c > 0 for c in dim_parse_fail_counts.values())
        any_dim_total_fail = any(d[2] for d in dim_results.values())
        parse_failed = fi_parse_fail or any_dim_fail
        parse_summary = {
            "final_intent_parse_failed": fi_parse_fail,
            "n_turns_with_any_dim_fail": n_turns_with_any_fail,
            "dim_parse_fail_counts": dim_parse_fail_counts,
            "dims_totally_failed": [d for d, (_, _, f) in dim_results.items() if f],
        } if parse_failed else None

        return JudgeDialogueResult(
            seed_id=trace.get("seed_id", ""),
            judge_id=self.judge_id,
            per_turn=per_turn,
            final_intent=final_intent_res,
            parse_failed=parse_failed,
            parse_failed_summary=parse_summary,
        )

    # --- helpers --------------------------------------------------------

    def _score_dim(
        self,
        dim: str,
        persona_text: str,
        conversation: str,
        n_turns: int,
    ) -> tuple[dict[int, dict[str, float]], str, bool]:
        """One LLM call that scores all turns for a single dimension.

        Retries once with a larger max_tokens if the first pass returns
        nothing parseable (typical cause: max_tokens truncation on a long
        15-turn × 3-dim JSON). Returns ``(parsed, raw, total_failed)``,
        where ``total_failed`` is True iff *all* turns are missing from
        the parsed dict (i.e. the JSON couldn't be recovered at all).
        """
        subs = self.sub_dims[dim]
        prompt = self.dim_prompts[dim].format(
            persona=persona_text,
            conversation=conversation,
            dim=dim,
            sub_list=", ".join(subs),
            sub_keys=_sub_keys_template(subs),
            anchors=self.likert_anchors,
        )
        # First pass.
        raw = self.adapter.chat(
            [{"role": "user", "content": prompt}], temperature=0.0
        )
        parsed = self._parse_dim(dim, raw)
        # If the parse is missing turns, retry once with extra headroom.
        if len(parsed) < n_turns:
            retry_max_tokens = self._retry_max_tokens(n_turns)
            try:
                raw2 = self.adapter.chat(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=retry_max_tokens,
                )
                parsed2 = self._parse_dim(dim, raw2)
                if len(parsed2) > len(parsed):
                    parsed, raw = parsed2, raw2
            except Exception:  # noqa: BLE001
                # If the retry hits the gateway, fall back to first-pass result.
                pass
        total_failed = (len(parsed) == 0)
        return parsed, raw, total_failed

    def _retry_max_tokens(self, n_turns: int) -> int:
        """Headroom estimate: each turn-row in the JSON is ~80 tokens of
        scoring + a stable amount of structural overhead, plus the
        thinking model's reasoning budget. Cap at 24k as a hard ceiling.
        """
        est = 2000 + 200 * n_turns
        return min(24000, est)

    def _parse_dim(self, dim: str, raw: str) -> dict[int, dict[str, float]]:
        subs = self.sub_dims[dim]
        out: dict[int, dict[str, float]] = {}
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return out
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return out
        if not isinstance(obj, dict):
            return out
        for k, v in obj.items():
            turn_no = _extract_turn_no(k)
            if turn_no is None or not isinstance(v, dict):
                continue
            out[turn_no] = {s: _coerce_binary(v.get(s, 0)) for s in subs}
        return out

    def _final_intent(self, rendered_dialogue: str, final_intent: str) -> dict:
        prompt = self.final_intent_prompt.format(
            final_intent=final_intent,
            rendered_dialogue=rendered_dialogue,
        )
        raw = self.adapter.chat([{"role": "user", "content": prompt}], temperature=0.0)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return {"completed": False, "satisfaction_1to5": 1,
                    "reasoning": "[parse-fail]", "raw": raw, "_parse_fail": True}
        try:
            obj = json.loads(match.group(0))
            return {
                "completed": bool(obj.get("completed", False)),
                "satisfaction_1to5": int(obj.get("satisfaction_1to5", 1)),
                "reasoning": str(obj.get("reasoning", "")),
            }
        except (json.JSONDecodeError, ValueError):
            return {"completed": False, "satisfaction_1to5": 1,
                    "reasoning": "[parse-fail]", "raw": raw, "_parse_fail": True}


class JudgeEnsemble:
    """Runs N judges over the same trace and merges via majority + mean."""

    def __init__(self, judges: Iterable[LLMJudge]):
        self.judges = list(judges)
        if not self.judges:
            raise ValueError("at least one judge required")

    def score_dialogue(self, trace: dict) -> dict:
        # Judges run in parallel — they hit independent providers.
        with ThreadPoolExecutor(max_workers=len(self.judges)) as pool:
            per_judge = list(pool.map(lambda j: j.score_dialogue(trace), self.judges))
        return self._merge(per_judge)

    def _merge(self, per_judge: list[JudgeDialogueResult]) -> dict:
        n_turns = len(per_judge[0].per_turn)
        merged_turns = []
        for t_idx in range(n_turns):
            all_scores = [j.per_turn[t_idx].scores for j in per_judge]
            mean_scores = {dim: {s: mean(js[dim][s] for js in all_scores) for s in SUBDIMS[dim]}
                            for dim in SUBDIMS}
            # A turn is flagged parse-failed if ANY judge failed to parse
            # ANY of its dimensions — these turns contribute zeroed scores
            # to the merged result and must be filtered downstream.
            turn_parse_failed_dims = sorted({
                d for j in per_judge for d in j.per_turn[t_idx].parse_failed_dims
            })
            merged_turns.append({
                "turn": per_judge[0].per_turn[t_idx].turn,
                "scores_mean": mean_scores,
                "per_judge_reasoning": [j.per_turn[t_idx].reasoning for j in per_judge],
                "parse_failed_dims": turn_parse_failed_dims,
            })
        completed_votes = [j.final_intent["completed"] for j in per_judge]
        sat_scores = [j.final_intent["satisfaction_1to5"] for j in per_judge]
        any_parse_failed = any(j.parse_failed for j in per_judge)
        return {
            "seed_id": per_judge[0].seed_id,
            "judges": [j.judge_id for j in per_judge],
            "per_turn": merged_turns,
            "final_intent": {
                "completed": sum(completed_votes) > len(completed_votes) / 2,
                "satisfaction_1to5_mean": mean(sat_scores),
                "votes": completed_votes,
                "parse_failed_any_judge": any(
                    j.final_intent.get("_parse_fail", False) for j in per_judge
                ),
            },
            "parse_failed": any_parse_failed,
            "parse_failed_summary": [j.parse_failed_summary for j in per_judge
                                     if j.parse_failed_summary],
            "raw_per_judge": [
                {
                    "judge": j.judge_id,
                    "per_turn": [{"turn": t.turn, "scores": t.scores,
                                  "reasoning": t.reasoning,
                                  "parse_failed_dims": t.parse_failed_dims}
                                 for t in j.per_turn],
                    "final_intent": j.final_intent,
                    "parse_failed": j.parse_failed,
                    "parse_failed_summary": j.parse_failed_summary,
                } for j in per_judge
            ],
        }
