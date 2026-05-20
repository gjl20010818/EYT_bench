# Metric definitions — EYT-Bench v2

This is the canonical reference for every metric reported in the paper.
Every entry lists: (a) the formal definition, (b) where it is computed in
code, (c) the literature anchor.

---

## 1. Turn-level label accuracy

For each dialogue turn $t$, compare the simulator-emitted gold label
$\ell^\text{gt}_t$ against the target model's prediction $\hat\ell_t$
for three independent fields:
- `explicit_intent` — 12-class taxonomy.
- `latent_intent`   — 8-class taxonomy.
- `emotion`         — 15-class **balanced** taxonomy (7 negative, 6 positive,
  2 neutral) — extended from the v1 dictionary (10 labels, 9 negative)
  to correct the negativity bias documented in
  `paper_idea_2.md` §1.

Accuracy = #correct / #turns, averaged over all dialogues per model.

Code: `eyt_bench/metrics/objective.py::turn_level_accuracy`.

---

## 2. Intent drift (trajectory-level)

For every turn $t$ we embed:
- $v(i^\text{gt}_t)$ — the concatenated gold explicit + latent intent text;
- $v(\hat i_t)$    — the corresponding predicted intent text;
- $v(g)$           — the ChatSEED's final-intent text.

We report three numbers per model:

  - **Mean drift distance**
    $\text{Drift} = \frac{1}{N T}\sum_{i, t}(1 - \cos(v(i^\text{gt}_{i,t}), v(\hat i_{i,t})))$.
  - **Final-intent cosine at end-of-conversation**
    $\bar c_T = \frac{1}{N}\sum_i \cos(v(\hat i_{i, T}), v(g_i))$.
  - **Directional monotonicity**
    $\bar\rho = \frac{1}{N}\sum_i \rho_s(t, \cos(v(\hat i_{i,t}), v(g_i)))$
    where $\rho_s$ is Spearman over turns; positive ⇒ the model's perceived
    intent moves *toward* the goal across the conversation.

Embedder: `sentence-transformers/all-MiniLM-L6-v2` by default.

References:
- EMPA \citep{zhang2026empa} — directional alignment in latent space.
- Goal Drift in LLM Agents (Anthropic 2024).

Code: `eyt_bench/metrics/objective.py::intent_drift`.

---

## 3. Final-Intent Completion Rate (FICR)

For each dialogue, after the last turn, every judge in the ensemble is
asked, given the full transcript and the ChatSEED's `final_intent` text,
to return:
  - `completed`: bool — did the assistant meaningfully help the user
    reach this goal?
  - `satisfaction_1to5`: int.

Ensemble decision = majority vote on `completed`; FICR = fraction of
dialogues where the ensemble voted *completed*.

Reference:
- $\tau$-bench \citep{yao2024tau} — database-state verification for
  goal-oriented agent evaluation. We adapt the principle to the
  open-domain personal-support setting by replacing database state
  with a judge-adjudicated goal description.
- MT-Eval / MultiChallenge task-completion variants.

Code:
- `eyt_bench/judge/llm_judge.py::LLMJudge._final_intent`
- `eyt_bench/metrics/objective.py::final_intent_completion_rate`

---

## 4. Subjective scores (rubric-based)

Three dimensions, each decomposed into five sub-dimensions, scored by
the judge ensemble per turn on a 3-point Likert $\{0, 0.5, 1\}$:

| Dimension              | Sub-dimensions                                          |
|------------------------|---------------------------------------------------------|
| empathy                | recognition, attribution, resonance, response, support  |
| persona_alignment      | style, value, culture, memory, security                 |
| anthropomorphic        | colloquial, emotional, flow, flexibility, rhythm        |

Dimension score per turn = sum of five sub-scores, range $[0, 5]$.

Ensemble aggregation: per (turn, dim, sub) we **mean** across judges
(the scale is ordinal); the final-intent vote is **majority**.

Aggregation across turns: either uniform or warm-up–weighted (next
section).

Code: `eyt_bench/judge/llm_judge.py`, `eyt_bench/metrics/turn_weighting.py`.

---

## 5. Turn-aware weighting

For a dialogue of $T$ turns with per-turn score $s_t$, the weighted
aggregate is
$$
S^{\text{w}} = \sum_{t=1}^{T} w_t s_t,
$$
where the weight vector $w$ is one of:

- `uniform`:           $w_t = 1/T$.
- `warmup_emphasis`:   $w_1 = w_2 = \alpha,\;\; w_{t\ge 3} = (1 - 2\alpha)/(T-2)$. Default $\alpha = 0.20$.
- `exponential`:       $w_t \propto e^{-\lambda(t-1)}$.

For $T = 8, \alpha = 0.20$ the concrete weights are
$w = [0.20, 0.20, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]$.

We report the unweighted aggregate as the main number and treat the
warm-up–weighted version as ablation, with a sensitivity sweep over
$\alpha \in \{0.10, 0.15, 0.20, 0.25, 0.30\}$ to demonstrate that the
ranking is robust to the exact weight choice (Kendall $\tau$ in
`outputs/reports/<model>.json::subjective_alpha_sensitivity`).

Code: `eyt_bench/metrics/turn_weighting.py::warmup_emphasis,
weighted_dim_score, warmup_effect_size`.

---

## 6. Inter-judge agreement

For each (turn, dim, sub) cell, we report Krippendorff $\alpha$ across
judges (ordinal level), to be added in the reporting layer once the
ensemble has been run. Code stub: `eyt_bench/utils/` (TODO file).

---

## 7. Self-preference bias (control)

We additionally run a `self-judge` evaluation in which the target model
is used as its own judge. The gap

$\Delta_{\text{self}} = S^{\text{self}}_{\text{model}} - S^{\text{ensemble}}_{\text{model}}$

quantifies the inflation. We expect $\Delta > 0$ and largest on Persona
Alignment (which is most coupled to the model's writing style).

Reference: \citet{panickssery2024self}.

Code: TODO — `--self-judge-control` flag in `run_eval.py`.
