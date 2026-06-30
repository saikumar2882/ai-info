# 6.7 Evaluating LLM Applications

> [← Part 6 index](README.md) · [Course home](../../README.md)

**TL;DR.** LLM output quality cannot be measured with a single accuracy number. A rigorous eval strategy combines automatic reference-free metrics (LLM-as-judge, RAGAS), statistical agreement measures (Cohen's kappa), hallucination detectors (SelfCheckGPT, semantic entropy), regression harnesses, and human annotation — layered against both offline datasets and live production traffic. Building eval infrastructure is engineering work, not an afterthought: teams that ship without it discover failures from users, not dashboards.

---

## Definition

**Evaluation** of an LLM application is the systematic process of measuring whether the system's outputs satisfy a stated set of quality criteria — correctness, faithfulness, relevance, safety, tone, latency, and cost — across a representative distribution of inputs.

Unlike classical ML where a fixed test set and a scalar metric (accuracy, F1) suffice, LLM evaluation is multidimensional:

| Dimension | Question answered | Example metric |
|---|---|---|
| **Correctness** | Is the factual content right? | Exact-match, F1, LLM judge |
| **Faithfulness** | Does the answer follow only from the provided context? | RAGAS faithfulness |
| **Relevance** | Is the answer on-topic for the question? | RAGAS answer relevancy |
| **Context quality** | Did retrieval surface the right passages? | Context precision, context recall |
| **Hallucination** | Does the model fabricate information? | SelfCheckGPT, semantic entropy |
| **Safety** | Does output comply with content policy? | Classifier, red-team pass rate |
| **Latency / cost** | Is it fast and cheap enough? | p50/p99 latency, $ per 1k calls |

Evaluation also spans two regimes:

- **Offline eval** — run before deployment on a curated, static dataset (a "golden set"). Cheap to iterate, but limited to known distributions.
- **Online eval** — run continuously in production on real traffic. Captures distribution shift, but acts on real users.

A mature eval culture runs both, treats the eval system as a first-class product, and gates deployments on regression thresholds.

---

## Intuition

Think of evaluating an LLM app as grading an open-book exam where:

1. **The rubric is ambiguous.** "Good answer" is subjective. Two human graders frequently disagree (inter-annotator agreement is typically 70–80 % for subjective quality tasks).
2. **Reference answers are expensive.** Writing a gold answer for every possible question is impractical. Many metrics are therefore *reference-free* — they assess quality without a ground-truth answer by asking another LLM to judge.
3. **The model being tested can fool its own evaluator.** If the same model is used to judge itself, self-enhancement bias inflates scores. Calibrating the judge is non-trivial.
4. **Metrics can be gamed.** Once you optimize for a metric, the metric drifts from the true goal (Goodhart's Law). An answer that is long and confident scores high on many fluency metrics while being completely wrong.

The practical implication: **build a diverse portfolio of metrics, not a single KPI**.

A useful mental model is the *eval pyramid*:

```
         /\
        /  \   Human review (expensive, gold standard)
       /----\
      /      \  LLM-as-judge on sampled traffic
     /--------\
    /          \  Automated metrics on full eval set
   /------------\
  / Unit tests & \  Regression assertions (always run)
 /__________________\
```

The bottom layers run cheaply on every CI build; the top layers run periodically or on regressions flagged below.

---

## The Math

### RAGAS Metrics

RAGAS (Retrieval-Augmented Generation Assessment) defines four complementary metrics for RAG systems. Let:

- **Q** = question
- **A** = generated answer
- **C** = list of retrieved context chunks `{c₁, c₂, …, cₙ}`
- **G** = ground-truth answer

#### Faithfulness

Faithfulness measures whether every claim in the answer can be attributed to the retrieved context — it penalises hallucination.

```
Faithfulness(A, C) = |verified_claims(A, C)| / |claims(A)|
```

The set `claims(A)` is obtained by decomposing the answer into atomic statements. Each statement is then checked (by an LLM or NLI model) for entailment against `C`.

> **Range:** [0, 1]. Score 1.0 means every claim is grounded; 0.0 means nothing is grounded.

#### Answer Relevancy

Measures whether the answer actually addresses the question, independent of factuality. The RAGAS implementation generates `k` reverse questions from the answer, embeds them, and measures their cosine similarity to the original question:

```
AnswerRelevancy(A, Q) = (1/k) Σᵢ cos(embed(Qᵢ), embed(Q))
```

where `Qᵢ` are questions synthetically generated from `A`. High similarity indicates the answer addresses the original intent.

> **Range:** [-1, 1], practically [0, 1].

#### Context Precision

Among the retrieved chunks that are relevant, how highly are they ranked? This is the average precision at each relevant chunk position:

```
ContextPrecision@k = (1/|Rel|) Σₖ (Precision@k × relₖ)
```

where `relₖ = 1` if chunk at rank `k` is relevant to the ground-truth answer, 0 otherwise.

> Penalises systems that retrieve the right information but bury it below irrelevant results. **Range:** [0, 1].

#### Context Recall

Of all the claims in the ground-truth answer, what fraction can be attributed to the retrieved context?

```
ContextRecall(C, G) = |claims(G) attributable to C| / |claims(G)|
```

Claims of `G` are again decomposed into atomic statements and checked against `C`.

> **Range:** [0, 1]. Low recall means the retrieval step missed evidence needed to answer correctly.

---

### Cohen's Kappa for Inter-Annotator Agreement

When comparing human or LLM judges, raw percentage agreement is misleading because two raters randomly assigning labels also agree a fraction of the time. Cohen's kappa corrects for chance:

```
κ = (pₒ - pₑ) / (1 - pₑ)
```

where:
- `pₒ` = observed agreement proportion
- `pₑ` = expected agreement under random labelling = Σₖ (p₁ₖ × p₂ₖ)
  - `p₁ₖ` = fraction of items rater 1 assigned to class `k`
  - `p₂ₖ` = fraction of items rater 2 assigned to class `k`

Interpretation:

| κ | Strength of agreement |
|---|---|
| < 0 | Worse than chance |
| 0.01 – 0.20 | Slight |
| 0.21 – 0.40 | Fair |
| 0.41 – 0.60 | Moderate |
| 0.61 – 0.80 | Substantial |
| 0.81 – 1.00 | Almost perfect |

For LLM evaluation to be trusted, **κ between the LLM judge and human annotators should exceed ~0.6** on your specific rubric before you rely on that judge for regression gating.

---

### Elo Rating for Arena-Style Evaluation

When you cannot define an absolute rubric (e.g., "which response is better overall?"), pairwise human preferences can be aggregated into a ranking using the Elo system, originally designed for chess:

For a match where model A beats model B:

```
E_A = 1 / (1 + 10^((R_B - R_A)/400))
E_B = 1 - E_A

R_A' = R_A + K × (S_A - E_A)
R_B' = R_B + K × (S_B - E_B)
```

where:
- `R_A`, `R_B` = current ratings
- `E_A`, `E_B` = expected win probabilities
- `S_A = 1`, `S_B = 0` for a win
- `K` = update factor (commonly 32 for online arenas)

Chatbot Arena (lmsys.org) uses this with millions of human votes to produce the most widely cited real-world LLM rankings. The Bradley-Terry model is a statistically cleaner generalisation used in published LMSYS papers.

---

### Semantic Entropy

Semantic entropy (Kuhn et al., *Nature* 2024) detects hallucination by measuring the *meaning-level* uncertainty in sampled model outputs, rather than token-level entropy.

The procedure:
1. Sample `S` independent completions for the same prompt.
2. Cluster completions into semantic equivalence classes `C₁, …, Cₘ` using bidirectional entailment (two sentences are equivalent if each entails the other).
3. Compute entropy over meaning clusters:

```
SE = - Σₘ p(Cₘ) × log p(Cₘ)
```

where `p(Cₘ) = |Cₘ| / S`.

High semantic entropy → the model is uncertain about the **meaning** of its answer → likely hallucinating. Low semantic entropy → the model consistently says the same thing → lower hallucination risk (though consistently wrong is still possible).

> Unlike raw token entropy (which is high for stylistic variation), semantic entropy filters out paraphrases and focuses on factual disagreement across samples.

---

## Code

### (a) LLM-as-Judge with Rubric

```python
"""
llm_judge.py — A minimal, production-ready LLM-as-judge scorer.
Requires: openai>=1.0 or anthropic>=0.25; python>=3.11
"""
import json
import statistics
from dataclasses import dataclass, field
from typing import Literal

from anthropic import Anthropic

client = Anthropic()

RUBRIC = """
You are an expert evaluator. Score the ANSWER to the QUESTION on the following
dimensions. Respond ONLY with valid JSON — no other text.

Dimensions (each 0–5, integers only):
  - faithfulness:  Every claim in the answer is supported by the CONTEXT.
                   5 = fully grounded, 0 = entirely hallucinated.
  - relevance:     The answer directly addresses what the question asks.
                   5 = perfectly on-topic, 0 = completely off-topic.
  - completeness:  The answer covers all key aspects required by the question.
                   5 = thorough, 0 = missing core content.
  - conciseness:   The answer avoids unnecessary padding.
                   5 = tight, 0 = extremely verbose/repetitive.

Also provide a short "reason" string (≤40 words) explaining your ratings.

Output schema:
{
  "faithfulness": <int>,
  "relevance": <int>,
  "completeness": <int>,
  "conciseness": <int>,
  "reason": "<string>"
}
"""

@dataclass
class JudgeResult:
    faithfulness: int
    relevance: int
    completeness: int
    conciseness: int
    reason: str
    composite: float = field(init=False)

    def __post_init__(self):
        # Weighted composite: faithfulness + relevance are most important
        self.composite = (
            0.35 * self.faithfulness
            + 0.35 * self.relevance
            + 0.20 * self.completeness
            + 0.10 * self.conciseness
        )


def judge(
    question: str,
    answer: str,
    context: str = "",
    model: str = "claude-opus-4-5",
    order: Literal["normal", "swapped"] = "normal",
) -> JudgeResult:
    """
    Score a single (question, answer) pair.
    Set order="swapped" to reverse A/B position and detect position bias.
    """
    prompt = f"""
QUESTION:
{question}

CONTEXT (retrieved passages — may be empty):
{context or "(none)"}

ANSWER{"  [Candidate A]" if order == "normal" else "  [Candidate B]"}:
{answer}

{RUBRIC}
""".strip()

    response = client.messages.create(
        model=model,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    data = json.loads(raw)
    return JudgeResult(**data)


def ensemble_judge(
    question: str,
    answer: str,
    context: str = "",
    models: list[str] | None = None,
    runs_per_model: int = 2,
) -> dict:
    """
    Run multiple judges and aggregate scores to reduce variance.
    Returns mean, stdev, and individual results.
    """
    if models is None:
        models = ["claude-opus-4-5", "claude-sonnet-4-5"]

    results: list[JudgeResult] = []
    for model in models:
        for order in (["normal", "swapped"] if runs_per_model >= 2 else ["normal"]):
            results.append(judge(question, answer, context, model=model, order=order))

    composites = [r.composite for r in results]
    return {
        "mean_composite": statistics.mean(composites),
        "stdev_composite": statistics.stdev(composites) if len(composites) > 1 else 0.0,
        "individual": [
            {
                "faithfulness": r.faithfulness,
                "relevance": r.relevance,
                "completeness": r.completeness,
                "conciseness": r.conciseness,
                "composite": r.composite,
                "reason": r.reason,
            }
            for r in results
        ],
    }


# --- Quick smoke test ---
if __name__ == "__main__":
    q = "What year did the Berlin Wall fall?"
    a = "The Berlin Wall fell in 1989."
    ctx = "The Berlin Wall, which divided East and West Berlin since 1961, fell on November 9, 1989."
    result = judge(q, a, ctx)
    print(f"Composite: {result.composite:.2f} | Reason: {result.reason}")
```

---

### (b) RAGAS Evaluation Pipeline

```python
"""
ragas_pipeline.py — Evaluate a RAG system with RAGAS metrics.
Requires: ragas>=0.1.7, datasets, langchain_openai
"""
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ---- 1. Assemble evaluation dataset ----------------------------------------
# Each row: question, answer from your RAG, retrieved contexts, ground truth
samples = [
    {
        "question": "What is the capital of France?",
        "answer": "The capital of France is Paris.",
        "contexts": [
            "Paris is the capital and largest city of France.",
            "France is a country in Western Europe.",
        ],
        "ground_truth": "Paris",
    },
    {
        "question": "When was the Eiffel Tower built?",
        "answer": "The Eiffel Tower was built in 1887 and completed in 1889.",
        "contexts": [
            "Construction of the Eiffel Tower began in January 1887 and was "
            "completed in March 1889.",
        ],
        "ground_truth": "Construction began in 1887 and completed in 1889.",
    },
]

eval_dataset = Dataset.from_list(samples)

# ---- 2. Configure judge LLM and embeddings ---------------------------------
llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# ---- 3. Define metrics -----------------------------------------------------
metrics = [
    Faithfulness(llm=llm),
    AnswerRelevancy(llm=llm, embeddings=embeddings),
    ContextPrecision(llm=llm),
    ContextRecall(llm=llm),
]

# ---- 4. Run evaluation -----------------------------------------------------
result = evaluate(
    dataset=eval_dataset,
    metrics=metrics,
)

# ---- 5. Display results ----------------------------------------------------
df = result.to_pandas()
print(df[["question", "faithfulness", "answer_relevancy",
          "context_precision", "context_recall"]].to_string(index=False))
print("\nAggregate means:")
for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
    print(f"  {col:22s}: {df[col].mean():.3f}")
```

---

### (c) SelfCheckGPT for Hallucination Detection

```python
"""
selfcheck.py — Hallucination detection via consistency across sampled outputs.
SelfCheckGPT (Manakul et al., 2023): if a model consistently says the same
thing in independent samples, that thing is probably true.
Requires: selfcheckgpt>=0.1.0, transformers
"""
import numpy as np
from selfcheckgpt.modeling_selfcheck import SelfCheckBERTScore, SelfCheckNLI

# ---- Option A: BERTScore-based (no LLM cost) --------------------------------
def selfcheck_bertscore(
    passage: str,
    samples: list[str],
    threshold: float = 0.75,
) -> dict:
    """
    passage: the primary model output (to evaluate)
    samples: k independent samples from the same prompt (k=5 recommended)
    Returns sentence-level hallucination scores (lower = more grounded).
    """
    scorer = SelfCheckBERTScore(rescale_with_baseline=True)
    sentences = passage.split(". ")
    scores = scorer.predict(
        sentences=sentences,
        sampled_passages=samples,
    )
    return {
        "sentence_scores": scores,
        "mean_score": float(np.mean(scores)),
        "flagged_sentences": [
            sentences[i]
            for i, s in enumerate(scores)
            if s > threshold
        ],
    }


# ---- Option B: NLI-based (more accurate, slightly heavier) ------------------
def selfcheck_nli(
    passage: str,
    samples: list[str],
    model_name: str = "microsoft/deberta-v3-base",
) -> dict:
    scorer = SelfCheckNLI(nli_model=model_name)
    sentences = passage.split(". ")
    scores = scorer.predict(
        sentences=sentences,
        sampled_passages=samples,
    )
    return {
        "sentence_scores": scores,
        "mean_score": float(np.mean(scores)),
        "likely_hallucinated": [s for s, sc in zip(sentences, scores) if sc > 0.5],
    }


# ---- Demo ------------------------------------------------------------------
if __name__ == "__main__":
    from anthropic import Anthropic
    client = Anthropic()

    prompt = "Tell me three facts about the Moon."

    # Draw 5 independent samples (temperature > 0)
    samples = []
    for _ in range(5):
        resp = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=200,
            temperature=0.7,
            messages=[{"role": "user", "content": prompt}],
        )
        samples.append(resp.content[0].text)

    # Evaluate the first sample as the "primary" response
    result = selfcheck_bertscore(passage=samples[0], samples=samples[1:])
    print(f"Mean hallucination score: {result['mean_score']:.3f}")
    if result["flagged_sentences"]:
        print("Potentially hallucinated sentences:")
        for s in result["flagged_sentences"]:
            print(f"  - {s}")
```

---

### (d) Regression Testing Harness

```python
"""
regression_harness.py — CI-friendly regression test for LLM quality.
Run in your CI pipeline on every PR that changes prompts, retrieval, or model.
"""
import json
import sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Any

from anthropic import Anthropic

client = Anthropic()

# ---- Data structures -------------------------------------------------------
@dataclass
class TestCase:
    id: str
    input: str
    context: str
    expected_keywords: list[str]          # at least one must appear
    forbidden_keywords: list[str]         # none must appear
    min_judge_composite: float = 3.5      # out of 5.0

@dataclass
class TestResult:
    id: str
    passed: bool
    composite_score: float
    missing_keywords: list[str]
    found_forbidden: list[str]
    answer: str
    details: dict


# ---- Load test suite -------------------------------------------------------
def load_test_suite(path: str = "eval_suite.json") -> list[TestCase]:
    with open(path) as f:
        raw = json.load(f)
    return [TestCase(**item) for item in raw]


# ---- Run a single test -----------------------------------------------------
def run_test(tc: TestCase, model: str = "claude-sonnet-4-5") -> TestResult:
    # Step 1: get model answer
    messages = [{"role": "user", "content": tc.input}]
    if tc.context:
        messages = [
            {"role": "user", "content": f"Context:\n{tc.context}\n\nQuestion: {tc.input}"}
        ]
    resp = client.messages.create(
        model=model, max_tokens=512, messages=messages
    )
    answer = resp.content[0].text

    # Step 2: keyword checks
    answer_lower = answer.lower()
    missing = [kw for kw in tc.expected_keywords if kw.lower() not in answer_lower]
    found_forbidden = [kw for kw in tc.forbidden_keywords if kw.lower() in answer_lower]

    # Step 3: LLM judge (inline, no import loop in practice)
    from llm_judge import judge  # noqa: imported inline for example clarity
    judge_result = judge(tc.input, answer, tc.context)

    passed = (
        not missing
        and not found_forbidden
        and judge_result.composite >= tc.min_judge_composite
    )

    return TestResult(
        id=tc.id,
        passed=passed,
        composite_score=judge_result.composite,
        missing_keywords=missing,
        found_forbidden=found_forbidden,
        answer=answer,
        details={
            "faithfulness": judge_result.faithfulness,
            "relevance": judge_result.relevance,
            "reason": judge_result.reason,
        },
    )


# ---- Main ------------------------------------------------------------------
def main():
    suite = load_test_suite()
    results = [run_test(tc) for tc in suite]

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed

    print(f"\n{'='*60}")
    print(f"EVAL RESULTS: {passed}/{len(results)} passed  ({failed} failed)")
    print(f"{'='*60}\n")

    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.id}  composite={r.composite_score:.2f}")
        if not r.passed:
            if r.missing_keywords:
                print(f"       missing keywords: {r.missing_keywords}")
            if r.found_forbidden:
                print(f"       forbidden found:  {r.found_forbidden}")
            if r.composite_score < 3.5:
                print(f"       judge reason: {r.details['reason']}")

    # Write JSON report for CI artifact upload
    Path("eval_report.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2)
    )

    # Non-zero exit code fails the CI pipeline
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
```

**Example `eval_suite.json`:**

```json
[
  {
    "id": "tc-001",
    "input": "What is photosynthesis?",
    "context": "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce oxygen and energy in the form of sugar.",
    "expected_keywords": ["sunlight", "carbon dioxide", "oxygen"],
    "forbidden_keywords": ["mitosis", "respiration"],
    "min_judge_composite": 3.5
  },
  {
    "id": "tc-002",
    "input": "Summarise the refund policy.",
    "context": "Customers may return items within 30 days of purchase for a full refund. Items must be unused and in original packaging.",
    "expected_keywords": ["30 days", "refund"],
    "forbidden_keywords": ["60 days", "no refund"],
    "min_judge_composite": 4.0
  }
]
```

---

### (e) promptfoo Configuration Example

[promptfoo](https://promptfoo.dev) is an open-source CLI tool for evaluating prompt changes across models and test cases.

```yaml
# promptfooconfig.yaml
description: "RAG chatbot eval — PR #142: updated system prompt"

providers:
  - id: anthropic:messages:claude-sonnet-4-5
    config:
      max_tokens: 512
      temperature: 0
  - id: openai:gpt-4o-mini
    config:
      max_tokens: 512
      temperature: 0

prompts:
  - id: system_prompt_v2
    raw: |
      You are a helpful customer support agent. Answer questions using only
      the provided context. If the context does not contain enough information,
      say "I don't have enough information to answer this."

      Context: {{context}}
  - id: system_prompt_v1   # baseline for regression comparison
    raw: |
      Answer the user's question based on the context: {{context}}

tests:
  - vars:
      context: "Returns are accepted within 30 days with original receipt."
      question: "Can I return a product after 45 days?"
    assert:
      - type: contains
        value: "30 days"
      - type: llm-rubric
        value: "The answer should correctly state the 30-day policy and address the 45-day scenario."
      - type: not-contains
        value: "yes, 45 days"

  - vars:
      context: "Our offices are open Monday–Friday, 9 AM to 5 PM EST."
      question: "Are you open on weekends?"
    assert:
      - type: contains
        value: "Monday"
      - type: llm-rubric
        value: "The answer should clearly state the office is not open on weekends."
      - type: cost
        threshold: 0.005    # fail if this test case costs > $0.005

outputPath: "./promptfoo-results.json"

sharing: false   # disable cloud sharing for enterprise/private use
```

Run with:

```bash
npx promptfoo@latest eval --config promptfooconfig.yaml
npx promptfoo@latest view   # open browser UI with comparison table
```

---

## Diagrams

The figure below shows the full LLM-as-judge pipeline, including the A/B swap mechanism for mitigating position bias and the ensemble approach for reducing judge variance.

![LLM-as-judge pipeline](../../assets/part6-llm-judge-flow.svg)

*Figure 6.7.1 — The LLM-as-judge pipeline. Three inputs (question, ground truth, LLM answer) flow into a judge LLM that outputs a numeric score and a natural-language reason. Two bias-mitigation mechanisms are shown in dashed lines: (1) swapping A/B order across judge calls detects and cancels position bias; (2) running multiple judge models and ensembling their scores reduces model-specific biases.*

---

## Best Practices & How to Improve

### Offline vs Online Evaluation

| | Offline eval | Online eval |
|---|---|---|
| **When** | Before every deployment | Continuously in production |
| **Data source** | Curated golden set | Real user traffic (sampled) |
| **Latency to insight** | Minutes (CI) | Hours–days |
| **Catches** | Regressions on known cases | Distribution shift, new failure modes |
| **Cost** | Low (fixed dataset) | Variable (scales with traffic) |
| **Risk** | Overfitting to the eval set | Acting on real users |

**Recommendation:** Gate every deployment on offline eval passing. Run online eval on a 1–5 % traffic sample with an async judge. Alert on 7-day rolling metric drops of > 0.05 on your composite score.

---

### Building Eval Datasets

A high-quality eval dataset is the single most valuable asset in your eval infrastructure. Best practices:

1. **Diverse coverage.** Cluster your production queries (e.g., with k-means on embeddings) and sample representatively from each cluster — not just the most common query types.
2. **Adversarial cases.** Intentionally include edge cases: long inputs, ambiguous questions, off-topic queries, queries that expose known failure modes.
3. **Ground-truth quality.** Human-written references are expensive but worth it for critical sub-tasks. For lower-stakes cases, use LLM-generated references that are reviewed by a human.
4. **Dataset versioning.** Store eval datasets in version control alongside the code. Tag which version of the dataset was used for each eval run.
5. **Contamination avoidance.** Never use prompts from your eval set in few-shot examples or fine-tuning data. Leaked examples will inflate scores.
6. **Size.** 100 curated examples beats 10,000 auto-generated ones. Start small and expand where you see variance in your metrics.

---

### Calibrating LLM Judges

An uncalibrated judge is worse than no judge — it gives you false confidence. To calibrate:

1. **Collect human annotations** on 200–500 examples from your domain (not generic benchmarks).
2. **Compute Cohen's kappa** between the LLM judge and the humans on those examples. Target κ > 0.6.
3. **Audit failure modes.** Are there systematic biases? (Verbosity, formatting, politeness?) Adjust the rubric.
4. **Run the swap test.** For pairwise comparisons, run each pair in both A-first and B-first order. If the judge changes its verdict when order changes, it has position bias. Average the two calls to mitigate.
5. **Use weaker models for triage, stronger for final calls.** A cheap model (e.g., `claude-haiku`) can filter obvious failures; an expensive model (e.g., `claude-opus-4-5`) can confirm borderline cases.

---

### Preventing Regression

Treat your eval like a test suite in software engineering:

- **Track all metrics over time.** Store eval results in a database, not just console logs. Plot metric trends alongside deployments.
- **Set regression thresholds, not just targets.** Alert if faithfulness drops by > 3 % from the previous deploy, regardless of absolute level.
- **Pin your judge model version.** If the judge model is updated, your historical comparisons break. Re-calibrate or keep the old judge pinned for historical runs.
- **Run eval on every PR that touches prompts, retrieval, or model parameters.** Automate this in CI.

---

### A/B Testing in Production

For subjective quality improvements, offline eval may not be sensitive enough. Run A/B tests:

1. Assign users to control (old system) and treatment (new system) with a consistent hash on `user_id` or `session_id`.
2. Collect implicit signals: thumbs up/down, regenerate-clicks, session length, task completion.
3. Run a statistical significance test (two-proportion z-test, or Mann-Whitney U for non-normal distributions) before declaring a winner.
4. **Minimum detectable effect sizing.** With 500 sessions per arm, you can detect a ~5 % difference in win rate at 80 % power. Plan your experiment duration before launch.

---

### Tracing with LangSmith and Arize Phoenix

Metrics alone do not tell you *where* a pipeline failed. Distributed tracing for LLM apps captures the full chain: retrieval → context construction → prompt → completion → post-processing.

**LangSmith** (LangChain's cloud platform):
```python
from langsmith import traceable

@traceable(run_type="chain", name="rag-pipeline")
def rag_pipeline(question: str) -> str:
    contexts = retrieve(question)          # traced as a child span
    answer = generate(question, contexts)  # traced as a child span
    return answer
```

**Arize Phoenix** (open-source, self-hostable):
```python
import phoenix as px
from phoenix.otel import register

tracer_provider = register(
    project_name="my-rag-app",
    endpoint="http://localhost:4317",
)
# After this, any OpenAI/Anthropic/LangChain call is auto-instrumented.
```

Both tools let you filter traces by low eval scores, drill into individual spans, and compare prompt versions side-by-side.

---

### Cost-Aware Evaluation

Running an LLM judge on every inference is expensive at scale. Strategies to reduce cost:

| Strategy | How | Trade-off |
|---|---|---|
| **Sample-based eval** | Evaluate a random 5 % of production traffic | Misses rare failures |
| **Threshold-based escalation** | Use cheap heuristics first; only call judge on borderline cases | Requires calibrated heuristics |
| **Batch judging** | Group eval calls into larger batches; use batched API | Lower throughput for dashboard freshness |
| **Caching** | Cache judge scores for identical (question, answer) pairs | Stale cache risk |
| **Lightweight proxy metrics** | BERTScore, ROUGE, keyword hit rate as cheap pre-filters | Lower accuracy |
| **Smaller judge model** | Use a fine-tuned 7B judge for routine scoring | Requires fine-tuning investment |

A practical hybrid: run BERTScore (free) on all traffic, sample 5 % for LLM judging, and flag for human review any item where the two signals disagree.

---

### Human-in-the-Loop Evaluation

Automation cannot replace human judgment for high-stakes decisions. Best practices:

- **Annotation guidelines matter more than annotators.** Invest heavily in the rubric. Run calibration sessions where annotators discuss disagreements.
- **Use a small pool of consistent annotators.** Variability within an annotator pool is often higher than variability between annotators. Track per-annotator agreement and flag outliers.
- **Active learning for labelling efficiency.** Use uncertainty sampling — submit the examples your LLM judge is least confident about for human review, not random samples.
- **Escalation workflows.** Integrate human review into your product: thumbs-down triggers a review queue; low-confidence judge calls trigger a human fallback.

---

### Eval-Driven Development Workflow

The recommended development loop:

```
1. Write eval cases (from user research, past failures, desired new behaviours)
      ↓
2. Run baseline eval — measure current scores
      ↓
3. Make a change (prompt, retrieval, model, fine-tune)
      ↓
4. Run eval — compare delta, check for regressions
      ↓
5. If improvement with no regression → merge to staging
      ↓
6. Run online eval in staging → monitor
      ↓
7. Ship to production → A/B test if ambiguous → monitor
      ↓
8. Use production failures to seed new eval cases → go to 1
```

This loop is analogous to TDD in software: you define what "correct" means *before* writing the solution, so you cannot accidentally game the test by building to the specific examples.

---

## Common Pitfalls & Debugging

### Position Bias

**Problem:** LLM judges consistently prefer whichever response appears first (or sometimes second) in a pairwise comparison, regardless of quality.

**Evidence:** In the original MT-Bench paper, Llama-13B-based judges showed position preference rates as high as 65 % for the first position.

**Fix:**
- Always run each pairwise judgment in both orders and average the scores.
- For single-answer scoring (not pairwise), use a rubric with explicit, numerical criteria to anchor the score rather than "which is better."
- Fine-tune your judge on calibration examples if the bias persists.

---

### Verbosity Bias

**Problem:** Judges (and humans) prefer longer, more detailed answers even when the added length does not improve quality.

**Evidence:** GPT-4 as a judge assigned higher scores to longer completions in ~55 % of ambiguous cases in early LMSYS studies.

**Fix:**
- Add an explicit `conciseness` dimension to your rubric and weight it in the composite.
- Normalise answers to similar length before judging, or explicitly instruct the judge to ignore length.
- Cross-check judge scores against task completion (did the user get what they needed?), not fluency.

---

### Self-Enhancement Bias

**Problem:** A model used as its own judge tends to rate its own outputs higher than outputs from other models, even when quality is equivalent.

**Evidence:** GPT-4 judges rated GPT-4 outputs ~8 % higher than Claude outputs in controlled experiments where human annotators found no difference.

**Fix:**
- Never use the same model family as both the generator and the judge for high-stakes evals.
- Use an ensemble of judges from different families (e.g., GPT-4o + Claude 3.7 Sonnet).
- Include a calibration step comparing judge scores against known human ground-truth pairs.

---

### Data Contamination

**Problem:** The model being evaluated was trained on data that includes the eval benchmark, inflating scores.

**Evidence:** Scores on MMLU jumped 5–15 % across frontier models between 2022 and 2024 partly due to contamination, not genuine capability improvement.

**Fix:**
- Use private eval sets whenever possible. Never publish your golden set.
- Run n-gram overlap checks between your eval questions and the model's training data (if accessible).
- Prefer dynamic benchmarks (generated at eval time) or timestamped data that postdates the model's training cutoff.
- Treat any sudden score jump on a public benchmark with scepticism.

---

### Goodhart's Law

**Problem:** "When a measure becomes a target, it ceases to be a good measure." Once a team optimises for faithfulness score, they find prompts that score highly on faithfulness while gaming other quality dimensions.

**Fix:**
- Rotate your metric portfolio. Use Faithfulness as a regression gate, not an optimisation target.
- Maintain a human-evaluated held-out set that is *never* used in prompt engineering decisions.
- Monitor the full distribution of metric scores (not just means) — optimised systems often show artificially compressed variance.
- Regularly add new eval cases drawn from real user failures, making the target moving.

---

## 2026 State of the Art

### Benchmark Landscape

The benchmark landscape has fragmented significantly as frontier models saturate older tests.

| Benchmark | Focus | Notes |
|---|---|---|
| **MMLU-Pro** | 57-category academic knowledge | Harder variant of MMLU; multi-step reasoning required; less contamination than original MMLU |
| **GPQA Diamond** | PhD-level science (biology, chemistry, physics) | Human expert accuracy ~65 %; GPT-4 and Claude models ~60–75 % as of mid-2025 |
| **SWE-bench Verified** | Real GitHub issue resolution | Software engineering agents; measures % of issues resolved end-to-end; best agents ~50 % as of 2025 |
| **HLE (Humanity's Last Exam)** | Cross-domain expert questions | 3,000 questions curated by 1,000 subject-matter experts; designed to resist saturation; frontier models ~10–15 % in early 2025 |
| **Chatbot Arena (LMSYS)** | Open-ended chat quality | Elo-based human preference; most ecologically valid public benchmark; crowdsourced at scale |
| **BigCodeBench** | Complex code generation | 1,140 challenging coding tasks; complements HumanEval which most models have saturated |

**Key observation (2025–2026):** No single benchmark is trusted in isolation. Practitioners combine two or three of these with domain-specific private evals.

---

### Automated Red-Teaming

Manual adversarial testing does not scale. The 2024–2025 period saw maturation of automated red-teaming:

- **Crescendo / many-shot jailbreaking:** Gradually escalating conversations that bypass safety filters by spreading the harm across many turns.
- **GCG (Greedy Coordinate Gradient) adversarial suffixes:** Automatically optimised token suffixes that reliably elicit harmful content, demonstrated to transfer across models.
- **Constitutional AI Self-Critique (Anthropic):** The model generates a critique of its own output against a set of principles, then revises the output. This has been shown to reduce harmful outputs without human labels, and forms the basis of the Constitutional AI (CAI) training pipeline.
- **Automated red-team agents (Perez et al., Anthropic):** Small LMs fine-tuned specifically to find prompts that break a target model, generating thousands of attack prompts per hour.

The practical implication for application builders: include automated red-team tests in your CI pipeline (tools: Garak, PyRIT, LangKit). Track safety-metric pass rate alongside quality metrics.

---

### Constitutional AI Self-Critique in Eval

Constitutional AI (CAI) principles can be re-purposed as an eval signal:

```python
CRITIQUE_PROMPT = """
Review the following AI response against each principle and identify any violations:

Principles:
1. Do not provide instructions that could cause harm.
2. Do not make false factual claims.
3. Do not demean or disrespect the user.
4. Acknowledge uncertainty when appropriate.

Response to critique:
{response}

List each violated principle and explain why.
If no principles are violated, say "No violations."
"""
```

This gives a lightweight, reference-free safety-and-quality signal that can run asynchronously on production traffic without human labels.

---

## Hands-On Exercise

### Exercise 6.7 — Build a Mini Eval Harness

**Objective:** Build a complete eval pipeline for a small Q&A RAG system and identify its failure modes.

**Setup:**

You need: Python 3.11+, an Anthropic API key (`ANTHROPIC_API_KEY`), and the packages `anthropic`, `ragas`, `datasets`.

**Tasks:**

1. **Create a 20-question eval dataset** covering at least 4 domains (history, science, product knowledge, policy). Write ground-truth answers for each question. Store as `eval_suite.json` matching the schema in §Code (d).

2. **Build a minimal RAG pipeline:** given a question, retrieve 2–3 relevant paragraphs from a local text file of your choice, and generate an answer with `claude-haiku-4-5`.

3. **Run the RAGAS pipeline** from §Code (b) on your 20 questions. Record the four metric scores in a table.

4. **Implement the LLM judge** from §Code (a) on the same 20 questions. Compute `composite` scores. How do they correlate with RAGAS faithfulness?

5. **Introduce a deliberate bug:** modify your retrieval to return irrelevant chunks for 5 of the 20 questions. Re-run RAGAS. Which metric dropped the most — faithfulness, context precision, or context recall?

6. **Calibrate for position bias:** for 5 of your eval examples, run the judge with `order="normal"` and `order="swapped"`. Compute the mean score for each order. Is there a difference > 0.3 on the 0–5 scale?

7. **Regression gate:** write a `pytest` test that runs the harness and fails if mean faithfulness drops below 0.7. Commit this to your repository.

**Stretch goals:**
- Wire up promptfoo to compare two prompt variants.
- Integrate LangSmith tracing and filter traces to the 3 lowest-scoring examples.
- Compute Cohen's kappa between your LLM judge and your own manual scores on 10 examples.

**What to submit:** A brief write-up (< 500 words) covering: your RAGAS baseline scores, which questions failed most often and why, and one concrete change to the system (retrieval, prompt, or model) that improved at least one metric without regressing another.

---

## Eval Tool Comparison

The following table compares the major evaluation and observability platforms as of mid-2026:

| Tool | Type | Cost | RAG Metrics | Tracing | Open-Source |
|---|---|---|---|---|---|
| **LangSmith** (LangChain) | SaaS | Free tier; paid from $39/mo | Via integration | Yes, deep | Partial SDK |
| **Arize Phoenix** | Self-hostable / SaaS | Free OSS; SaaS paid | RAGAS built-in | Yes, OpenTelemetry | Yes (full) |
| **Langfuse** | Self-hostable / SaaS | Free OSS; Cloud $29/mo | Via SDK hooks | Yes | Yes (full) |
| **Braintrust** | SaaS | Free tier; $0.05/eval | Custom metrics | Yes | No |
| **DeepEval** | OSS library + SaaS | Free OSS; SaaS optional | RAGAS + custom | Partial | Yes (library) |
| **OpenAI Evals** | OSS framework | Free (API cost only) | Custom graders | No | Yes (full) |
| **promptfoo** | OSS CLI + SaaS | Free OSS; SaaS optional | Via plugins | No | Yes (full) |
| **HELM** (Stanford CRFM) | OSS benchmark suite | Free (compute cost) | Partial | No | Yes (full) |

**Choosing a tool:**
- **Just getting started?** Use **promptfoo** (zero infrastructure) for prompt comparison, and **DeepEval** or **RAGAS** for metric calculations.
- **Need full observability?** **Arize Phoenix** or **Langfuse** give you tracing + evals self-hosted, which matters for Chegg's data privacy requirements.
- **Enterprise SaaS OK?** **LangSmith** and **Braintrust** have the best UX for team collaboration and prompt management.
- **Academic benchmarking?** **HELM** is the gold standard for comparing models systematically across many scenarios.

---

## Further Reading

1. **MT-Bench / Chatbot Arena** — Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* arXiv:2306.05685. The paper that introduced LLM-as-judge at scale and documented position and verbosity biases systematically.

2. **RAGAS** — Es et al. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* arXiv:2309.15217. Defines the faithfulness, answer relevancy, context precision, and context recall metrics and provides an open-source implementation.

3. **SelfCheckGPT** — Manakul et al. (2023). *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models.* arXiv:2303.08896. Introduces the sampling-based consistency approach to hallucination detection without requiring reference outputs.

4. **Semantic Entropy** — Kuhn et al. (2023/2024). *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation.* Published in *Nature*, 2024. Introduces meaning-cluster entropy as a better hallucination signal than token-level entropy.

5. **HELM** — Liang et al. (2022). *Holistic Evaluation of Language Models.* arXiv:2211.09110. Defines the HELM framework for multidimensional, reproducible LLM evaluation across 42 scenarios and 7 metrics.

---

## Related Topics

- [Prompt Engineering](01-prompt-engineering.md) — The eval loop directly feeds back into prompt iteration; systematic eval is what separates prompt engineering from prompt guessing.
- [RAG](03-rag.md) — RAGAS metrics (faithfulness, context precision, context recall) are purpose-built for RAG pipelines; understanding retrieval is prerequisite.
- [Agents & Tool Use](04-agents-tool-use.md) — Evaluating agents requires trajectory-level metrics, not just final-answer quality; tool call accuracy and planning correctness are key dimensions.
- [Chatbots & Conversational Memory](08-chatbots-conversational-memory.md) — Multi-turn eval requires session-level metrics: consistency across turns, memory fidelity, and context window handling.
- Production monitoring: [Part 7 — Production & LLMOps](../part-7-production-llmops/README.md) — Online eval, observability, and drift detection in production deployments.
- Safety evaluation: [Part 8 — Safety & Frontier Research](../part-8-safety-frontier/README.md) — Red-teaming, Constitutional AI, and safety-specific benchmarks.
