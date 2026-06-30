# §7.4 MLOps Fundamentals

> [← Part 7 index](README.md) · [Course home](../README.md)

**TL;DR.** MLOps is the discipline of applying DevOps principles — version control, CI/CD, automated testing, continuous monitoring — to the full ML lifecycle: data ingestion, feature engineering, model training, evaluation, deployment, and ongoing operation. Unlike classical software, ML systems have three axes of change: the code, the model weights, and the data. Taming all three simultaneously requires experiment tracking (W&B, MLflow), data versioning (DVC, LakeFS), model registries with staged promotion, CI/CD eval gates that block regressions, and feature stores that decouple engineering from serving. For LLM-specific workloads the same foundations apply but with extra layers: prompt versioning, LLM-as-judge eval, human feedback loops, and cost-aware routing decisions. Master these primitives and you gain reproducibility, auditability, safe rollout, and the ability to iterate quickly without breaking production.

---

## Definition

### What Is MLOps?

**MLOps** (Machine Learning Operations) is the set of practices, tools, and cultural norms that makes machine learning systems reliable, reproducible, and continuously improvable in production. It is the intersection of three disciplines:

- **Machine Learning** — model development, training, and evaluation
- **Software Engineering** — version control, testing, CI/CD, APIs
- **Data Engineering** — pipelines, warehouses, quality checks, lineage

The core insight is that an ML model is not a one-time artifact — it is a living system that must be retrained as data drifts, tested as code changes, and governed as regulations evolve. MLOps provides the scaffolding to manage all of that at scale.

---

### MLOps Maturity Levels (0–3)

The Google MLOps whitepaper defines four maturity levels. Each builds on the previous.

#### Level 0 — Manual Process

- Data scientists work in notebooks, manually.
- Training is a one-off scripted event.
- Model is exported as a pickle or ONNX file and handed to engineers.
- No versioning, no automated tests, no monitoring.
- Feedback loops: **none**. When the model degrades, nobody knows until users complain.
- Typical organizations: early-stage startups, research teams with no production system.

**Symptoms:** "We retrained last quarter and it's probably fine." "The model is in an S3 bucket somewhere." "We don't know what data was used."

#### Level 1 — ML Pipeline Automation

- Training is wrapped in a reproducible pipeline (Airflow, Kubeflow, Prefect).
- Experiments are tracked (MLflow, W&B) with parameters, metrics, and artifacts.
- A model registry exists — models are tagged as `Staging` or `Production`.
- Basic CI: unit tests run on code changes, but eval is still manual.
- Data is versioned at the snapshot level (DVC, timestamped partitions).
- Monitoring: basic uptime, latency, and perhaps input distribution checks.

**Symptoms:** "We can reproduce any training run from three months ago." "Staging approval is a manual sign-off from the ML lead."

#### Level 2 — Automated Training & Continuous Delivery

- Automated retraining triggers: scheduled, data-drift-triggered, or PR-triggered.
- CI/CD pipeline includes an **eval gate** — new model must beat baseline on held-out eval set before it can be promoted.
- Shadow mode deployment: new model serves alongside old model, responses logged but not shown to users.
- Feature store: features computed once, reused across training and serving.
- Data quality gates: schema validation, freshness checks, distribution monitoring.
- Model cards generated automatically.

**Symptoms:** "We ship new models multiple times per week." "A regression in eval blocks the deploy automatically."

#### Level 3 — Full MLOps / Continuous Everything

- Continuous training on streaming data or on sliding windows.
- Continuous evaluation: LLM-as-judge or human-in-the-loop feedback loops integrated into the pipeline.
- Automated canary rollouts with automatic rollback if SLO is breached.
- Multi-model serving: A/B tests, bandit-style traffic allocation.
- Complete data lineage: every training row is traceable to a source event.
- Cost-aware routing: experiments factored into budget decisions automatically.
- ML platform team owns the infrastructure; model teams focus purely on model quality.

**Symptoms:** "The system decided to roll back the model at 3am because error rate went up 0.4%." "Every prediction in production is traceable to a training example."

---

### Experiment Tracking

Experiment tracking is the practice of recording every training run's configuration, outputs, and artifacts so that:

1. You can reproduce any past result.
2. You can compare runs to find what works.
3. You have an audit trail for compliance and debugging.

**What to log on every run:**

| Category | Examples |
|---|---|
| **Hyperparameters** | learning rate, batch size, weight decay, architecture name |
| **Metrics** | train loss, val loss, F1, BLEU, ROUGE, pass@k, hallucination rate |
| **Artifacts** | model checkpoint, tokenizer config, ONNX export, confusion matrix PNG |
| **Environment** | Python version, library versions (requirements.txt hash), GPU type |
| **Data** | dataset version hash, split sizes, preprocessing config |
| **Code** | Git commit SHA, diff patch if uncommitted changes |
| **System** | peak GPU memory, wall-clock time, cost estimate |

**MLflow** is the most widely deployed open-source tracker. It has four components:

- **Tracking** — logs parameters, metrics, and artifacts via a Python client or autologging.
- **Projects** — reproducible packaging of code as MLproject YAML.
- **Models** — model format with flavors (sklearn, pytorch, pyfunc) and a serving layer.
- **Registry** — model versioning with lifecycle stages: `None → Staging → Production → Archived`.

**Weights & Biases (W&B)** is the dominant cloud-hosted tracker, popular for deep learning and LLM work:

- Real-time metric streaming with interactive dashboards.
- `wandb.Artifact` for large artifacts (datasets, checkpoints) with content-addressed storage.
- Sweeps: hyperparameter search with Bayesian or grid/random strategies.
- W&B Tables: structured outputs (predictions, errors) with filtering and sorting.
- W&B Prompts (2024+): prompt versioning and chain-of-thought tracing.

---

### Data Versioning

Data versioning is the practice of giving every dataset state a unique identifier so that a training run can always be reproduced against the exact same data.

**Why it matters:**

- A model trained on data from January may behave differently from one trained on February data, even with identical code and hyperparameters.
- Without data versioning, "retrain from scratch" is not reproducible.
- Audits and incident investigations require knowing what data was in scope.

**DVC (Data Version Control):**

- Works alongside Git. Large files (datasets, models) are stored in a remote (S3, GCS, Azure Blob) while a small `.dvc` pointer file is committed to Git.
- `dvc run` creates pipeline stages with dependency tracking — like `make` for ML pipelines.
- `dvc repro` re-runs only the stages whose inputs changed.
- `dvc push`/`dvc pull` moves data between remote and local cache.

**LakeFS:**

- Git-like branching and merging for data lakes (S3, GCS, ADLS).
- Every commit gets a hash; branches allow experimentation on data without affecting production.
- `lakectl diff` shows what changed between two data versions.
- Supports atomic commits — no partial data states.

**Delta Lake / Apache Iceberg:**

- Table-format standards for data lakes with transaction semantics.
- Time-travel queries: `SELECT * FROM table VERSION AS OF 42` gives you row-level history.
- Schema evolution: adding/dropping columns without breaking downstream readers.

---

### Model Versioning and the Model Registry

A **model registry** is a centralized store where trained models are catalogued, versioned, and promoted through lifecycle stages.

**Lifecycle stages:**

```
None (candidate)  →  Staging (tested)  →  Production (serving live traffic)
                                       →  Archived (retired, kept for audit)
```

**What a registry entry contains:**

- Unique version number within a model name.
- Pointer to artifact storage (S3 URI, W&B artifact reference).
- Git commit SHA of the training code.
- Data version that produced the model.
- Evaluation metrics at promotion time.
- Who promoted it and when (audit log).
- Tags: team, use-case, SLO tier.

**Semantic versioning for models:**

- `MAJOR` — architecture change, incompatible API (new input/output schema).
- `MINOR` — significant retrain (new data, improved metrics, same API).
- `PATCH` — hot-fix fine-tune, no architecture change.

This mirrors software semver but the semantic triggers are different because model "behavior" cannot be fully captured by an API contract.

---

### CI/CD for ML

Classical CI/CD tests that code does what the engineer intends. ML CI/CD tests that the model does what the business intends. The two types of tests must coexist.

**ML CI pipeline stages:**

1. **Lint & Unit Tests** — standard code quality (flake8, mypy, pytest for data transforms).
2. **Data Validation** — schema checks, freshness, distribution checks (Great Expectations, Pandera).
3. **Training Smoke Test** — run training for N steps on a small dataset; assert loss decreases.
4. **Eval Gate** — evaluate candidate model on held-out eval set; compare to registered production model; block if any metric regresses beyond threshold.
5. **Integration Test** — deploy model to staging endpoint; run synthetic traffic; assert latency and error rate SLOs.
6. **Security Scan** — check for dependency vulnerabilities, model extraction risk (if relevant).
7. **Artifact Publishing** — register new model version in registry; tag as `Staging`.

**Eval gate logic:**

```python
if new_model_metric < production_model_metric * (1 - REGRESSION_THRESHOLD):
    sys.exit(1)  # Block the deploy
```

Where `REGRESSION_THRESHOLD` is typically 0.01–0.05 (1–5% degradation triggers a block).

---

### Feature Stores

A **feature store** is a system for managing ML features — computed values derived from raw data — with separate paths for offline (training) and online (serving).

**The problem feature stores solve:**

Without a feature store, the same feature logic (e.g., "user's average purchase value over last 30 days") is implemented twice: once in a batch Spark job for training, once in a real-time microservice for serving. These implementations drift over time, causing **training-serving skew** — the model sees a different feature distribution at serving time than it saw during training.

**Offline store:**

- Columnar storage (Parquet on S3, BigQuery, Snowflake).
- Optimized for bulk reads: "give me all features for all users in Q3."
- Used for training and batch scoring.
- Point-in-time correct lookups: when requesting features for a label event at time T, return feature values as of T (not a later state).

**Online store:**

- Low-latency key-value store (Redis, DynamoDB, Bigtable).
- Optimized for single-entity lookups: "give me features for user 12345 right now."
- Used for real-time inference.
- Target latency: < 5ms at p99.

**Feature backfill:**

When a new feature is added to the store, historical values must be computed retroactively. This is computationally expensive and must be done before the feature can be used in training.

**Popular platforms:** Feast (open-source), Tecton (managed), Databricks Feature Store, Vertex AI Feature Store, Hopsworks.

---

### Orchestration for ML Pipelines

ML pipelines require orchestration — a system that schedules, monitors, and retries the steps of a pipeline in the right order with the right dependencies.

**Apache Airflow:**

- DAG-based scheduler written in Python.
- Rich operator ecosystem (Spark, BigQuery, Kubernetes, HTTP).
- Webserver UI for monitoring and manual reruns.
- Weakness: poor support for dynamic tasks, heavyweight setup.
- Common pattern: one DAG per ML pipeline (ingest → preprocess → train → evaluate → register).

**Prefect:**

- Python-native flows and tasks with `@flow` and `@task` decorators.
- Dynamic task graphs: tasks can create sub-tasks at runtime.
- Prefect Cloud or self-hosted server for orchestration and observability.
- Better developer experience for Python-first teams.

**Dagster:**

- Asset-oriented: you define **software-defined assets** (datasets, models) and Dagster figures out the execution graph.
- First-class support for data quality checks (asset checks).
- Strong type system for asset dependencies.
- Excellent for teams that think in terms of data products rather than jobs.

**Kubeflow Pipelines:**

- Kubernetes-native ML pipelines.
- Each pipeline step runs in its own container.
- Tight integration with Vertex AI and MLflow.
- Heavyweight but production-grade for large organizations.

---

### Deployment Strategies

**Canary rollout:**

Route a small fraction of traffic (e.g., 5%) to the new model while the rest goes to the current production model. Monitor metrics. If metrics hold, gradually increase the fraction (5% → 25% → 50% → 100%). Roll back immediately if any SLO is breached.

**Blue-green deployment:**

Run two identical production environments ("blue" = current, "green" = new). Switch 100% of traffic from blue to green in one atomic step. If issues arise, switch back immediately. No gradual ramp — the switch is binary.

**Shadow mode:**

The new model receives copies of all production requests and generates responses, but those responses are **never returned to users**. Output is logged for offline comparison. Use this to gather metrics on the new model before any traffic risk.

**A/B testing:**

Route two user cohorts to different model versions for a defined period. Measure business metrics (click-through, conversion, retention) in addition to ML metrics. Requires randomization and statistical significance testing.

---

### Error Budgets and SLOs for ML Systems

An **SLO (Service Level Objective)** is a measurable target for a system attribute. An **error budget** is the allowed failure rate implied by that SLO.

**Example SLOs for an LLM inference API:**

| SLO | Target |
|---|---|
| Availability | 99.9% |
| p50 TTFT (time to first token) | < 200ms |
| p99 TTFT | < 1500ms |
| Hallucination rate (LLM-judge) | < 5% |
| Safety refusal false-positive rate | < 2% |
| Model quality (eval pass rate) | >= 92% |

**Error budget:**

$$\text{error\_budget\_hours} = (1 - \text{SLO\_target}) \times \text{period\_hours}$$

For a 99.9% availability SLO over 30 days:

$$\text{error\_budget} = (1 - 0.999) \times 30 \times 24 = 0.001 \times 720 = 0.72 \text{ hours} \approx 43 \text{ minutes}$$

When the error budget is exhausted, new features are frozen and the team focuses exclusively on reliability until the budget is replenished in the next period.

---

## Intuition

### Why ML Is Different from Software

In classical software, the system's behavior is fully determined by the code. Change the code, change the behavior. Testing is deterministic.

In ML, the system's behavior is determined by **three things simultaneously**: the code, the model weights, and the training data. Two identical code deployments will behave differently if they were trained on different data. A model trained on data from six months ago may drift in quality as the real-world distribution shifts, even though no code changed.

This is the fundamental reason why MLOps cannot be a simple extension of DevOps. You need separate versioning systems for each axis:

```
Axis 1: Code          → Git, GitHub Actions, semver
Axis 2: Model weights → Model registry, MLflow/W&B artifacts
Axis 3: Data          → DVC, LakeFS, Delta Lake
```

And you need an orchestration layer that tracks the relationships between them: "this model version was trained on this data version using this code version."

### The Reproducibility Principle

The gold standard of MLOps is: given any production incident or quality question, you can deterministically reproduce any past model behavior. This requires:

1. **Code reproducibility**: pinned dependencies, Docker images, Git SHAs.
2. **Data reproducibility**: immutable snapshots, versioned feature stores.
3. **Environment reproducibility**: containerized training, fixed random seeds, deterministic ops.
4. **Config reproducibility**: all hyperparameters logged, no magic constants in code.

Failing on any one of these four axes means you cannot fully reproduce a past run.

### The Eval-Driven Development Loop

The right mental model for ML development is not "write code, run tests, merge" — it is "define evaluation, run evaluation, improve model, re-evaluate."

The evaluation is the north star. Changing the model without a clear eval improvement is not progress — it is just change. CI/CD for ML enforces this: the eval gate means that if you cannot demonstrate a metric improvement (or at minimum no regression), the code does not ship.

This creates a healthy culture where engineers and scientists compete to improve the eval, and the eval is continuously audited to make sure it still measures what the business cares about.

### Canary Rollouts as Hypothesis Tests

A canary rollout is best understood as a controlled experiment where:

- **Null hypothesis**: the new model performs the same as or worse than the current model.
- **Treatment group**: the 5% of users routed to the new model.
- **Metric**: your primary SLO (e.g., session success rate, user satisfaction score).
- **Decision rule**: if metric is statistically significantly better, increase traffic; if significantly worse, roll back.

The gradual traffic ramp gives you statistical power while limiting blast radius. At 5% traffic, a severe regression affects only 5% of users before automatic rollback triggers.

---

## The Math

### Semantic Versioning for Models

Software semver rules adapted for ML:

$$\text{version} = \text{MAJOR}.\text{MINOR}.\text{PATCH}$$

| Increment | Trigger (ML context) |
|---|---|
| MAJOR | Breaking change to input/output schema; architecture change that changes embedding space |
| MINOR | Retrain on new data; significant metric improvement; new fine-tuning objective |
| PATCH | Bug fix in post-processing; minor calibration adjustment; dependency update with no behavioral change |

**Compatibility rule**: downstream consumers must be able to handle any `MINOR` or `PATCH` update within the same `MAJOR` version without code changes.

### Welch's t-Test for Eval Regression Detection

When comparing two model versions on an eval set where sample metrics have unknown and potentially unequal variances, use Welch's t-test:

$$t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}$$

Where:
- $\bar{x}_1, \bar{x}_2$ — mean metric scores for model 1 and model 2
- $s_1^2, s_2^2$ — sample variances of the metric scores
- $n_1, n_2$ — number of eval examples for each model

The degrees of freedom (Welch-Satterthwaite approximation):

$$\nu = \frac{\left(\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}\right)^2}{\dfrac{\left(s_1^2/n_1\right)^2}{n_1-1} + \dfrac{\left(s_2^2/n_2\right)^2}{n_2-1}}$$

**Decision rule**: reject the null hypothesis (no difference) when $|t| > t_{\nu, \alpha/2}$ for a chosen significance level $\alpha$ (typically 0.05).

**Practical use in eval gates**: compute $t$ after each model update. If the new model is significantly worse ($t < -t_{\nu, 0.025}$, one-tailed), block the deployment. If no significant difference, allow deployment (accepting equivalent performance as acceptable).

### PSI (Population Stability Index) for Data Drift

PSI measures how much the distribution of a feature or model score has shifted between a baseline (training) and a monitoring window:

$$\text{PSI} = \sum_{i=1}^{n} \left(A_i - E_i\right) \ln\left(\frac{A_i}{E_i}\right)$$

Where:
- $A_i$ — fraction of actual (current) observations in bucket $i$
- $E_i$ — fraction of expected (baseline) observations in bucket $i$
- $n$ — number of buckets (typically 10–20 equal-width or equal-frequency bins)

**Interpretation thresholds:**

| PSI | Meaning | Action |
|---|---|---|
| < 0.1 | Insignificant shift | No action required |
| 0.1 – 0.25 | Moderate shift | Investigate, monitor closely |
| > 0.25 | Significant shift | Consider retraining |

**Connection to KL divergence**: PSI is the symmetric version of KL divergence. It equals $\text{KL}(A \| E) + \text{KL}(E \| A)$ (the sum of both directions), making it more robust to which distribution is the "reference."

### Canary Rollout Mathematics

With traffic split $\alpha$ routed to the canary (new model) and $(1-\alpha)$ to production:

**Expected value of an aggregate metric $M$:**

$$\mathbb{E}[M_{\text{observed}}] = \alpha \cdot \mathbb{E}[M_{\text{canary}}] + (1-\alpha) \cdot \mathbb{E}[M_{\text{production}}]$$

**Variance of the estimate** (for monitoring purposes):

$$\text{Var}[\hat{M}_{\text{canary}}] = \frac{\sigma^2_{\text{canary}}}{n \cdot \alpha}$$

Where $n$ is total request volume and $\sigma^2_{\text{canary}}$ is the per-request metric variance.

**Key insight**: at small $\alpha$ (5%), you need roughly $1/\alpha = 20\times$ more total traffic to achieve the same statistical power as a 50/50 split. This is the blast-radius vs. detection-speed tradeoff.

**Minimum detectable effect size** at a given $\alpha$ split and total traffic $N$:

$$\delta_{\min} = z_{\alpha/2} \cdot \sqrt{\frac{\sigma^2}{\alpha \cdot N} + \frac{\sigma^2}{(1-\alpha) \cdot N}} = z_{\alpha/2} \cdot \sigma \cdot \sqrt{\frac{1}{\alpha(1-\alpha) N}}$$

### Error Budget Calculation

$$\text{error\_budget\_minutes} = (1 - \text{SLO}) \times T_{\text{period\_minutes}}$$

For a 99.5% availability SLO over a 28-day period:

$$\text{error\_budget} = (1 - 0.995) \times 28 \times 24 \times 60 = 0.005 \times 40320 \approx 201.6 \text{ minutes}$$

**Burn rate**: how fast the budget is being consumed relative to baseline:

$$\text{burn\_rate} = \frac{\text{actual\_error\_rate}}{\text{allowed\_error\_rate}} = \frac{\text{actual\_error\_rate}}{1 - \text{SLO}}$$

A burn rate > 1 means the budget will be exhausted before the period ends at the current rate. A burn rate > 14.4 (Google's recommended fast-burn threshold for 99.9% SLO) should trigger a page.

### A/B Test Sample Size for Eval

To detect a relative change $\delta$ in a metric with baseline mean $\mu$ and standard deviation $\sigma$, at significance level $\alpha$ and power $1-\beta$:

$$n = \frac{2\sigma^2 (z_{\alpha/2} + z_\beta)^2}{(\delta \cdot \mu)^2}$$

Where:
- $z_{\alpha/2} = 1.96$ for $\alpha = 0.05$ (two-tailed)
- $z_\beta = 0.84$ for $\beta = 0.20$ (80% power)
- $\delta$ — minimum relative effect size to detect (e.g., 0.02 = 2%)

**Example**: baseline eval pass rate $\mu = 0.88$, $\sigma = 0.32$ (Bernoulli), want to detect a 2% relative drop ($\delta \cdot \mu = 0.0176$):

$$n = \frac{2 \times 0.32^2 \times (1.96 + 0.84)^2}{(0.0176)^2} \approx \frac{2 \times 0.1024 \times 7.84}{0.00031} \approx 5198 \text{ examples per arm}$$

This tells you how large your eval set needs to be to reliably detect a 2% regression. With a smaller eval set, meaningful regressions will be statistically invisible.

---

## Code

All examples use Python stdlib + numpy. Install notes are in comments for extra dependencies.

### 1. MLflow Experiment Logging

```python
# pip install mlflow
"""
MLflow experiment tracking example.
Demonstrates logging params, metrics, artifacts, and tagging.
Run: python mlflow_tracking.py
Starts a local MLflow UI at http://localhost:5000 (run `mlflow ui` separately).
"""

import json
import os
import tempfile
import numpy as np

# Simulate importing mlflow; replace with real import in production
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("mlflow not installed. Run: pip install mlflow")
    print("Showing logging logic as pseudo-code.")


def train_model(learning_rate: float, batch_size: int, n_epochs: int) -> dict:
    """Simulate a training run returning per-epoch metrics."""
    rng = np.random.default_rng(seed=42)
    metrics_per_epoch = []
    loss = 2.5
    for epoch in range(n_epochs):
        loss *= (1 - learning_rate * (0.8 + 0.4 * rng.random()))
        val_loss = loss * (1 + 0.1 * rng.standard_normal())
        accuracy = 1 - val_loss / 3.0
        metrics_per_epoch.append({
            "epoch": epoch + 1,
            "train_loss": loss,
            "val_loss": val_loss,
            "accuracy": accuracy,
        })
    return {"final": metrics_per_epoch[-1], "history": metrics_per_epoch}


def run_experiment(
    experiment_name: str = "my-llm-finetuning",
    learning_rate: float = 2e-4,
    batch_size: int = 32,
    n_epochs: int = 5,
):
    """Log a full training run to MLflow."""
    if not MLFLOW_AVAILABLE:
        print(f"Would log: lr={learning_rate}, bs={batch_size}, epochs={n_epochs}")
        results = train_model(learning_rate, batch_size, n_epochs)
        print(f"Final metrics: {results['final']}")
        return

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"lr{learning_rate}_bs{batch_size}") as run:
        # --- Log hyperparameters ---
        mlflow.log_params({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
            "model_architecture": "llama3-8b-lora",
            "optimizer": "adamw",
        })

        # --- Log tags (searchable metadata) ---
        mlflow.set_tags({
            "team": "nlp-platform",
            "use_case": "qa_finetuning",
            "git_commit": os.environ.get("GIT_SHA", "unknown"),
            "data_version": "v2024-11-snapshot",
        })

        # --- Train and log per-step metrics ---
        results = train_model(learning_rate, batch_size, n_epochs)
        for step_metrics in results["history"]:
            mlflow.log_metrics(
                {
                    "train_loss": step_metrics["train_loss"],
                    "val_loss": step_metrics["val_loss"],
                    "accuracy": step_metrics["accuracy"],
                },
                step=step_metrics["epoch"],
            )

        # --- Log final summary metrics ---
        final = results["final"]
        mlflow.log_metric("final_accuracy", final["accuracy"])
        mlflow.log_metric("final_val_loss", final["val_loss"])

        # --- Log artifacts ---
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save model config as artifact
            config_path = os.path.join(tmpdir, "model_config.json")
            with open(config_path, "w") as f:
                json.dump({
                    "architecture": "llama3-8b-lora",
                    "lora_rank": 16,
                    "lora_alpha": 32,
                }, f, indent=2)
            mlflow.log_artifact(config_path, artifact_path="config")

            # Save eval summary
            eval_path = os.path.join(tmpdir, "eval_summary.json")
            with open(eval_path, "w") as f:
                json.dump(final, f, indent=2)
            mlflow.log_artifact(eval_path, artifact_path="eval")

        print(f"Run ID: {run.info.run_id}")
        print(f"Final accuracy: {final['accuracy']:.4f}")
        return run.info.run_id


if __name__ == "__main__":
    run_id = run_experiment(
        experiment_name="demo-finetune",
        learning_rate=2e-4,
        batch_size=32,
        n_epochs=5,
    )
```

---

### 2. DVC Pipeline YAML Generator

```python
"""
DVC pipeline YAML generator.
Generates a dvc.yaml file for a standard ML pipeline:
  raw_data -> preprocess -> train -> evaluate -> register

Run: python generate_dvc_pipeline.py
Output: dvc.yaml (commit this to your repo)

DVC commands after generating:
  dvc repro          # run the full pipeline
  dvc dag            # visualize the DAG
  dvc push           # push data/models to remote
"""

import textwrap
from pathlib import Path


PIPELINE_CONFIG = {
    "stages": {
        "preprocess": {
            "cmd": "python src/preprocess.py --input data/raw --output data/processed",
            "deps": ["src/preprocess.py", "data/raw", "configs/preprocess.yaml"],
            "outs": ["data/processed"],
            "params": ["configs/preprocess.yaml:"],
        },
        "train": {
            "cmd": "python src/train.py --data data/processed --output models/candidate",
            "deps": [
                "src/train.py",
                "data/processed",
                "configs/train.yaml",
            ],
            "outs": ["models/candidate"],
            "params": ["configs/train.yaml:"],
            "metrics": [{"metrics/train_metrics.json": {"cache": False}}],
        },
        "evaluate": {
            "cmd": "python src/evaluate.py --model models/candidate --data data/processed/test --output metrics/eval_metrics.json",
            "deps": [
                "src/evaluate.py",
                "models/candidate",
                "data/processed/test",
            ],
            "metrics": [{"metrics/eval_metrics.json": {"cache": False}}],
            "plots": [{"plots/confusion_matrix.csv": {"cache": False}}],
        },
        "register": {
            "cmd": "python src/register_model.py --model models/candidate --metrics metrics/eval_metrics.json",
            "deps": [
                "src/register_model.py",
                "models/candidate",
                "metrics/eval_metrics.json",
            ],
            "always_changed": True,  # always re-run registration
        },
    }
}


def _format_list(items: list, indent: int = 6) -> str:
    """Format a YAML list with given indentation."""
    pad = " " * indent
    return "\n".join(f"{pad}- {item}" for item in items)


def _format_metric_list(items: list, indent: int = 6) -> str:
    """Format metrics/plots list (items may be dicts)."""
    lines = []
    pad = " " * indent
    for item in items:
        if isinstance(item, dict):
            for k, v in item.items():
                lines.append(f"{pad}- {k}:")
                for vk, vv in v.items():
                    lines.append(f"{pad}    {vk}: {str(vv).lower()}")
        else:
            lines.append(f"{pad}- {item}")
    return "\n".join(lines)


def generate_dvc_yaml(config: dict) -> str:
    """Generate dvc.yaml content from config dict."""
    lines = ["stages:"]
    for stage_name, stage in config["stages"].items():
        lines.append(f"  {stage_name}:")
        lines.append(f"    cmd: {stage['cmd']}")

        if "deps" in stage:
            lines.append("    deps:")
            lines.append(_format_list(stage["deps"]))

        if "params" in stage:
            lines.append("    params:")
            lines.append(_format_list(stage["params"]))

        if "outs" in stage:
            lines.append("    outs:")
            lines.append(_format_list(stage["outs"]))

        if "metrics" in stage:
            lines.append("    metrics:")
            lines.append(_format_metric_list(stage["metrics"]))

        if "plots" in stage:
            lines.append("    plots:")
            lines.append(_format_metric_list(stage["plots"]))

        if stage.get("always_changed"):
            lines.append("    always_changed: true")

        lines.append("")  # blank line between stages

    return "\n".join(lines)


def main():
    yaml_content = generate_dvc_yaml(PIPELINE_CONFIG)
    output_path = Path("dvc.yaml")
    output_path.write_text(yaml_content)
    print(f"Generated {output_path}")
    print("\n--- Preview ---\n")
    print(yaml_content)

    # Also generate .dvcignore
    dvcignore_content = textwrap.dedent("""\
        # DVC automatically ignores these
        .git
        .env
        __pycache__
        *.pyc
        .ipynb_checkpoints
    """)
    Path(".dvcignore").write_text(dvcignore_content)
    print("Generated .dvcignore")


if __name__ == "__main__":
    main()
```

---

### 3. GitHub Actions Eval Gate Script

```python
"""
eval_gate.py -- CI eval gate for model regression detection.

Usage (in GitHub Actions):
  python eval_gate.py \\
    --candidate metrics/eval_metrics.json \\
    --baseline metrics/baseline_metrics.json \\
    --threshold 0.02

Exit code 0 = pass (deploy allowed)
Exit code 1 = fail (regression detected, deploy blocked)

GitHub Actions step:
  - name: Eval Gate
    run: python eval_gate.py --candidate metrics/eval.json --baseline metrics/baseline.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any


METRICS_TO_CHECK = {
    "accuracy":          {"direction": "higher_is_better", "threshold": 0.02},
    "f1":                {"direction": "higher_is_better", "threshold": 0.02},
    "pass_rate":         {"direction": "higher_is_better", "threshold": 0.02},
    "hallucination_rate":{"direction": "lower_is_better",  "threshold": 0.05},
    "val_loss":          {"direction": "lower_is_better",  "threshold": 0.05},
    "bleu":              {"direction": "higher_is_better", "threshold": 0.02},
}


def load_metrics(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    with open(p) as f:
        return json.load(f)


def check_regression(
    candidate: float,
    baseline: float,
    direction: str,
    threshold: float,
) -> tuple[bool, float]:
    """
    Returns (passed, relative_change).
    passed=True if no regression beyond threshold.
    """
    if baseline == 0:
        return candidate >= 0, float("inf")

    relative_change = (candidate - baseline) / abs(baseline)

    if direction == "higher_is_better":
        passed = relative_change >= -threshold
    else:
        passed = relative_change <= threshold

    return passed, relative_change


def run_eval_gate(
    candidate_path: str,
    baseline_path: str,
    threshold_override: float | None = None,
) -> int:
    """Run eval gate. Returns exit code (0=pass, 1=fail)."""
    try:
        candidate = load_metrics(candidate_path)
        baseline = load_metrics(baseline_path)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    failures = []
    results = []

    for metric_name, config in METRICS_TO_CHECK.items():
        if metric_name not in candidate:
            print(f"  SKIP  {metric_name:30s} (not in candidate metrics)")
            continue
        if metric_name not in baseline:
            print(f"  SKIP  {metric_name:30s} (not in baseline metrics)")
            continue

        threshold = threshold_override if threshold_override is not None else config["threshold"]
        cand_val = candidate[metric_name]
        base_val = baseline[metric_name]

        passed, rel_change = check_regression(
            cand_val, base_val, config["direction"], threshold
        )

        pct_str = f"{rel_change * 100:+.2f}%"
        status = "PASS" if passed else "FAIL"
        results.append((status, metric_name, base_val, cand_val, pct_str))

        if not passed:
            failures.append(metric_name)

    # Print results table
    print("\n" + "=" * 70)
    print("EVAL GATE RESULTS")
    print("=" * 70)
    print(f"{'STATUS':<6}  {'METRIC':<25}  {'BASELINE':>10}  {'CANDIDATE':>10}  {'CHANGE':>8}")
    print("-" * 70)
    for status, name, base, cand, pct in results:
        marker = " <-- REGRESSION" if status == "FAIL" else ""
        print(f"{status:<6}  {name:<25}  {base:>10.4f}  {cand:>10.4f}  {pct:>8}{marker}")
    print("=" * 70)

    if failures:
        print(f"\nFAILED: Regressions detected in {len(failures)} metric(s): {', '.join(failures)}")
        print("Deploy BLOCKED.")
        return 1
    else:
        print(f"\nPASSED: All {len(results)} metrics within acceptable range.")
        print("Deploy ALLOWED.")
        return 0


def main():
    parser = argparse.ArgumentParser(description="MLOps eval gate for model regression detection")
    parser.add_argument("--candidate", required=True, help="Path to candidate model metrics JSON")
    parser.add_argument("--baseline", required=True, help="Path to baseline model metrics JSON")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override regression threshold (relative, e.g. 0.02 = 2%%)")
    args = parser.parse_args()

    exit_code = run_eval_gate(args.candidate, args.baseline, args.threshold)
    sys.exit(exit_code)


# Demo when run without args
if __name__ == "__main__":
    if len(sys.argv) == 1:
        import tempfile, os, json
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline = {"accuracy": 0.88, "f1": 0.85, "hallucination_rate": 0.04, "pass_rate": 0.91}
            candidate_good = {"accuracy": 0.89, "f1": 0.86, "hallucination_rate": 0.035, "pass_rate": 0.92}
            candidate_bad  = {"accuracy": 0.85, "f1": 0.83, "hallucination_rate": 0.07,  "pass_rate": 0.88}

            bpath  = os.path.join(tmpdir, "baseline.json")
            gpath  = os.path.join(tmpdir, "good.json")
            bpath2 = os.path.join(tmpdir, "bad.json")

            for p, d in [(bpath, baseline), (gpath, candidate_good), (bpath2, candidate_bad)]:
                with open(p, "w") as f: json.dump(d, f)

            print("=== DEMO: GOOD CANDIDATE ===")
            run_eval_gate(gpath, bpath)

            print("\n=== DEMO: BAD CANDIDATE ===")
            run_eval_gate(bpath2, bpath)
    else:
        main()
```

---

### 4. Canary Traffic Controller

```python
"""
canary_controller.py -- A simple canary rollout traffic controller.

Manages traffic splitting between production and canary models,
with automatic rollback on SLO breach and gradual ramp schedule.

Usage:
  from canary_controller import CanaryController
  controller = CanaryController(target_canary_fraction=0.10)
  model_to_use = controller.route_request(request_id="req_123")
"""

import hashlib
import time
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ModelVersion(Enum):
    PRODUCTION = "production"
    CANARY = "canary"


@dataclass
class SLOConfig:
    max_error_rate: float = 0.05           # 5% error rate
    max_p99_latency_ms: float = 2000.0     # 2s p99 latency
    min_sample_size: int = 100             # minimum requests before evaluating
    evaluation_window_seconds: float = 300.0  # 5-minute window


@dataclass
class RequestMetrics:
    model_version: ModelVersion
    latency_ms: float
    is_error: bool
    timestamp: float = field(default_factory=time.time)


class CanaryController:
    """
    Controls traffic splitting between production and canary models.

    Routing is deterministic per request_id (consistent hashing),
    so the same user/session always goes to the same model version
    during a given rollout phase.
    """

    RAMP_SCHEDULE = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]

    def __init__(
        self,
        target_canary_fraction: float = 0.05,
        slo_config: Optional[SLOConfig] = None,
    ):
        self.canary_fraction = target_canary_fraction
        self.slo = slo_config or SLOConfig()
        self._metrics: list[RequestMetrics] = []
        self._rolled_back = False
        self._ramp_index = 0
        self._phase_start = time.time()
        # Advance to the correct ramp position
        while (
            self._ramp_index < len(self.RAMP_SCHEDULE) - 1
            and self.RAMP_SCHEDULE[self._ramp_index] < target_canary_fraction
        ):
            self._ramp_index += 1

    def route_request(self, request_id: str) -> ModelVersion:
        """
        Deterministically route a request based on its ID.
        Returns ModelVersion.CANARY or ModelVersion.PRODUCTION.
        """
        if self._rolled_back:
            return ModelVersion.PRODUCTION

        # Consistent hash: same request_id always gets same result
        hash_val = int(hashlib.md5(request_id.encode()).hexdigest(), 16)
        bucket = (hash_val % 10000) / 10000.0  # [0, 1)
        if bucket < self.canary_fraction:
            return ModelVersion.CANARY
        return ModelVersion.PRODUCTION

    def record_result(
        self,
        model_version: ModelVersion,
        latency_ms: float,
        is_error: bool,
    ) -> None:
        """Record the outcome of a request for SLO monitoring."""
        self._metrics.append(RequestMetrics(
            model_version=model_version,
            latency_ms=latency_ms,
            is_error=is_error,
        ))
        cutoff = time.time() - self.slo.evaluation_window_seconds
        self._metrics = [m for m in self._metrics if m.timestamp >= cutoff]
        self._evaluate_slos()

    def _evaluate_slos(self) -> None:
        """Check canary SLOs and trigger rollback if breached."""
        if self._rolled_back:
            return

        canary_metrics = [m for m in self._metrics if m.model_version == ModelVersion.CANARY]
        if len(canary_metrics) < self.slo.min_sample_size:
            return

        # Error rate SLO
        error_rate = sum(1 for m in canary_metrics if m.is_error) / len(canary_metrics)
        if error_rate > self.slo.max_error_rate:
            self._trigger_rollback(
                f"Error rate {error_rate:.2%} exceeds SLO {self.slo.max_error_rate:.2%}"
            )
            return

        # p99 latency SLO
        latencies = sorted(m.latency_ms for m in canary_metrics)
        p99_idx = max(0, int(len(latencies) * 0.99) - 1)
        p99_latency = latencies[p99_idx]
        if p99_latency > self.slo.max_p99_latency_ms:
            self._trigger_rollback(
                f"p99 latency {p99_latency:.0f}ms exceeds SLO {self.slo.max_p99_latency_ms:.0f}ms"
            )

    def _trigger_rollback(self, reason: str) -> None:
        """Immediately rollback all traffic to production."""
        self._rolled_back = True
        self.canary_fraction = 0.0
        print(f"[ROLLBACK] Canary rolled back. Reason: {reason}")

    def try_advance_ramp(self) -> bool:
        """
        Attempt to advance to the next ramp stage.
        Returns True if advanced, False otherwise.
        """
        if self._rolled_back:
            print("[RAMP] Cannot advance: rolled back.")
            return False
        if self._ramp_index >= len(self.RAMP_SCHEDULE) - 1:
            print("[RAMP] Already at 100% canary.")
            return False

        canary_metrics = [m for m in self._metrics if m.model_version == ModelVersion.CANARY]
        if len(canary_metrics) < self.slo.min_sample_size:
            print(f"[RAMP] Waiting for {self.slo.min_sample_size} samples (have {len(canary_metrics)})")
            return False

        self._ramp_index += 1
        self.canary_fraction = self.RAMP_SCHEDULE[self._ramp_index]
        self._phase_start = time.time()
        print(f"[RAMP] Advanced to {self.canary_fraction:.0%} canary traffic")
        return True

    def status(self) -> dict:
        """Return current controller status."""
        canary_m = [m for m in self._metrics if m.model_version == ModelVersion.CANARY]
        prod_m = [m for m in self._metrics if m.model_version == ModelVersion.PRODUCTION]

        def summarize(metrics):
            if not metrics:
                return {"count": 0, "error_rate": None, "p99_ms": None}
            errors = sum(1 for m in metrics if m.is_error)
            lats = sorted(m.latency_ms for m in metrics)
            p99 = lats[max(0, int(len(lats) * 0.99) - 1)]
            return {"count": len(metrics), "error_rate": errors / len(metrics), "p99_ms": p99}

        return {
            "canary_fraction": self.canary_fraction,
            "rolled_back": self._rolled_back,
            "canary_metrics": summarize(canary_m),
            "production_metrics": summarize(prod_m),
        }


if __name__ == "__main__":
    import json

    controller = CanaryController(target_canary_fraction=0.10)
    print(f"Initial canary fraction: {controller.canary_fraction:.0%}")

    rng = random.Random(42)
    for i in range(300):
        req_id = f"req_{i:05d}"
        version = controller.route_request(req_id)
        if version == ModelVersion.CANARY:
            is_error = rng.random() < 0.08  # 8% > 5% SLO -> will trigger rollback
            latency = abs(rng.gauss(150, 30))
        else:
            is_error = rng.random() < 0.01
            latency = abs(rng.gauss(120, 20))
        controller.record_result(version, latency, is_error)

    print("\nFinal status:")
    print(json.dumps(controller.status(), indent=2))
```

---

### 5. Error Budget Calculator

```python
"""
error_budget.py -- Error budget calculator and burn rate monitor.

Computes error budget consumption and burn rate for an SLO,
then recommends action based on burn rate thresholds (Google SRE model).

Usage:
  python error_budget.py
"""

from dataclasses import dataclass
from typing import NamedTuple


@dataclass
class SLOSpec:
    name: str
    target: float           # e.g. 0.999 for 99.9%
    period_days: int = 30   # rolling window


class BurnRateStatus(NamedTuple):
    burn_rate: float
    budget_consumed_pct: float
    budget_remaining_minutes: float
    action: str
    severity: str


def compute_error_budget(
    slo: SLOSpec,
    actual_error_rate: float,
) -> BurnRateStatus:
    """
    Compute error budget consumption and determine action.

    Args:
        slo: SLO specification.
        actual_error_rate: Observed error rate in the current window (0-1).

    Returns:
        BurnRateStatus with current burn rate and recommended action.
    """
    period_minutes = slo.period_days * 24 * 60
    allowed_error_rate = 1.0 - slo.target
    budget_minutes = allowed_error_rate * period_minutes

    if allowed_error_rate == 0:
        raise ValueError("SLO target of 100% implies zero error budget.")

    burn_rate = actual_error_rate / allowed_error_rate
    budget_consumed_pct = min(burn_rate * 100, 100.0)
    budget_remaining_minutes = max(budget_minutes * (1 - burn_rate), 0)

    # Action thresholds from Google SRE workbook
    if burn_rate >= 14.4:
        action = "PAGE IMMEDIATELY -- exhausts 30-day budget in < 1h"
        severity = "CRITICAL"
    elif burn_rate >= 6.0:
        action = "PAGE -- exhausts budget in < 5h at current rate"
        severity = "HIGH"
    elif burn_rate >= 3.0:
        action = "TICKET -- exhausts budget in < 10h at current rate"
        severity = "MEDIUM"
    elif burn_rate >= 1.0:
        action = "WATCH -- budget burning faster than sustainable"
        severity = "LOW"
    else:
        action = "OK -- within budget"
        severity = "NONE"

    return BurnRateStatus(
        burn_rate=burn_rate,
        budget_consumed_pct=budget_consumed_pct,
        budget_remaining_minutes=budget_remaining_minutes,
        action=action,
        severity=severity,
    )


def print_budget_report(slo: SLOSpec, actual_error_rate: float) -> None:
    status = compute_error_budget(slo, actual_error_rate)
    allowed_rate = 1.0 - slo.target
    budget_min = allowed_rate * slo.period_days * 24 * 60

    print(f"\n{'='*60}")
    print(f"  SLO Report: {slo.name}")
    print(f"{'='*60}")
    print(f"  SLO target:           {slo.target:.4%}")
    print(f"  Allowed error rate:   {allowed_rate:.4%}")
    print(f"  Error budget:         {budget_min:.1f} minutes / {slo.period_days} days")
    print(f"  Actual error rate:    {actual_error_rate:.4%}")
    print(f"  Burn rate:            {status.burn_rate:.2f}x")
    print(f"  Budget remaining:     {status.budget_remaining_minutes:.1f} min")
    print(f"  Severity:             {status.severity}")
    print(f"  Action:               {status.action}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    slos = [
        SLOSpec("API Availability",   target=0.999,  period_days=30),
        SLOSpec("LLM Quality Score",  target=0.95,   period_days=7),
        SLOSpec("p99 Latency < 2s",   target=0.99,   period_days=30),
    ]

    scenarios = [
        ("Normal operation",        [0.0002, 0.02, 0.004]),
        ("Elevated errors",         [0.005,  0.08, 0.015]),
        ("Major incident underway", [0.015,  0.20, 0.060]),
    ]

    for scenario_name, error_rates in scenarios:
        print(f"\n{'#'*60}")
        print(f"  SCENARIO: {scenario_name}")
        print(f"{'#'*60}")
        for slo, rate in zip(slos, error_rates):
            print_budget_report(slo, rate)
```

---

### 6. Welch's t-Test Eval Regression Detector

```python
"""
welch_ttest.py -- Welch's t-test for detecting eval metric regressions.

Compares per-example metric scores between two model versions using
Welch's t-test (does not assume equal variances).

Produces a p-value and a pass/fail decision for CI integration.

Usage:
  python welch_ttest.py
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import Sequence


@dataclass
class TTestResult:
    t_statistic: float
    degrees_of_freedom: float
    p_value: float
    mean_1: float
    mean_2: float
    n_1: int
    n_2: int
    significant: bool
    regression: bool  # True if model_2 is significantly WORSE than model_1


def welch_t_statistic(
    scores_1: np.ndarray,
    scores_2: np.ndarray,
) -> tuple[float, float]:
    """
    Compute Welch's t-statistic and degrees of freedom.

    Args:
        scores_1: Per-example metric scores for model 1 (baseline).
        scores_2: Per-example metric scores for model 2 (candidate).

    Returns:
        (t_statistic, degrees_of_freedom)
    """
    n1, n2 = len(scores_1), len(scores_2)
    m1, m2 = np.mean(scores_1), np.mean(scores_2)
    s1_sq = np.var(scores_1, ddof=1)  # unbiased sample variance
    s2_sq = np.var(scores_2, ddof=1)

    se_sq = s1_sq / n1 + s2_sq / n2
    if se_sq == 0:
        return 0.0, float(n1 + n2 - 2)

    t = (m1 - m2) / math.sqrt(se_sq)

    # Welch-Satterthwaite degrees of freedom
    numerator = se_sq ** 2
    denominator = (s1_sq / n1) ** 2 / (n1 - 1) + (s2_sq / n2) ** 2 / (n2 - 1)
    df = numerator / denominator if denominator > 0 else float(n1 + n2 - 2)

    return t, df


def t_distribution_cdf_approx(t: float, df: float) -> float:
    """
    Approximate CDF of t-distribution.
    Uses scipy if available, otherwise normal approximation for large df.
    """
    try:
        from scipy.stats import t as t_dist
        return float(t_dist.cdf(t, df))
    except ImportError:
        # Normal approximation (accurate for df > 30)
        z = t * (1 - 1 / (4 * df)) / math.sqrt(1 + t ** 2 / (2 * df))
        return 0.5 * math.erfc(-z / math.sqrt(2))


def run_welch_test(
    scores_baseline: Sequence[float],
    scores_candidate: Sequence[float],
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> TTestResult:
    """
    Run Welch's t-test comparing baseline vs candidate model scores.

    Args:
        scores_baseline: Per-example metric scores for the current production model.
        scores_candidate: Per-example metric scores for the candidate model.
        alpha: Significance level (default 0.05).
        higher_is_better: True for accuracy/F1/BLEU; False for loss/perplexity.

    Returns:
        TTestResult with all statistics and pass/fail decision.
    """
    s1 = np.array(scores_baseline, dtype=float)
    s2 = np.array(scores_candidate, dtype=float)

    t_stat, df = welch_t_statistic(s1, s2)

    # Two-tailed p-value
    cdf_val = t_distribution_cdf_approx(abs(t_stat), df)
    p_value = 2 * (1 - cdf_val)

    # One-tailed: is candidate significantly WORSE?
    if higher_is_better:
        # t = (baseline - candidate) / SE; positive t means candidate is worse
        p_one_tail = 1 - t_distribution_cdf_approx(t_stat, df)
    else:
        # lower_is_better: negative t means candidate is worse
        p_one_tail = t_distribution_cdf_approx(t_stat, df)

    regression = p_one_tail < alpha

    return TTestResult(
        t_statistic=t_stat,
        degrees_of_freedom=df,
        p_value=p_value,
        mean_1=float(np.mean(s1)),
        mean_2=float(np.mean(s2)),
        n_1=len(s1),
        n_2=len(s2),
        significant=(p_value < alpha),
        regression=regression,
    )


def print_test_report(result: TTestResult, metric_name: str = "metric") -> None:
    delta = result.mean_2 - result.mean_1
    pct_change = (delta / result.mean_1 * 100) if result.mean_1 != 0 else float("inf")
    print(f"\n  {'='*55}")
    print(f"  Welch's t-test: {metric_name}")
    print(f"  {'='*55}")
    print(f"  Baseline mean:      {result.mean_1:.4f}  (n={result.n_1})")
    print(f"  Candidate mean:     {result.mean_2:.4f}  (n={result.n_2})")
    print(f"  Delta:              {delta:+.4f} ({pct_change:+.2f}%)")
    print(f"  t-statistic:        {result.t_statistic:.4f}")
    print(f"  Degrees of freedom: {result.degrees_of_freedom:.1f}")
    print(f"  p-value (2-tail):   {result.p_value:.4f}")
    print(f"  Significant:        {result.significant}")
    print(f"  Regression:         {result.regression}")
    verdict = "BLOCK DEPLOY" if result.regression else "ALLOW DEPLOY"
    print(f"  Verdict:            {verdict}")
    print(f"  {'='*55}\n")


if __name__ == "__main__":
    rng = np.random.default_rng(seed=42)

    print("=== Scenario 1: No significant difference ===")
    baseline = rng.normal(loc=0.88, scale=0.10, size=500)
    candidate_ok = rng.normal(loc=0.89, scale=0.10, size=500)
    result = run_welch_test(baseline, candidate_ok, higher_is_better=True)
    print_test_report(result, "accuracy")

    print("=== Scenario 2: Significant regression ===")
    candidate_bad = rng.normal(loc=0.83, scale=0.10, size=500)
    result = run_welch_test(baseline, candidate_bad, higher_is_better=True)
    print_test_report(result, "accuracy")

    print("=== Scenario 3: Small eval set (underpowered) ===")
    baseline_small = rng.normal(loc=0.88, scale=0.10, size=50)
    candidate_small = rng.normal(loc=0.84, scale=0.10, size=50)
    result = run_welch_test(baseline_small, candidate_small, higher_is_better=True)
    print_test_report(result, "accuracy (n=50)")
    print("  Note: Small n means regression may not be detected despite real difference.")
```

---

## Diagrams

### MLOps CI/CD Pipeline

![MLOps CI/CD Pipeline](../../assets/part7-mlops-cicd-pipeline.svg)

*The pipeline flows from code commit through data validation, model training, eval gate, registry promotion, and canary deployment with automated rollback.*

### Canary Deployment Flow

![Canary Deployment](../../assets/part7-canary-deployment.svg)

*Traffic is gradually shifted from production to canary. SLO monitors trigger automatic rollback if error rate or latency exceeds thresholds.*

---

## Best Practices & How to Improve

### 1. Version Everything That Affects Model Behavior

Treat your model as a function of code, data, and hyperparameters. All three must be versioned and linked together. A training run should produce a single artifact — the model — that is traceable to an exact commit, data snapshot, and config hash. If you cannot reproduce a result from three months ago, you are not doing MLOps.

### 2. Define Your Eval Before You Start Training

Write the evaluation suite before writing training code. The eval is your specification. Starting with training and bolting on evaluation later leads to evals that are optimized to pass the model you built rather than measure what you care about.

### 3. Separate Concerns: Training vs. Serving Code

Keep feature engineering code in a single, shared library used by both the training pipeline and the serving API. Training-serving skew (when the feature logic diverges between these two paths) is one of the most common and hardest-to-diagnose production bugs in ML. A feature store formalizes this separation.

### 4. Make Your Eval Gate Fail Loudly

A permissive eval gate is worse than no gate — it provides false confidence. Set meaningful thresholds, monitor them, and audit the gate regularly to ensure it still measures what matters. If every deploy passes the gate automatically, the thresholds are too loose.

### 5. Instrument Prediction Latency at Multiple Percentiles

Always log p50, p95, p99, and p99.9 latency. The mean and p50 will look fine while p99 is destroying user experience. LLM inference has high tail latency due to variable sequence lengths; monitor it aggressively.

### 6. Use Shadow Mode Before Any Real Traffic

For high-stakes model changes (architecture change, new fine-tuning objective), run shadow mode for at least 24–48 hours before routing any real user traffic. Log shadow outputs and run automated quality checks. Only start a canary after shadow mode passes.

### 7. Set Explicit Error Budgets and Honor Them

Compute your error budget at the start of each period and track it weekly. When the budget is under 20%, freeze new model deployments until reliability recovers. This creates accountability for reliability without slowing down development in healthy periods.

### 8. Automate Model Cards

Generate model cards automatically from experiment tracking metadata at registration time. A model card should include: intended use, training data summary, eval metrics, known limitations, and the data version. Human-written model cards go out of date; auto-generated ones stay current.

### 9. Use Staged Promotion with Mandatory Sign-Offs

Enforce a `Staging → Production` promotion workflow that requires at least:

1. Automated eval gate pass.
2. Integration test pass (synthetic traffic).
3. (For high-impact models) Human review of model card and eval results.

Never allow direct promotion from a training run to production without passing through staging.

### 10. Monitor Data Quality Before Model Quality

Data drift or data pipeline failures often cause model quality issues. Put data quality monitors (schema validation, distribution checks, freshness alerts) upstream of model monitors. If data goes bad, alert before retraining on corrupt data.

### 11. Test Your Rollback Procedure Regularly

Rollbacks should be boring and practiced. Run a game day exercise quarterly: deliberately deploy a bad model, trigger the rollback procedure, and verify it completes in under 5 minutes. Rollbacks that require manual intervention at 3am are rollbacks that will be delayed.

### 12. Keep Experiment Count Low and Documented

Avoid running hundreds of undocumented experiments. Before starting an experiment, write a one-paragraph hypothesis and expected outcome in the experiment tracker. After the experiment, record what you learned — including negative results. Negative results are as valuable as positive ones for guiding future work.

### 13. Use Data Contracts Between Pipeline Stages

Define explicit schema contracts (using Pandera, Great Expectations, or Pydantic) between every stage of your ML pipeline. This catches data regressions early and makes the pipeline self-documenting.

### 14. Treat Prompts as Versioned Code (for LLMs)

For LLM-based systems, prompts are part of the model's behavior. Version prompts in Git. Use a prompt registry (W&B Prompts, PromptLayer, LangSmith) to track which prompt version was used for each inference run. Include prompt hash in your experiment tracking.

---

## Common Pitfalls & Debugging

### Pitfall 1: Training-Serving Skew

**Symptom:** Model performs well on held-out eval set but noticeably worse in production. Online metrics diverge from offline metrics over time.

**Root cause:** Feature engineering logic in the training pipeline (batch Spark job) differs from the serving logic (real-time microservice). The model saw different feature values during training vs. serving.

**Fix:** Use a feature store with shared feature definitions. Write one feature computation function and call it from both training and serving code. Add integration tests that compare training-time feature values to serving-time feature values on the same raw inputs.

---

### Pitfall 2: Eval Set Contamination / Data Leakage

**Symptom:** Eval metrics look great during training but the model fails on genuinely unseen data or production traffic.

**Root cause:** Examples from the test/eval set appeared in the training set (or were generated from the same distribution as training data with shared metadata). This is especially common with web-scraped data where the "held-out" set has temporal overlap with training data.

**Fix:** Use strict temporal splits (train on data before date T, eval on data after T). For LLMs, audit for exact-match contamination using n-gram overlap checks between your eval set and training corpus. Red-team with novel prompts not present in the training set.

---

### Pitfall 3: Forgetting to Version the Eval Set Itself

**Symptom:** Metric improvements look great, but comparing across runs from different weeks shows inexplicable variance. You cannot tell if improvements are real or due to eval set changes.

**Root cause:** The eval set was modified between training runs (examples added/removed/corrected) without versioning the change.

**Fix:** Store the eval set in DVC or S3 with a content-addressed hash. Log the eval set hash in every experiment run. Use the same eval set version for all A/B comparisons.

---

### Pitfall 4: Metric Overfitting (Goodhart's Law)

**Symptom:** The automated eval metric improves monotonically across versions, but human evaluators and business metrics start diverging. The metric "feels gamed."

**Root cause:** The team has been optimizing for the proxy metric so aggressively that it has drifted from the true objective. The model learned to exploit the evaluation methodology.

**Fix:** Regularly audit the eval set by having humans rate a random sample of model outputs. Rotate in new eval examples from recent production traffic. Use multiple diverse metrics rather than a single pass rate. Run periodic adversarial evals designed to probe known failure modes.

---

### Pitfall 5: Canary Traffic Too Thin to Detect Regressions

**Symptom:** The canary completes with no detected issues, but after full rollout users report quality problems.

**Root cause:** At 1% canary traffic, a 5% regression in a rare use case may generate zero or one affected requests — statistically invisible.

**Fix:** Calculate the minimum detectable effect size given your canary fraction and traffic volume. If the blast radius budget forces you to use a very small canary fraction, compensate by running the canary longer before advancing. Consider shadow mode to accumulate more data before any real-traffic canary.

---

### Pitfall 6: Pipeline Drift (The "Frozen Lake" Problem)

**Symptom:** ML pipeline that worked six months ago now produces different results without any intentional changes.

**Root cause:** Implicit dependencies changed: a third-party data source updated its schema, a library auto-upgraded with different behavior, training data volume grew past a memory limit.

**Fix:** Pin all library versions in a requirements lock file. Use Docker images with pinned base images. Set up data schema contracts that alert on changes. Monitor pipeline outputs even on static schedules.

---

### Pitfall 7: Ignoring the Tail of the Error Distribution

**Symptom:** Aggregate eval metrics look fine, but specific user segments or input types have dramatically worse quality.

**Root cause:** Eval set is not stratified — it overrepresents the majority distribution and underrepresents edge cases (rare languages, long inputs, specialized domains).

**Fix:** Slice your eval set by key dimensions (input length, user cohort, domain, language) and track per-slice metrics separately. Set SLOs per slice. Rebalance the eval set to include sufficient coverage of tail cases.

---

### Pitfall 8: Deploying Without a Rollback Plan

**Symptom:** A bad model is deployed to 100% of traffic. Quality issues are detected, but rolling back takes hours because the process is manual and poorly documented.

**Root cause:** Rollback was assumed to be simple ("just flip a pointer in the registry") but the actual mechanics involved manual steps, coordination, and unclear ownership.

**Fix:** Document and automate the rollback procedure before every deploy. Ensure the previous production model artifact is still in the registry and not archived. Test the rollback path quarterly. Add a `rollback_to` field in your deployment config so a single command can restore the previous state.

---

## 2026 State of the Art

### LLMOps Platforms

The tooling landscape for LLM-specific operations matured significantly in 2024–2025 and converged on several de facto standards by 2026.

**Weights & Biases (W&B) LLM:**

W&B added first-class LLM support including:

- **W&B Weave**: a lightweight tracing library for LLM chains and agents. Every LLM call, tool invocation, and retrieval step is logged as a span with inputs, outputs, latency, and cost.
- **W&B Prompts**: prompt versioning with a registry, A/B comparison, and automatic binding to experiment runs.
- **W&B Evaluations**: structured eval harnesses where each example's judge score, rationale, and metadata are stored in W&B Tables for interactive exploration.
- **W&B Launch**: job scheduling that integrates with HuggingFace, SageMaker, and Kubernetes.

**Comet ML:**

Comet offers a full LLMOps stack with strong enterprise features:

- **Comet LLM**: dedicated prompt logging and chain tracing.
- Model registry with governance features: approval workflows, RBAC, audit logs.
- Strong integration with Vertex AI and AWS SageMaker Pipelines.
- Comet Opik: open-source eval framework for LLM quality.

**LangSmith (LangChain):**

LangSmith became the dominant tracing/eval tool for teams building with LangChain and LangGraph:

- Thread-level tracing: every step in an agent's reasoning chain is captured.
- Annotation queues: human reviewers can label production runs.
- Dataset management: create eval datasets from production traces.
- CI integration: `pytest`-compatible eval runner for eval gates.

**Langfuse:**

Open-source (and managed cloud) LLM observability platform:

- Self-hostable on Kubernetes with PostgreSQL + ClickHouse backends.
- OpenTelemetry-compatible instrumentation.
- Prompt management with version history.
- Cost tracking per model provider.
- Strong community adoption for teams that want data sovereignty.

### Eval-Driven Development

The "eval-first" development methodology became standard practice for LLM product teams in 2025–2026:

1. **Define evals before writing prompts.** The eval set is the specification.
2. **Run evals on every change.** Prompt changes, model version updates, and RAG configuration changes all go through the eval gate.
3. **Use LLM-as-judge for scalable evaluation.** A frontier model grades candidate outputs against a rubric, producing per-example scores that can be aggregated and tracked over time.
4. **Track eval regressions in CI.** The PR is blocked if any eval metric regresses.
5. **Audit the evaluator.** Periodically correlate LLM-judge scores with human labels to verify the judge has not drifted from human preferences.

### Prompt Versioning

Prompts are now treated as first-class versioned artifacts:

- Stored in Git with semantic versioning (MAJOR.MINOR.PATCH).
- Each prompt version has a unique hash that is logged alongside every inference run.
- A/B tests compare prompt versions as rigorously as model versions.
- Prompt registries (W&B Prompts, PromptLayer) store prompts with metadata: author, date, associated eval results, and deployment status.

### Model Cards and Transparency

Automated model card generation became an industry norm:

- Model cards are generated at training time from experiment tracking metadata.
- Required fields: intended use, training data summary, known limitations, fairness eval results, safety eval results, eval metrics, and who approved the deployment.
- Some organizations now require model cards to be reviewed by a governance committee before production promotion.

### Automated Retraining and Continuous Training

The concept of "set and forget" batch retraining has given way to more sophisticated continuous training strategies:

- **Trigger-based retraining**: automatically start a retraining run when PSI > 0.25 on a key feature or when the eval metric drops below a threshold.
- **Continual fine-tuning**: for LLMs, incrementally fine-tune on recent human feedback (RLHF signals, thumbs up/down) rather than retraining from scratch.
- **Reservoir sampling**: maintain a training buffer of recent examples with importance weighting to prevent catastrophic forgetting.

### Multi-Model Evaluation Frameworks

Evaluation frameworks in 2026 are multi-model by default:

- **LMSYS Chatbot Arena** methodology internalized: pairwise comparisons rather than absolute scores.
- **MT-Bench / MMLU / LiveBench**: standardized benchmarks used for cross-version comparison.
- **Domain-specific evals**: teams build and maintain task-specific evals (medical QA, code generation, financial analysis) that are more predictive of production quality than general benchmarks.
- **Behavioral evals**: beyond accuracy, evals now measure calibration, consistency, instruction following, and safety simultaneously.

---

## Hands-On Exercise

### Build a Minimal MLOps Pipeline

**Goal:** Implement a minimal but functional MLOps pipeline that covers experiment tracking, eval gating, and canary rollout for a text classification model.

**Prerequisites:**

```bash
pip install mlflow scikit-learn numpy pandas
# Optional for full experience:
pip install dvc great-expectations
```

**Exercise structure:**

```
mlops-exercise/
├── data/
│   ├── train.csv
│   └── eval.csv
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── eval_gate.py        # (from the Code section above)
│   └── canary_controller.py # (from the Code section above)
├── metrics/
│   ├── baseline_metrics.json
│   └── eval_metrics.json
├── dvc.yaml               # (generated by DVC pipeline generator above)
└── .github/
    └── workflows/
        └── ml-ci.yml
```

**Step 1: Generate synthetic training data**

```python
# scripts/generate_data.py
import csv, random, pathlib

pathlib.Path("data").mkdir(exist_ok=True)
rng = random.Random(42)

def make_example(label: int) -> dict:
    words = ["good", "great", "excellent"] if label == 1 else ["bad", "poor", "terrible"]
    text = " ".join(rng.choice(words) for _ in range(rng.randint(3, 8)))
    return {"text": text, "label": label}

for split, n in [("train", 1000), ("eval", 200)]:
    with open(f"data/{split}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        for _ in range(n):
            writer.writerow(make_example(rng.randint(0, 1)))

print("Generated data/train.csv and data/eval.csv")
```

**Step 2: Write the training script with MLflow**

```python
# src/train.py
import csv, json, pathlib, sys

GOOD_WORDS = {"good", "great", "excellent", "wonderful", "fantastic"}
BAD_WORDS  = {"bad", "poor", "terrible", "awful", "horrible"}

def predict_proba(text: str) -> float:
    """Simple word-count classifier."""
    words = text.lower().split()
    score = sum(1 for w in words if w in GOOD_WORDS)
    score -= sum(1 for w in words if w in BAD_WORDS)
    return 1 / (1 + 2 ** (-score))  # sigmoid

def load_csv(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))

def evaluate(data_path: str, threshold: float = 0.5) -> dict:
    rows = load_csv(data_path)
    correct = sum(
        1 for r in rows
        if (predict_proba(r["text"]) >= threshold) == (int(r["label"]) == 1)
    )
    return {
        "accuracy": correct / len(rows),
        "n_examples": len(rows),
        "threshold": threshold,
    }

if __name__ == "__main__":
    metrics = evaluate("data/eval.csv")
    pathlib.Path("metrics").mkdir(exist_ok=True)
    with open("metrics/eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Eval metrics: {metrics}")
```

**Step 3: Create baseline metrics and run the eval gate**

```bash
# Run training to generate candidate metrics
python src/train.py

# Create a baseline (first time: copy current metrics as baseline)
cp metrics/eval_metrics.json metrics/baseline_metrics.json

# Run eval gate
python src/eval_gate.py \
  --candidate metrics/eval_metrics.json \
  --baseline metrics/baseline_metrics.json
```

**Step 4: Write the GitHub Actions CI workflow**

```yaml
# .github/workflows/ml-ci.yml
name: ML CI Pipeline

on:
  pull_request:
    branches: [main]
  push:
    branches: [main]

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: pip install numpy

      - name: Generate synthetic data
        run: python scripts/generate_data.py

      - name: Train and evaluate model
        run: python src/train.py

      - name: Download baseline metrics
        run: |
          # In a real pipeline, download from S3 or MLflow registry:
          # aws s3 cp s3://your-bucket/baselines/eval_metrics.json metrics/baseline_metrics.json
          # For this exercise, use the committed baseline:
          cp metrics/baseline_metrics.json metrics/baseline_current.json

      - name: Run eval gate
        run: |
          python src/eval_gate.py \
            --candidate metrics/eval_metrics.json \
            --baseline metrics/baseline_current.json \
            --threshold 0.03

      - name: Upload metrics artifact
        uses: actions/upload-artifact@v4
        with:
          name: eval-metrics-${{ github.sha }}
          path: metrics/
```

**Step 5: Simulate a canary rollout**

```python
# scripts/simulate_canary.py
"""Run 1000 simulated requests through the canary controller."""
import sys, random, json
sys.path.insert(0, "src")
from canary_controller import CanaryController, ModelVersion, SLOConfig

slo = SLOConfig(max_error_rate=0.05, max_p99_latency_ms=500, min_sample_size=50)
controller = CanaryController(target_canary_fraction=0.10, slo_config=slo)

rng = random.Random(123)
for i in range(1000):
    req_id = f"user_{i % 100}_req_{i}"
    version = controller.route_request(req_id)
    if version == ModelVersion.CANARY:
        is_error = rng.random() < 0.03
        latency = abs(rng.gauss(180, 40))
    else:
        is_error = rng.random() < 0.01
        latency = abs(rng.gauss(100, 20))
    controller.record_result(version, latency, is_error)

print(json.dumps(controller.status(), indent=2))
print("\nCanary passed SLOs -- ready to advance ramp.")
controller.try_advance_ramp()
print(f"New canary fraction: {controller.canary_fraction:.0%}")
```

**Completion checklist:**

- [ ] Experiment logged to MLflow (or printed to console with all params/metrics).
- [ ] Eval gate script returns exit code 0 on a good model, exit code 1 on a degraded model.
- [ ] GitHub Actions workflow defined (can be tested locally with `act`).
- [ ] Canary controller routes ~10% of traffic to canary, logs per-version metrics.
- [ ] Rollback triggers automatically when you increase the simulated canary error rate above 5%.

**Extension challenges:**

1. Add Welch's t-test to the eval gate — only block if the regression is statistically significant.
2. Add a DVC pipeline that tracks the `data/train.csv -> metrics/eval_metrics.json` dependency chain.
3. Add PSI monitoring: compare the distribution of prediction scores between two model versions.
4. Wire up a simple Slack or Teams notification when the eval gate blocks a deploy.

---

## Further Reading

1. **Google SRE Workbook, Chapter 5: Alerting on SLOs** — https://sre.google/workbook/alerting-on-slos/
   The definitive reference for error budgets, burn rates, and multi-window alerting. Required reading for anyone setting SLOs on ML systems.

2. **Sculley et al. (2015), "Hidden Technical Debt in Machine Learning Systems"** — https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
   The seminal paper that identified entanglement, pipeline jungles, and other ML-specific forms of technical debt. Still extremely relevant.

3. **Google MLOps Whitepaper: Practitioners Guide to MLOps** — https://cloud.google.com/blog/products/ai-machine-learning/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
   Defines the MLOps maturity level framework (0-3). The original source for the definitions in this section.

4. **Huyen, Chip (2022), "Designing Machine Learning Systems"** — O'Reilly
   Comprehensive book covering feature engineering, data pipelines, model monitoring, and the full MLOps lifecycle. Chapter 9 (Continual Learning) and Chapter 8 (Data Distribution Shifts) are especially relevant.

5. **DVC Documentation: Get Started with Data Versioning** — https://dvc.org/doc/start/data-management
   Official tutorial covering DVC's core workflow: adding data, creating pipelines, running experiments.

6. **MLflow Documentation: MLflow Tracking** — https://mlflow.org/docs/latest/tracking.html
   Reference documentation for MLflow experiment tracking, including autologging, artifact logging, and the model registry.

7. **Breck et al. (2017), "The ML Test Score: A Rubric for ML Production Readiness"** — https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/46555.pdf
   Provides a scoring rubric across four axes (features and data, model development, ML infrastructure, monitoring) to assess ML system readiness. Practical checklist.

8. **Shankar et al. (2022), "Operationalizing Machine Learning: An Interview Study"** — https://arxiv.org/abs/2209.09125
   Empirical study of MLOps practices at 18 organizations, identifying common patterns and anti-patterns in production ML workflows.

9. **Kleppmann, Martin (2017), "Designing Data-Intensive Applications"** — O'Reilly
   Though not ML-specific, Chapter 11 (Stream Processing) and Chapter 12 (The Future of Data Systems) provide the data engineering foundations underlying feature stores and streaming ML pipelines.

10. **W&B Blog: A Guide to MLOps Tools and Frameworks** — https://wandb.ai/site/mlops
    Maintained collection of articles on experiment tracking, model monitoring, and LLMOps practices with practical code examples.

---

## Related Topics

### Within Part 7

| Topic | File | Relevance |
|---|---|---|
| Observability & Monitoring | [§7.3 Observability & Monitoring](03-observability-monitoring.md) | Monitoring foundations: tracing, drift detection, and LLM-as-judge evaluation that complement MLOps. |
| Productionizing Pipelines | [§7.7 Productionizing Pipelines](07-productionizing-pipelines.md) | End-to-end pipeline architecture: async queues, canary/blue-green details, guardrails, and SLO design. |
| Deployment Patterns | [§7.2 Deployment Patterns](02-deployment-patterns.md) | API vs. self-host decision, the cost/latency/control triangle -- decision context for model registry promotions. |
| Cost Optimization | [§7.8 Cost Optimization](08-cost-optimization.md) | Cost accounting per model version -- integrates with error budget math and deployment decisions. |
| LLM Gateways & Rate Limiting | [§7.6 LLM Gateways, Proxies & Rate Limiting](06-llm-gateways-proxies-rate-limiting.md) | Canary traffic splitting at the gateway layer; routing rules that implement MLOps deployment strategies. |
| Distributed Training | [§7.5 Distributed Training](05-distributed-training.md) | Large-scale training infrastructure that feeds into the model registry. |

### Cross-Part Links

| Topic | File | Relevance |
|---|---|---|
| Foundations: Optimization | [§1 Foundations](../part-1-foundations/README.md) | Gradient descent, Adam, and loss functions -- the math underlying training runs that MLOps orchestrates. |
| Fine-Tuning & Alignment | [§5 Training & Alignment](../part-5-training-alignment/README.md) | LoRA, RLHF, DPO -- the fine-tuning techniques whose runs go through the MLOps pipeline. |
| Applied LLM Engineering | [§6 Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) | Prompt engineering, RAG, structured outputs -- the application layer whose quality is measured by MLOps evals. |
| Safety & Frontier | [§8 Safety & Frontier](../part-8-safety-frontier/README.md) | Safety evaluations (jailbreaks, OWASP LLM Top 10) that belong in the eval gate of a production MLOps pipeline. |
| Classical ML | [§2 Classical ML](../part-2-classical-ml/README.md) | Bias-variance tradeoff, cross-validation, ROC/PR curves -- evaluation concepts that underpin MLOps eval gate metrics. |

---

*§7.4 MLOps Fundamentals -- Part of the AI Engineer Course, Part 7: Production, Deployment & LLMOps*
