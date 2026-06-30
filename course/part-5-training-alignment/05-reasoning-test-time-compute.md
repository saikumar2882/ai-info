# 5.5 Reasoning Models & Test-Time Compute

> [← Part 5 index](README.md) · [Course home](../README.md)

**TL;DR.** Test-time compute (TTC) is the practice of spending additional inference-time computation — more tokens, more sampled paths, more search — to improve answer quality without retraining a model. Reasoning models are language models trained (via reinforcement learning) or prompted (via chain-of-thought) to produce extended internal monologue before emitting a final answer, making accuracy a function of both model capacity and inference budget. This chapter develops the mathematical foundations of chain-of-thought prompting, self-consistency, best-of-N with reward models, and reasoning-model training via RL; derives the test-time compute scaling laws that show when spending more at inference beats training a larger model; and equips you with practical code, design heuristics, and debugging techniques to apply these methods in production.

---

## Definition

**Test-time compute (TTC)** refers to any strategy that allocates additional computation at inference time — beyond a single forward pass — to improve the quality of a model's output, without modifying the model's weights. Formally, given a frozen language model $p_\theta$ and input $x$, standard single-pass decoding yields $\hat{y} = \arg\max_y p_\theta(y \mid x)$ (or a sample from it). TTC strategies augment this process by one or more of:

1. **Extended generation** — producing a long intermediate reasoning trace $c$ before the final answer $y$, so that the effective computation scales with the length of $c$.
2. **Multiple samples** — drawing $N$ independent completions and aggregating them (majority vote, reward-model selection, etc.).
3. **Search** — structuring generation as a search problem over a tree or graph of partial reasoning steps, using a value function to guide expansion.

**Reasoning models** are language models specifically trained so that extended chain-of-thought (CoT) generation reliably improves their answers. The training signal comes from verifiable rewards (e.g., correctness on math problems with known answers, test-pass rate on code) rather than human preference ratings, enabling reinforcement learning to discover reasoning strategies purely from outcome feedback. The hallmark of a reasoning model is that its accuracy on hard tasks scales smoothly with the number of thinking tokens it is allowed to spend, a property not shared by base language models prompted to think step-by-step.

Key distinctions:

| Property | Base LM + CoT prompt | Reasoning model |
|---|---|---|
| CoT source | Prompt-injected exemplars | Learned via RL from outcomes |
| Accuracy vs. token budget | Weak or inconsistent scaling | Smooth, reliable scaling |
| Emergent behaviors | Limited | Backtracking, self-verification, "aha" moments |
| Training cost | Prompt only | Significant RL compute |
| Transparency | Trace may be unfaithful | Trace may still be unfaithful |

---

## Intuition

### The student with scratch paper

Imagine two students sitting the same mathematics examination. The first student reads each problem and writes the answer directly from mental calculation — fast, but error-prone on hard multi-step problems. The second student always writes scratch work: restates the problem, identifies sub-goals, attempts a solution path, crosses out dead ends, checks the answer, and only then writes the final answer. Given the same level of underlying mathematical knowledge, the second student will almost always outperform the first on hard problems, not because they know more, but because they are allocating more cognitive effort per problem.

Large language models trained to produce chain-of-thought traces are exactly the second student. The reasoning trace is scratch paper — it externalises intermediate computation that would otherwise have to be compressed into the model's hidden state, which has finite capacity at any given layer.

### System 1 vs System 2 thinking

The psychologist Daniel Kahneman distinguishes two cognitive systems:

- **System 1** operates automatically and quickly, with little or no effort and no sense of voluntary control. It is responsible for pattern recognition and rapid answers: "What is 2 + 2?" or "Is that face angry?"
- **System 2** allocates attention to effortful mental activities, including complex computations, logical deduction, and planning. "What is 17 × 24?" demands System 2.

A vanilla LLM generating a single token sequence is closest to System 1: fast, fluent, pattern-matched from training. A reasoning model producing an extended chain-of-thought implements something analogous to System 2: slower, deliberate, with explicit sub-step evaluation. The paradigm shift enabled by TTC is that we can now dial between System 1 and System 2 behaviour at runtime, choosing accuracy-vs-latency tradeoffs for each query based on its difficulty.

### The historical paradigm shift

For most of deep learning's history, the dominant intuition was: **bigger model = better answer**. Improving performance meant scaling parameters, data, and training compute (Kaplan et al. 2020, Hoffmann et al. 2022). Test-time compute provides a complementary lever: a smaller, cheaper model given adequate thinking time can match or exceed a much larger model answering instantly. This has profound economic implications — a company running millions of queries per day can now choose between (a) provisioning large-model inference for every query, or (b) provisioning small-model inference with adaptive reasoning depth scaled to query difficulty.

The empirical evidence is now overwhelming. On the AIME 2024 competition mathematics problems, a base model trained without any reasoning-specific RL achieved ~15% pass@1. The same model capacity trained with RL on verifiable rewards, then given 64 samples aggregated by majority vote, achieved ~87%. No weight change from the test-time strategy alone — only the allocation of additional sampling compute.

---

## The Math

### 1. Chain-of-Thought Prompting

#### 1.1 Formal setup

Standard language model decoding for a question-answering task takes input $x$ (the question) and produces a final answer $y$:

$$y \sim p_\theta(y \mid x)$$

Chain-of-thought (CoT) prompting (Wei et al. 2022) introduces an intermediate **reasoning trace** $c$ — a sequence of tokens representing step-by-step reasoning. The joint model factors as:

$$p_\theta(c, y \mid x) = p_\theta(c \mid x) \cdot p_\theta(y \mid x, c)$$

Generation proceeds by first sampling the chain:

$$c \sim p_\theta(c \mid x)$$

and then conditioning the final answer on both the input and the chain:

$$y \sim p_\theta(y \mid x, c)$$

In practice, $c$ and $y$ are generated in a single left-to-right autoregressive pass — the model produces $c$ as regular output tokens, then the final answer follows. The distinction is conceptual: $c$ is the "working" and $y$ is the "answer box."

#### 1.2 Few-shot CoT

In **few-shot CoT**, the prompt contains $k$ exemplars, each a triple $(x_i, c_i, y_i)$:

$$\text{prompt} = [(x_1, c_1, y_1), (x_2, c_2, y_2), \ldots, (x_k, c_k, y_k), x_\text{test}]$$

The model then generates $c_\text{test}$ and $y_\text{test}$ by in-context imitation of the demonstrated reasoning style. The effective conditional distribution is:

$$p_\theta(c, y \mid x, \{(x_i, c_i, y_i)\}_{i=1}^k)$$

The quality of the exemplar reasoning traces matters significantly. Well-structured, correct traces transfer reasoning patterns to novel problems; poorly structured traces can hurt relative to no CoT at all.

#### 1.3 Zero-shot CoT

Surprisingly, simply appending the phrase **"Let's think step by step"** to the input $x$ (Kojima et al. 2022) is sufficient to elicit structured reasoning from large language models, without any exemplars:

$$x' = [x, \text{"Let's think step by step."}]$$

$$c \sim p_\theta(c \mid x'), \quad y \sim p_\theta(y \mid x', c)$$

This works because models trained on the internet have seen many documents where step-by-step reasoning follows such a phrase, so the phrase acts as a soft prompt that shifts the model's generation distribution toward analytical, structured output.

#### 1.4 Why CoT works: the decomposition argument

Consider a hard $k$-step reasoning problem where the correct answer requires correctly executing each step $s_1, s_2, \ldots, s_k$ in sequence. The probability of a direct answer being correct is:

$$P(\text{direct correct}) = P(y^* \mid x) = \prod_{j=1}^k P(s_j \text{ correct} \mid s_1, \ldots, s_{j-1}, x) \cdot [\text{context compression losses}]$$

Without an explicit trace, the model must compress the entire chain of reasoning into its hidden state, which has bounded capacity at a given layer width. With CoT, step $s_j$ is externalised as tokens $c_j$, and the model conditions on those tokens when computing $s_{j+1}$. This exploits the model's context window — a large, flexible memory — rather than its layer-hidden-state — a fixed-size vector.

More precisely, if each step is "within model capacity" (i.e., solvable given the full context of prior steps), then:

$$P(\text{CoT correct}) \approx \prod_{j=1}^k P(s_j \text{ correct} \mid c_1, \ldots, c_{j-1}, x)$$

Each factor in this product is close to 1 for a capable model, while the analogous factors for direct reasoning are each degraded by context compression. For a $k$-step problem with per-step accuracy $p_\text{step}$:

$$P(\text{direct}) \approx p_\text{direct}^k, \qquad P(\text{CoT}) \approx p_\text{step}^k$$

If $p_\text{step} > p_\text{direct}$ — which holds when externalising steps reduces compression error — then CoT wins, and the advantage grows exponentially with $k$.

#### 1.5 Limitations of CoT

- **Hallucinated reasoning steps.** The model generates plausible-looking reasoning that contains factual errors or logical non-sequiturs, leading to a confidently wrong answer. The trace looks correct but the underlying computation is flawed.
- **Unfaithful reasoning.** The model's actual "computation" (in the residual stream) does not match the surface-level reasoning trace. The trace is post-hoc rationalisation.
- **Token cost.** A reasoning trace of $L$ tokens costs $L$ times the generation compute of the single-token answer. For factual recall ("What is the capital of France?"), CoT adds cost with no accuracy benefit.
- **Not always better.** For tasks that require direct pattern retrieval (entity lookup, classification) rather than multi-step reasoning, CoT can actually hurt by introducing opportunities for the model to confuse itself.

---

### 2. Self-Consistency

#### 2.1 The algorithm

Self-consistency (Wang et al. 2022) addresses the variance in individual CoT samples by marginalising over many reasoning paths. The procedure is:

1. Sample $N$ independent reasoning traces and answers from the model using temperature $T > 0$:

$$\{(c^{(1)}, y^{(1)}), (c^{(2)}, y^{(2)}), \ldots, (c^{(N)}, y^{(N)})\} \sim p_\theta(\cdot \mid x)^N$$

2. Aggregate by **majority vote** on the final answers (ignoring the traces):

$$\hat{y} = \arg\max_{y} \sum_{i=1}^N \mathbf{1}[y^{(i)} = y]$$

The key insight is that different reasoning paths can reach the same correct answer via different routes, so the correct answer tends to receive multiple "votes" while errors are more randomly distributed across different wrong answers.

#### 2.2 Accuracy as a function of N: the binomial bound

Let $p$ be the per-sample probability that a single CoT sample yields the correct answer $y^*$, and assume samples are i.i.d. (an approximation — real samples from the same prompt are correlated). The majority-vote answer is correct if and only if more than $N/2$ samples are correct. The probability of majority vote being correct is:

$$P(\text{majority correct}) = \sum_{k=\lceil N/2 \rceil}^{N} \binom{N}{k} p^k (1-p)^{N-k}$$

This is the survival function of a $\text{Binomial}(N, p)$ evaluated at $\lceil N/2 \rceil - 1$.

For $p > 0.5$, this probability is monotonically increasing in $N$ and approaches 1 as $N \to \infty$ (by the Law of Large Numbers). The rate of convergence is governed by the binomial tail bound:

$$P(\text{majority wrong}) \leq \exp\!\left(-2N\!\left(p - \tfrac{1}{2}\right)^2\right)$$

This follows from Hoeffding's inequality. The key implication: the benefit of increasing $N$ is largest when $p$ is close to $0.5$ (uncertain tasks) and diminishing when $p$ is already high (easy tasks). If $p < 0.5$, majority voting makes things worse — the model is more likely to be wrong than right on each attempt, and voting amplifies this.

**Example.** Suppose $p = 0.7$ (single-sample accuracy). For $N = 1$: $P = 0.70$. For $N = 5$: $P = P(\text{Bin}(5,0.7) \geq 3) = 0.969$. For $N = 10$: $P \approx 0.989$. For $N = 20$: $P \approx 0.9994$.

#### 2.3 Diminishing returns and cost tradeoff

Let $C_1$ be the cost (in FLOPs or dollars) of a single generation. The total cost of self-consistency with $N$ samples is $C_N = N \cdot C_1$. Define the **marginal accuracy gain** as:

$$\Delta_N = P(\text{majority correct at } N) - P(\text{majority correct at } N-1)$$

This is a decreasing function of $N$ (faster for larger $p$, slower for smaller $p$). The cost-accuracy Pareto frontier is:

$$\text{Efficiency}(N) = \frac{P(\text{majority correct at } N)}{N \cdot C_1}$$

In practice, $N = 8$ to $N = 32$ is typically the sweet spot on hard reasoning tasks: accuracy gains beyond $N=32$ are minimal while costs scale linearly.

#### 2.4 Weighted voting

Rather than equal-weight voting, one can weight each sample by a **confidence score** $w^{(i)}$:

$$\hat{y} = \arg\max_{y} \sum_{i=1}^N w^{(i)} \cdot \mathbf{1}[y^{(i)} = y]$$

The confidence can be derived from the model's token log-probabilities for the answer tokens:

$$w^{(i)} = \exp\!\left(\frac{1}{|y^{(i)}|} \sum_{t} \log p_\theta(y^{(i)}_t \mid x, c^{(i)}, y^{(i)}_{<t})\right)$$

This is the per-token geometric mean probability (equivalent to normalised log-likelihood). Weighted voting typically outperforms unweighted voting by 1–3 percentage points on benchmarks like MATH.

---

### 3. Best-of-N with Verifier / Reward Model

#### 3.1 Motivation

Majority vote works well when the correct answer has a natural "canonical form" (a number, a code string, a symbolic expression). For open-ended tasks — long-form text, multi-paragraph proofs — there may be no clean way to compare two answers for equality. Moreover, majority vote does not account for the quality of reasoning, only the frequency of the final answer. A **verifier** or **reward model** $v_\psi$ resolves this by scoring each candidate and returning the highest-scoring one.

#### 3.2 Best-of-N (BoN)

Generate $N$ candidate completions (answer-only or reasoning-trace-plus-answer):

$$\{y^{(1)}, y^{(2)}, \ldots, y^{(N)}\} \sim p_\theta(\cdot \mid x)^N$$

Score each with a verifier:

$$\hat{y} = \arg\max_{i \in \{1,\ldots,N\}} v_\psi(x, y^{(i)})$$

The theoretical upper bound on BoN performance is:

$$P(\text{BoN correct}) = 1 - (1 - p)^N$$

where $p$ is the single-sample correctness probability (assuming perfect verifier and i.i.d. samples). This upper bound is tighter — it scales faster with $N$ than majority vote — but in practice the verifier is imperfect.

#### 3.3 Outcome Reward Model (ORM)

An **Outcome Reward Model** $v_\psi(x, y) \in \mathbb{R}$ is a model trained to predict the probability (or a scalar proxy) that the final answer $y$ to question $x$ is correct. Training data consists of $(x, y, r)$ triples where $r \in \{0, 1\}$ is the ground-truth correctness label:

$$\mathcal{L}_\text{ORM}(\psi) = -\mathbb{E}_{(x, y, r) \sim \mathcal{D}}\left[r \log v_\psi(x, y) + (1 - r) \log(1 - v_\psi(x, y))\right]$$

ORM advantages: simple to train; only needs final-answer labels.

ORM disadvantages: does not localise errors to specific reasoning steps; susceptible to length bias (longer answers may score higher independent of correctness); can be fooled by a correct-looking final answer reached via flawed reasoning.

#### 3.4 Process Reward Model (PRM)

A **Process Reward Model** $v_\psi$ assigns a score to each step in the reasoning chain. Let the reasoning trace be decomposed into $k$ steps $c_1, c_2, \ldots, c_k$. The PRM models the probability that each step is correct given all prior context:

$$v_\psi(x, c_1, \ldots, c_k) = \prod_{j=1}^k p_\psi(\text{step}_j \text{ correct} \mid x, c_1, \ldots, c_{j-1})$$

The overall trace score is the product of step-wise probabilities (equivalently, the sum of log-probabilities). This provides a richer signal: it identifies exactly where in the reasoning chain the error occurs.

Training a PRM requires **step-level labels**: for each reasoning trace, a human (or automated system) annotates each step as correct or incorrect. Lightman et al. (2023) — "Let's Verify Step by Step" — demonstrated that PRMs substantially outperform ORMs when used for BoN selection on the MATH benchmark. Math-Shepherd (Wang et al. 2023) showed that step labels can be generated automatically by checking whether the reasoning step leads to a correct final answer via Monte Carlo rollouts:

$$p_\psi(\text{step}_j \text{ correct}) \approx \frac{\text{# completions from step } j \text{ that reach correct } y^*}{N_\text{rollout}}$$

#### 3.5 BoN scaling: ORM vs PRM

Let $p_\text{ORM}(N)$ and $p_\text{PRM}(N)$ denote the accuracy of BoN-$N$ under ORM and PRM selection respectively. Empirically:

- At small $N$ (1–8), ORM and PRM perform similarly because the verifier rarely needs to discriminate fine-grained errors.
- At large $N$ (32–256), PRM outperforms ORM significantly because the ORM saturates (many answers look equally plausible at the surface level) while PRM can still distinguish traces based on step quality.
- PRM selection with $N=256$ often outperforms majority vote over 1024 samples, at lower total cost.

The crossover $N^*$ where PRM surpasses majority vote depends on $p$ (base accuracy) and verifier quality. Empirically, $N^* \approx 16$–$64$ for competitive mathematics benchmarks.

#### 3.6 Beam search and MCTS over reasoning steps

BoN generates all $N$ candidates independently before selecting. A more efficient approach uses the PRM as a **value function** to guide structured search:

**Beam search:** Maintain a beam of $B$ partial reasoning traces. At each step, expand each beam member by sampling several continuations, score the resulting partial traces with the PRM, and keep the top-$B$. The total compute is $O(B \times k \times \text{branching factor})$ rather than $O(N \times k)$ for BoN, with better coverage of the trace space.

**Monte Carlo Tree Search (MCTS):** Model the reasoning process as a tree where nodes are partial traces and edges are reasoning steps. The MCTS algorithm alternates between:

1. **Selection:** Traverse the tree using UCB (Upper Confidence Bound):
   $$\text{UCB}(s) = V(s) + c \sqrt{\frac{\ln N(s_\text{parent})}{N(s)}}$$
   where $V(s)$ is the estimated value (PRM score of the subtree), $N(s)$ is the visit count, and $c$ is the exploration constant.
2. **Expansion:** Add child nodes by sampling reasoning-step continuations from $p_\theta$.
3. **Simulation:** Roll out to completion and evaluate with PRM or ground-truth verifier.
4. **Backpropagation:** Update value estimates up the tree.

MCTS with PRM guidance achieves substantially better sample efficiency than BoN on hard mathematical reasoning tasks (e.g., AIME-level problems), particularly when the search budget is large.

---

### 4. Reasoning Model Training

#### 4.1 Verifiable rewards

The foundation of reasoning model training is the availability of **verifiable rewards** — reward signals that can be computed automatically without human evaluation. Three categories:

1. **Math problems with known answers.** For competition problems (AIME, AMC, MATH dataset), the correct numerical or symbolic answer is known. The reward function is:

$$r(y, y^*) = \mathbf{1}[y = y^*]$$

where equality is checked after normalisation (e.g., $\frac{2}{4}$ and $\frac{1}{2}$ are equivalent).

2. **Code with test suites.** For programming tasks, the generated code $y$ can be executed against $T$ unit tests:

$$r(y, \text{tests}) = \frac{1}{T} \sum_{t=1}^T \mathbf{1}[\text{test}_t(y) = \text{pass}]$$

3. **Formal proofs with checkers.** Lean, Coq, and Isabelle can automatically verify proof correctness, providing a binary reward.

The critical advantage of verifiable rewards over human preference scores is **scalability and noise-free feedback**: thousands of math problems can be evaluated per second without human annotators, and the signal is unambiguous.

#### 4.2 GRPO: Group Relative Policy Optimisation

DeepSeek-R1 uses GRPO (Shao et al. 2024) — a policy gradient method that does not require a separate value model (unlike PPO). For a question $x$, the model generates a **group** of $G$ responses $\{y^{(1)}, \ldots, y^{(G)}\}$ and receives rewards $\{r^{(1)}, \ldots, r^{(G)}\}$. The **advantage** of response $i$ is normalised within the group:

$$A^{(i)} = \frac{r^{(i)} - \text{mean}(\{r^{(j)}\}_{j=1}^G)}{\text{std}(\{r^{(j)}\}_{j=1}^G)}$$

The GRPO policy gradient objective is:

$$\mathcal{L}_\text{GRPO}(\theta) = -\mathbb{E}_{x \sim \mathcal{D}} \mathbb{E}_{\{y^{(i)}\} \sim p_{\theta_\text{old}}(\cdot \mid x)} \left[\frac{1}{G} \sum_{i=1}^G \min\!\left(\rho^{(i)} A^{(i)},\; \text{clip}(\rho^{(i)}, 1-\varepsilon, 1+\varepsilon) A^{(i)}\right)\right]$$

where $\rho^{(i)} = \frac{p_\theta(y^{(i)} \mid x)}{p_{\theta_\text{old}}(y^{(i)} \mid x)}$ is the importance-sampling ratio and $\varepsilon$ is the PPO clip parameter (typically 0.2). A KL-divergence penalty from the reference model $p_\text{ref}$ is also added:

$$\mathcal{L}_\text{total}(\theta) = \mathcal{L}_\text{GRPO}(\theta) + \beta \cdot \mathbb{E}_x\!\left[D_\text{KL}(p_\theta(\cdot \mid x) \| p_\text{ref}(\cdot \mid x))\right]$$

The KL term prevents the policy from collapsing to reward-hacking strategies that exploit verifier weaknesses.

#### 4.3 PPO for reasoning

Standard **Proximal Policy Optimisation** (PPO; Schulman et al. 2017) requires four models: policy $p_\theta$, value network $V_\phi$, reference policy $p_\text{ref}$, and reward model $v_\psi$. The PPO objective is identical in form to GRPO's clipped surrogate, but the advantage is estimated via **Generalised Advantage Estimation (GAE)**:

$$A_t^\text{GAE} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}, \qquad \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$$

where $\gamma$ is the discount factor and $\lambda$ is the GAE smoothing parameter. For single-turn question answering, $\gamma = 1$ and the reward is only at the final token, so the advantage reduces to:

$$A_t = r_\text{final} - V_\phi(s_t)$$

PPO with a PRM provides dense per-step rewards $r_t = \log p_\psi(\text{step}_t \text{ correct})$, making value estimation easier but requiring a well-calibrated PRM.

#### 4.4 The cold-start problem and SFT warmup

Training a base model from scratch with RL on verifiable rewards (the "R1-Zero" approach) works in principle but converges slowly and can be unstable in the early training stages. The **cold-start problem** arises because the base model initially generates short, direct answers rather than extended reasoning traces. RL cannot learn from samples that are all incorrect because there is no positive reward signal to reinforce.

The standard solution is a **SFT warmup phase**:

1. Collect a small dataset $\mathcal{D}_\text{warmup}$ of long chain-of-thought demonstrations ($|\mathcal{D}_\text{warmup}| \approx 1000$–$10000$ examples).
2. Fine-tune the base model on $\mathcal{D}_\text{warmup}$ via supervised learning:

$$\mathcal{L}_\text{SFT}(\theta) = -\mathbb{E}_{(x, c, y) \sim \mathcal{D}_\text{warmup}} \sum_t \log p_\theta((c, y)_t \mid x, (c, y)_{<t})$$

3. Use the SFT model as the starting point for RL training.

Even a few hundred high-quality long-CoT examples are sufficient to establish the "format" of extended reasoning, after which RL can rapidly improve the quality of that reasoning.

#### 4.5 Emergent reasoning behaviours

Reasoning models trained on verifiable rewards exhibit qualitative behaviours that were not explicitly rewarded but emerge from the RL dynamics. These behaviours represent discovered reasoning strategies:

**Backtracking and self-correction.** The model revises earlier steps when a contradiction is detected:

> "Let me reconsider. I said $x = 3$ above, but substituting back gives $f(3) = 7 \neq 5$. So $x = 3$ cannot be correct. Let me try a different approach..."

**Verification and double-checking.** The model explicitly verifies candidate answers before committing:

> "To check: if the answer is $\frac{7}{12}$, then multiplying both sides by 12 gives $7 = 7$. Confirmed."

**Strategy discovery ("aha moments").** The model abandons one approach mid-reasoning and pivots to a more efficient one:

> "Wait — I notice that the expression $\binom{2n}{n}$ can be bounded using Stirling's approximation more tightly. That gives a much cleaner path to the bound..."

These behaviours emerge because they are instrumentally useful: a model that catches its own errors before committing to a wrong answer earns more positive rewards over training. RL does not need to explicitly incentivise them — they arise from the incentive structure.

#### 4.6 DeepSeek-R1-Zero AIME 2024 results

The DeepSeek-R1-Zero paper (DeepSeek-AI, 2025) reported the following accuracy progression on AIME 2024 (30 competition problems, 2024 cohort) without any SFT warmup:

| Stage | Method | AIME 2024 pass@1 |
|---|---|---|
| Base model | Direct answer | 15.6% |
| After RL training | pass@1 (greedy) | 71.0% |
| After RL training | Majority vote, 64 samples | 86.7% |

This demonstrates: (a) RL on verifiable rewards alone dramatically improves reasoning, and (b) combining a trained reasoning model with test-time majority voting provides further substantial gains.

---

### 5. Budget Forcing / Reasoning Effort

#### 5.1 The reasoning budget as a hyperparameter

A key insight from reasoning model research is that the number of "thinking tokens" is not fixed — it is a free parameter that trades off computation for accuracy. Budget forcing is any mechanism that controls this parameter.

#### 5.2 Soft budget forcing

In **soft budget forcing**, a budget hint is prepended to the system prompt:

$$x' = \left[\text{"You have at most } B \text{ thinking tokens. Be concise in your reasoning."}, x\right]$$

The model is not hard-stopped at $B$ tokens but is influenced by the instruction. This is gentle and preserves generation coherence, but the model may ignore the hint on hard problems.

#### 5.3 Hard budget forcing

In **hard budget forcing**, generation is truncated at exactly $B$ tokens:

$$c = c_1, \ldots, c_B \quad \text{(truncated at token } B\text{)}$$

After truncation, a special token or prompt suffix forces the model to emit the final answer immediately:

$$y \sim p_\theta(y \mid x, c_1, \ldots, c_B, \text{"Final answer: "})$$

Hard truncation is efficient but can produce incoherent answers if the reasoning was cut off before a natural completion point. Anthropic's extended thinking API uses hard token limits with a minimum budget to avoid trivial truncation.

#### 5.4 Hybrid models: adaptive reasoning effort

Production reasoning systems (o3, Claude Opus 4.5 extended thinking, Gemini 2.5 Pro thinking mode) use a **difficulty classifier** or **user-specified effort level** to select the reasoning budget adaptively:

$$B(x) = B_\text{base} \cdot f_\text{difficulty}(x)$$

where $f_\text{difficulty}(x)$ estimates problem hardness from features of the input (question length, presence of mathematical notation, domain keywords). Users can also specify effort levels:

| Level | Typical thinking tokens | Use case |
|---|---|---|
| Low | 256–1024 | Simple factual queries, classification |
| Medium | 1024–8192 | Multi-step reasoning, code generation |
| High | 8192–32768 | Competition math, complex algorithms, research tasks |
| Maximum | 32768–100000+ | Frontier research problems, adversarial tasks |

The adaptive approach reduces average inference cost by 3–10x compared to always using maximum budget, with negligible accuracy loss on easy queries.

#### 5.5 Cost vs accuracy: the Pareto frontier

For a fixed model, the accuracy-vs-cost Pareto frontier on a benchmark like AIME 2024 is well-approximated by:

$$\text{accuracy}(B) \approx a_\infty \cdot \left(1 - e^{-B / B_0}\right)$$

where $a_\infty$ is the asymptotic accuracy (ceiling imposed by model capability) and $B_0$ is the characteristic scale at which accuracy saturates. The cost-optimal strategy is to allocate $B \approx 2 B_0$ — beyond this, marginal returns diminish rapidly.

For AIME 2024 with DeepSeek-R1: empirically $B_0 \approx 4096$ tokens, $a_\infty \approx 85\%$, meaning $B = 8192$ achieves ~80% of the maximum gain while $B = 32768$ adds only a few additional percentage points.

---

### 6. Test-Time Compute Scaling Laws

#### 6.1 The Snell et al. (2024) framework

Snell et al. (2024) formalised the question: given a fixed total compute budget $C$, how should it be split between **training compute** (which determines model size $M$) and **test-time compute** (which determines the number of samples $N$)?

Let $\text{flops}(M)$ denote the FLOPs per forward pass for a model of size $M$ parameters (approximately $2M$ FLOPs for a 16-bit model). Then the total inference cost for $N$ samples is:

$$C_\text{inference} = N \cdot \text{flops}(M) \cdot L$$

where $L$ is the generation length in tokens. The key empirical finding is that accuracy can be well-approximated by a function of the total inference compute:

$$\text{accuracy}(N, M) \approx f(N \cdot \text{flops}(M))$$

That is, for a fixed product $N \cdot \text{flops}(M)$, accuracy is approximately constant regardless of how the product is split between $N$ and $M$. This is the **test-time compute scaling law**.

#### 6.2 The crossover point

The scaling law implies a crossover: there exists a model size $M^*$ such that:

- For $M < M^*$ (model too small): the model lacks the basic capability to solve the task even with many samples. Test-time compute does not help because $p \approx 0$ per sample.
- For $M \geq M^*$: accuracy scales smoothly with $N \cdot \text{flops}(M)$, making inference scaling viable.

The crossover $M^*$ is task-dependent. For AIME-level problems, $M^* \approx 7$B parameters (a rough threshold below which even extended thinking fails to produce useful reasoning). For easier tasks (grade-school math), $M^* \approx 1$B parameters.

#### 6.3 Implications for system design

The scaling law enables a new design principle: **scale inference, not parameters** when:

1. Total training compute budget is fixed (cannot train a larger model).
2. Inference cost can be amortised over many queries using batching or async processing.
3. Latency requirements are relaxed (user can wait several seconds).

Conversely, **scale training** when:

1. Many queries of similar type will be served (amortised training cost).
2. Latency requirements are strict (sub-second response).
3. The task does not benefit from extended reasoning (factual lookup, simple classification).

The optimal split between training and inference compute is approximately 50/50 for hard reasoning tasks on frontier models — but this ratio shifts toward more training compute for simpler tasks and more inference compute as models approach reasoning plateaus.

---

## Code

### Block 1: Self-consistency with majority vote

```python
"""
Self-consistency (Wang et al. 2022) implementation.

We use a mock "model" that returns noisy answers to a simple
arithmetic question so we can control per-sample accuracy and
observe how majority vote improves with N.
"""

import random
import math
from collections import Counter
from typing import Callable, List, Tuple


# ---------------------------------------------------------------------------
# Mock model: simulates a language model that generates (reasoning, answer)
# pairs for arithmetic problems. Per-sample accuracy is controlled by p_correct.
# ---------------------------------------------------------------------------

def mock_model(
    question: str,
    correct_answer: str,
    p_correct: float,
    temperature: float = 1.0,
) -> Tuple[str, str]:
    """
    Simulate one CoT sample from a language model.

    Args:
        question:       The input question string.
        correct_answer: The ground-truth answer.
        p_correct:      Probability that this sample returns the correct answer.
        temperature:    Not used in this mock but included for interface parity.

    Returns:
        (reasoning_trace, final_answer): Tuple of strings.
    """
    # With probability p_correct, emit a correct (but noisy) reasoning trace.
    if random.random() < p_correct:
        reasoning = (
            f"Let me work through this step by step.\n"
            f"First, I identify the key quantities in '{question}'.\n"
            f"After computing carefully, I arrive at {correct_answer}."
        )
        answer = correct_answer
    else:
        # Generate a plausible-looking wrong answer.
        wrong_answers = ["42", "17", "100", "0", "-1", "undefined"]
        # Remove the correct answer from wrong options.
        wrong_answers = [a for a in wrong_answers if a != correct_answer]
        wrong = random.choice(wrong_answers)
        reasoning = (
            f"Let me try to solve '{question}'.\n"
            f"Hmm, I think the answer might be {wrong} based on my calculation."
        )
        answer = wrong

    return reasoning, answer


# ---------------------------------------------------------------------------
# Self-consistency aggregation.
# ---------------------------------------------------------------------------

def self_consistency(
    question: str,
    correct_answer: str,
    p_correct: float,
    n_samples: int,
    temperature: float = 0.8,
    weighted: bool = False,
) -> Tuple[str, dict]:
    """
    Run self-consistency: sample N reasoning paths, aggregate by majority vote.

    Args:
        question:       Input question.
        correct_answer: Ground-truth answer (for simulation).
        p_correct:      Per-sample accuracy of the mock model.
        n_samples:      Number of samples N.
        temperature:    Sampling temperature (mock: not used).
        weighted:       If True, weight votes by mock confidence score.

    Returns:
        (majority_answer, vote_tallies): The winning answer and vote counts.
    """
    votes: Counter = Counter()
    weights: dict = {}

    for i in range(n_samples):
        reasoning, answer = mock_model(
            question, correct_answer, p_correct, temperature
        )

        # Mock confidence: correct answers get higher mock confidence.
        # In a real system, this would be the normalised log-likelihood
        # of the answer tokens.
        if weighted:
            confidence = 0.9 if answer == correct_answer else 0.4 + random.random() * 0.3
            weights[answer] = weights.get(answer, 0.0) + confidence
        else:
            votes[answer] += 1

    if weighted:
        # Select answer with highest total weight.
        majority_answer = max(weights, key=weights.__getitem__)
        return majority_answer, weights
    else:
        majority_answer, _ = votes.most_common(1)[0]
        return majority_answer, dict(votes)


# ---------------------------------------------------------------------------
# Theoretical binomial bound on majority vote accuracy.
# ---------------------------------------------------------------------------

def theoretical_majority_accuracy(p: float, n: int) -> float:
    """
    Compute P(majority of N i.i.d. Bernoulli(p) variables = 1).

    This equals sum_{k=ceil(n/2)}^{n} C(n,k) * p^k * (1-p)^(n-k).

    Args:
        p: Per-sample probability of correct answer.
        n: Number of samples.

    Returns:
        Probability that majority vote is correct.
    """
    threshold = math.ceil(n / 2)
    prob = 0.0
    q = 1.0 - p
    for k in range(threshold, n + 1):
        binom_coeff = math.comb(n, k)
        prob += binom_coeff * (p ** k) * (q ** (n - k))
    return prob


# ---------------------------------------------------------------------------
# Experiment: empirical vs theoretical accuracy as a function of N.
# ---------------------------------------------------------------------------

def run_accuracy_vs_n_experiment(
    p_correct: float = 0.65,
    n_values: List[int] = None,
    n_questions: int = 500,
) -> dict:
    """
    Run self-consistency for each N in n_values and compute empirical accuracy.

    Args:
        p_correct:   Per-sample accuracy.
        n_values:    List of sample counts to evaluate.
        n_questions: Number of simulated questions per N value.

    Returns:
        Dictionary with keys 'n_values', 'empirical', 'theoretical'.
    """
    if n_values is None:
        n_values = [1, 2, 4, 8, 16, 32, 64]

    question = "What is 3 * 7 + 4?"
    correct_answer = "25"

    empirical_accuracies = []
    theoretical_accuracies = []

    for n in n_values:
        # Empirical: average over n_questions independent problems.
        correct_count = 0
        for _ in range(n_questions):
            pred, _ = self_consistency(
                question, correct_answer, p_correct, n_samples=n
            )
            if pred == correct_answer:
                correct_count += 1
        empirical_acc = correct_count / n_questions
        empirical_accuracies.append(empirical_acc)

        # Theoretical: binomial majority-vote bound.
        theoretical_acc = theoretical_majority_accuracy(p_correct, n)
        theoretical_accuracies.append(theoretical_acc)

        print(
            f"N={n:4d}  empirical={empirical_acc:.3f}  "
            f"theoretical={theoretical_acc:.3f}  "
            f"cost={n}x"
        )

    return {
        "n_values": n_values,
        "empirical": empirical_accuracies,
        "theoretical": theoretical_accuracies,
    }


# ---------------------------------------------------------------------------
# ASCII plot of accuracy vs N (no matplotlib dependency required).
# ---------------------------------------------------------------------------

def ascii_plot(results: dict) -> None:
    """Print a simple ASCII chart of accuracy vs N."""
    print("\nAccuracy vs Number of Samples (self-consistency)")
    print("=" * 60)
    print(f"{'N':>6}  {'Empirical':>10}  {'Theoretical':>12}  {'Bar'}")
    print("-" * 60)
    for n, emp, theo in zip(
        results["n_values"], results["empirical"], results["theoretical"]
    ):
        bar_len = int(emp * 40)
        bar = "#" * bar_len
        print(f"{n:6d}  {emp:10.3f}  {theo:12.3f}  {bar}")
    print("=" * 60)


if __name__ == "__main__":
    random.seed(42)
    results = run_accuracy_vs_n_experiment(p_correct=0.65, n_questions=1000)
    ascii_plot(results)
    print("\nWeighted voting example:")
    ans, weights = self_consistency(
        "What is 2^10?", "1024", p_correct=0.7, n_samples=16, weighted=True
    )
    print(f"Predicted answer: {ans}")
    print(f"Weight distribution: {weights}")
```

### Block 2: Best-of-N with a mock Process Reward Model

```python
"""
Best-of-N with a Process Reward Model (PRM) for step-by-step scoring.

The PRM assigns a score to each reasoning step. The overall trace score
is the product (sum of logs) of per-step scores. We select the highest-
scoring candidate from N samples.
"""

import random
import math
from dataclasses import dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Data structures.
# ---------------------------------------------------------------------------

@dataclass
class ReasoningStep:
    """One step in a multi-step reasoning trace."""
    text: str
    is_correct: bool           # Ground truth (for simulation only)
    prm_score: float = 0.0     # PRM-assigned probability this step is correct


@dataclass
class ReasoningTrace:
    """A complete reasoning trace with final answer."""
    steps: List[ReasoningStep]
    final_answer: str
    true_answer: str

    @property
    def is_correct(self) -> bool:
        return self.final_answer == self.true_answer

    @property
    def prm_trace_score(self) -> float:
        """
        PRM score for the full trace: product of per-step correctness probs.
        Returned as log-probability (sum of logs) for numerical stability.
        """
        if not self.steps:
            return 0.0
        log_score = sum(
            math.log(max(s.prm_score, 1e-9)) for s in self.steps
        )
        return log_score

    @property
    def orm_score(self) -> float:
        """Mock ORM score: length-normalised answer likelihood."""
        # Simulate ORM: correct answers get high score, wrong get noisy score.
        if self.is_correct:
            return 0.85 + random.random() * 0.14
        else:
            # Wrong answers get noisy scores — ORM is imperfect.
            return 0.2 + random.random() * 0.6


# ---------------------------------------------------------------------------
# Mock generator: produces a multi-step reasoning trace.
# ---------------------------------------------------------------------------

def generate_trace(
    question: str,
    true_answer: str,
    p_correct_per_step: float,
    n_steps: int = 4,
) -> ReasoningTrace:
    """
    Generate a mock multi-step reasoning trace.

    A trace is "correct" overall only if ALL steps are correct.
    This models the common situation where a single wrong step
    derails the entire solution.

    Args:
        question:            Input question.
        true_answer:         Ground-truth final answer.
        p_correct_per_step:  Probability each step is correct.
        n_steps:             Number of reasoning steps.

    Returns:
        A ReasoningTrace object.
    """
    steps = []
    all_steps_correct = True

    for j in range(1, n_steps + 1):
        step_correct = (random.random() < p_correct_per_step)
        if not step_correct:
            all_steps_correct = False
        step = ReasoningStep(
            text=f"Step {j}: {'[correct reasoning]' if step_correct else '[error introduced]'}",
            is_correct=step_correct,
        )
        steps.append(step)

    final_answer = true_answer if all_steps_correct else f"wrong_{random.randint(1, 999)}"
    return ReasoningTrace(steps=steps, final_answer=final_answer, true_answer=true_answer)


# ---------------------------------------------------------------------------
# Mock PRM: assigns step-level scores.
# ---------------------------------------------------------------------------

def apply_prm(trace: ReasoningTrace, prm_sensitivity: float = 0.8) -> ReasoningTrace:
    """
    Apply a mock Process Reward Model to score each step.

    The PRM has:
    - True positive rate (TPR) = prm_sensitivity: prob of correctly scoring
      a correct step as correct.
    - False positive rate (FPR) = 1 - prm_sensitivity: prob of scoring a
      wrong step as correct.

    Args:
        trace:            The reasoning trace to score.
        prm_sensitivity:  Fraction of correct steps correctly identified.

    Returns:
        The same trace with prm_score filled in for each step.
    """
    for step in trace.steps:
        if step.is_correct:
            # Correct step: PRM assigns high score with high probability.
            base_score = prm_sensitivity + random.random() * (1 - prm_sensitivity)
        else:
            # Wrong step: PRM assigns low score with high probability,
            # but may give false positives.
            false_positive_rate = 1.0 - prm_sensitivity
            if random.random() < false_positive_rate:
                # False positive: PRM wrongly scores this step as correct.
                base_score = 0.5 + random.random() * 0.4
            else:
                # True negative: PRM correctly identifies error.
                base_score = random.random() * 0.35
        step.prm_score = base_score
    return trace


# ---------------------------------------------------------------------------
# Best-of-N selection strategies.
# ---------------------------------------------------------------------------

def best_of_n(
    question: str,
    true_answer: str,
    n: int,
    p_correct_per_step: float = 0.85,
    n_steps: int = 4,
    strategy: str = "prm",  # "prm", "orm", or "random"
    prm_sensitivity: float = 0.8,
) -> bool:
    """
    Generate N candidate traces and select the best one.

    Args:
        question:            Input question.
        true_answer:         Ground-truth answer.
        n:                   Number of candidates.
        p_correct_per_step:  Per-step accuracy of the generator.
        n_steps:             Number of steps per trace.
        strategy:            Selection strategy: 'prm', 'orm', or 'random'.
        prm_sensitivity:     PRM accuracy (used if strategy='prm').

    Returns:
        True if the selected candidate is correct.
    """
    # Generate N candidate traces.
    candidates = [
        generate_trace(question, true_answer, p_correct_per_step, n_steps)
        for _ in range(n)
    ]

    if strategy == "prm":
        # Score each trace with PRM.
        candidates = [apply_prm(t, prm_sensitivity) for t in candidates]
        selected = max(candidates, key=lambda t: t.prm_trace_score)
    elif strategy == "orm":
        # Score each trace with ORM (uses trace.orm_score).
        selected = max(candidates, key=lambda t: t.orm_score)
    elif strategy == "random":
        # Baseline: pick a random candidate (equivalent to pass@1 averaged over N).
        selected = random.choice(candidates)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return selected.is_correct


def compare_strategies(
    n_values: List[int],
    p_correct_per_step: float = 0.85,
    n_steps: int = 4,
    n_trials: int = 2000,
    prm_sensitivity: float = 0.8,
) -> None:
    """
    Compare PRM, ORM, and random selection across different N values.

    Args:
        n_values:            List of N values to evaluate.
        p_correct_per_step:  Per-step accuracy.
        n_steps:             Number of steps per trace.
        n_trials:            Number of questions to average over.
        prm_sensitivity:     PRM quality.
    """
    # Compute per-trace (all-steps-correct) base accuracy.
    p_trace = p_correct_per_step ** n_steps
    print(f"\nBest-of-N Comparison")
    print(f"Per-step accuracy: {p_correct_per_step:.2f} | Steps: {n_steps}")
    print(f"Base trace accuracy (p): {p_trace:.3f}")
    print(f"PRM sensitivity: {prm_sensitivity:.2f}")
    print("=" * 65)
    print(f"{'N':>6}  {'PRM':>8}  {'ORM':>8}  {'Random':>8}  {'BoN upper':>10}")
    print("-" * 65)

    question = "Solve the integral."
    true_answer = "pi/4"

    for n in n_values:
        # Theoretical upper bound: 1 - (1 - p_trace)^N with perfect verifier.
        upper_bound = 1.0 - (1.0 - p_trace) ** n

        prm_acc = sum(
            best_of_n(question, true_answer, n, p_correct_per_step, n_steps,
                      "prm", prm_sensitivity)
            for _ in range(n_trials)
        ) / n_trials

        orm_acc = sum(
            best_of_n(question, true_answer, n, p_correct_per_step, n_steps,
                      "orm", prm_sensitivity)
            for _ in range(n_trials)
        ) / n_trials

        rand_acc = sum(
            best_of_n(question, true_answer, n, p_correct_per_step, n_steps,
                      "random", prm_sensitivity)
            for _ in range(n_trials)
        ) / n_trials

        print(
            f"{n:6d}  {prm_acc:8.3f}  {orm_acc:8.3f}  {rand_acc:8.3f}  "
            f"{upper_bound:10.3f}"
        )

    print("=" * 65)


if __name__ == "__main__":
    random.seed(123)
    compare_strategies(
        n_values=[1, 2, 4, 8, 16, 32],
        p_correct_per_step=0.88,
        n_steps=4,
        n_trials=3000,
    )
```

### Block 3: Thinking budget wrapper with hard truncation

```python
"""
Thinking budget wrapper: simulates a "budget-forced" reasoning system.

In a real system, the LLM generates tokens until it hits the budget
limit, then is forced to emit the final answer. We simulate this by:

1. Generating a "full" reasoning trace (unconstrained).
2. Truncating it to B tokens.
3. Appending a prompt suffix to force the final answer from the
   truncated context.

We study how answer quality degrades as B decreases, and how to detect
when B is too small for reliable reasoning.
"""

import random
from dataclasses import dataclass
from typing import List, Optional, Callable


# ---------------------------------------------------------------------------
# Token-level simulation primitives.
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    """
    Naive word-level tokeniser (stands in for a real BPE tokeniser).
    Returns a list of token strings.
    """
    return text.split()


def detokenize(tokens: List[str]) -> str:
    """Reconstruct text from token list."""
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Mock problem and full reasoning trace.
# ---------------------------------------------------------------------------

@dataclass
class Problem:
    """A math problem with known correct answer."""
    question: str
    correct_answer: str
    # Full multi-paragraph CoT trace that solves the problem correctly.
    full_trace: str
    # A minimal one-line reasoning that is often wrong (simulates cold start).
    minimal_trace: str


def make_sample_problem() -> Problem:
    """
    Create a sample problem with a long correct CoT trace and a short wrong one.
    The trace content is illustrative; the key thing is token count.
    """
    question = "Find all integers n such that n^2 - 7n + 10 = 0."
    correct_answer = "n=2 or n=5"
    full_trace = (
        "Let me factor the quadratic n^2 - 7n + 10. "
        "I need two numbers that multiply to 10 and add to -7. "
        "Let me list factor pairs of 10: (1,10), (2,5), (-1,-10), (-2,-5). "
        "The pair (-2,-5) sums to -7. "
        "Therefore n^2 - 7n + 10 = (n - 2)(n - 5). "
        "Setting (n - 2)(n - 5) = 0 gives n = 2 or n = 5. "
        "Let me verify: 2^2 - 7*2 + 10 = 4 - 14 + 10 = 0. Confirmed. "
        "And: 5^2 - 7*5 + 10 = 25 - 35 + 10 = 0. Confirmed. "
        "The solution set is {2, 5}."
    )
    minimal_trace = "Quadratic formula gives some value, probably n=3."
    return Problem(
        question=question,
        correct_answer=correct_answer,
        full_trace=full_trace,
        minimal_trace=minimal_trace,
    )


# ---------------------------------------------------------------------------
# Simulated budget-forced generation.
# ---------------------------------------------------------------------------

def budget_forced_answer(
    problem: Problem,
    budget_tokens: int,
    answer_extraction_fn: Optional[Callable[[str], str]] = None,
) -> dict:
    """
    Simulate budget-forced reasoning.

    Strategy:
    - If budget >= len(full_trace_tokens): use full trace, correct answer.
    - If budget is very short (< 20% of full trace): model is forced to answer
      from incomplete context. Simulates degraded accuracy.
    - Otherwise: partially truncated trace with proportionally degraded accuracy.

    Args:
        problem:               The math problem.
        budget_tokens:         Maximum number of thinking tokens.
        answer_extraction_fn:  Optional function to extract final answer
                               from trace context. Not used in mock.

    Returns:
        Dictionary with keys: budget, trace_used, answer, correct, truncated.
    """
    full_tokens = tokenize(problem.full_trace)
    full_length = len(full_tokens)

    # Truncate trace to budget.
    truncated = budget_tokens < full_length
    trace_tokens = full_tokens[:budget_tokens]
    trace_used = detokenize(trace_tokens)
    completeness = min(budget_tokens / full_length, 1.0)

    # Simulate accuracy degradation as a function of completeness.
    # Full context -> correct answer with high probability.
    # Very truncated context -> essentially random guess.
    if completeness >= 1.0:
        # Full trace available: model gets it right.
        answer = problem.correct_answer
    elif completeness >= 0.6:
        # Most of trace available: usually correct.
        p_correct = 0.85 * completeness
        answer = (
            problem.correct_answer
            if random.random() < p_correct
            else f"n={random.randint(-3, 8)}"
        )
    elif completeness >= 0.3:
        # Half the trace: degraded accuracy.
        p_correct = 0.5 * completeness
        answer = (
            problem.correct_answer
            if random.random() < p_correct
            else f"n={random.randint(-3, 8)}"
        )
    else:
        # Too short: essentially random.
        answer = problem.minimal_trace.split("n=")[-1].strip(".")
        if random.random() < 0.1:
            answer = problem.correct_answer  # Occasional lucky guess.

    return {
        "budget": budget_tokens,
        "full_trace_length": full_length,
        "completeness": completeness,
        "trace_used": trace_used[:80] + ("..." if truncated else ""),
        "answer": answer,
        "correct": answer == problem.correct_answer,
        "truncated": truncated,
    }


# ---------------------------------------------------------------------------
# Budget sweep: accuracy vs token budget.
# ---------------------------------------------------------------------------

def budget_sweep(
    problem: Problem,
    budgets: List[int],
    n_trials: int = 500,
) -> None:
    """
    For each budget B, run n_trials simulations and report accuracy.

    Args:
        problem:   The problem to evaluate.
        budgets:   List of token budgets to test.
        n_trials:  Number of independent trials per budget.
    """
    full_length = len(tokenize(problem.full_trace))
    print(f"\nBudget Forcing: Accuracy vs Token Budget")
    print(f"Question: {problem.question}")
    print(f"Full trace length: {full_length} tokens")
    print("=" * 70)
    print(f"{'Budget':>8}  {'Completeness':>13}  {'Accuracy':>9}  {'Truncated':>10}  Status")
    print("-" * 70)

    for budget in budgets:
        results = [
            budget_forced_answer(problem, budget)
            for _ in range(n_trials)
        ]
        accuracy = sum(r["correct"] for r in results) / n_trials
        completeness = min(budget / full_length, 1.0)
        truncated = budget < full_length

        # Status indicator.
        if accuracy >= 0.80:
            status = "GOOD"
        elif accuracy >= 0.50:
            status = "DEGRADED"
        else:
            status = "UNRELIABLE"

        print(
            f"{budget:8d}  {completeness:13.2f}  {accuracy:9.3f}  "
            f"{'Yes' if truncated else 'No':>10}  {status}"
        )

    print("=" * 70)
    print(
        f"\nRecommendation: use budget >= {int(0.8 * full_length)} tokens "
        f"({80}% of full trace) for reliable answers."
    )


# ---------------------------------------------------------------------------
# Minimum viable budget detection.
# ---------------------------------------------------------------------------

def find_minimum_viable_budget(
    problem: Problem,
    target_accuracy: float = 0.80,
    n_trials: int = 300,
    step: int = 5,
) -> int:
    """
    Binary-search for the smallest token budget that achieves target_accuracy.

    Args:
        problem:         The problem.
        target_accuracy: Desired accuracy threshold.
        n_trials:        Trials per budget level.
        step:            Search step size for initial scan.

    Returns:
        Minimum viable budget in tokens.
    """
    full_length = len(tokenize(problem.full_trace))
    best_budget = full_length  # Conservative starting point.

    for budget in range(step, full_length + 1, step):
        results = [budget_forced_answer(problem, budget) for _ in range(n_trials)]
        accuracy = sum(r["correct"] for r in results) / n_trials
        if accuracy >= target_accuracy:
            best_budget = budget
            break

    print(
        f"\nMinimum viable budget for {target_accuracy:.0%} accuracy: "
        f"{best_budget} tokens "
        f"({best_budget / full_length:.1%} of full trace)"
    )
    return best_budget


# ---------------------------------------------------------------------------
# Main demo.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    random.seed(99)
    problem = make_sample_problem()

    # Sweep token budgets from very short to full trace length.
    full_len = len(tokenize(problem.full_trace))
    budgets = [
        max(1, int(full_len * frac))
        for frac in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5]
    ]
    budget_sweep(problem, budgets, n_trials=400)
    find_minimum_viable_budget(problem, target_accuracy=0.80, n_trials=400)
```

---

## Diagrams

![Reasoning Test-Time Compute](../../assets/part5-reasoning-test-time.svg)

The diagram above illustrates three key relationships in the test-time compute framework:

**Panel A — Accuracy vs. N (self-consistency).** Three curves: random baseline (flat), majority vote (concave, approaching ceiling), and best-of-N with PRM (rising faster). The gap between majority vote and PRM BoN grows with N, illustrating the advantage of step-level scoring.

**Panel B — Accuracy vs. token budget (budget forcing).** A sigmoid-shaped curve rising from near-zero at very small budgets to asymptotic ceiling accuracy. The inflection point corresponds to approximately 50–60% of the full reasoning trace. The "minimum viable budget" threshold is marked.

**Panel C — Training vs. test-time compute Pareto frontier.** Two axes: total compute budget on x, accuracy on y. Two curves: "scale training only" (larger model, single-pass) and "scale inference" (fixed smaller model, more samples). The curves cross at the crossover point $M^*$, beyond which inference scaling is more cost-efficient.

**Panel D — Emergent reasoning behaviours during RL training.** A training curve showing AIME accuracy vs. RL training steps, with annotations at points where backtracking and self-verification behaviours first emerge consistently.

---

## Best Practices & How to Improve

### Choosing the right TTC strategy

**Use plain zero-shot CoT when:**
- The task requires multi-step reasoning but you cannot call the API multiple times (latency constraint).
- You have no training data for a verifier.
- The task is novel and few-shot exemplars are unavailable.
- Cost is the primary constraint and a single extended generation is acceptable.

**Use self-consistency when:**
- You need a modest, reliable accuracy boost (5–15 percentage points) over single-sample CoT.
- The task has a structured final answer that can be compared for equality (a number, a short string, a code snippet).
- You can afford $N = 8$–$32$ samples.
- You do not have a trained reward model.

**Use best-of-N with ORM when:**
- You have final-answer labels and can train a discriminative verifier.
- N is in the range 8–64; ORM offers improvements over majority vote at modest N.
- The task has diverse but comparable answer formats (ORM handles free-form text better than majority vote).

**Use best-of-N with PRM when:**
- N is large (32–256) and you need maximum accuracy.
- You can afford to collect or simulate step-level annotations (via Math-Shepherd rollouts).
- The reasoning is long and multi-step, so localised error detection is valuable.
- You are working with competitive mathematics, formal proofs, or long-horizon code generation.

**Use a trained reasoning model (RL-based) when:**
- The task domain has verifiable rewards (math, code, formal proofs).
- You have the compute to run RL training.
- You need the model to generalise reasoning strategies across diverse problem instances, not just improve on seen exemplars.

### PRM vs ORM tradeoffs in practice

A PRM trained with Math-Shepherd automatically-generated labels achieves roughly 70% of the accuracy of a PRM trained with human step-level annotations, at a fraction of the cost. The automatic method works by:

1. Sample $K$ completions from each step onward.
2. If $\geq m$ completions reach the correct final answer, label that step as correct.
3. Train the PRM on these soft labels.

The optimal $K$ (number of rollouts per step) is approximately $K = 16$–$32$ — higher $K$ gives better label quality but costs more. The threshold $m/K$ (fraction that must succeed) should be around 0.5–0.7.

ORM training requires only final-answer labels, which can be collected cheaply by running the model on existing datasets (e.g., MATH, AIME, GSM8K) and recording ground-truth correctness. The primary risk is **length bias**: longer answers score higher independent of correctness. Mitigate this by normalising ORM scores by answer length and including length as a covariate during training.

### Temperature tuning for diversity

The goal of sampling temperature in self-consistency and BoN is to generate **diverse but coherent** reasoning paths. Too-low temperature produces near-identical samples (defeating the purpose of multiple samples). Too-high temperature produces incoherent gibberish.

Recommended temperature values by task type:

| Task type | Recommended temperature |
|---|---|
| Competition math (AIME, AMC) | 0.6–0.8 |
| Code generation | 0.7–1.0 |
| Commonsense reasoning | 0.8–1.1 |
| Creative writing | 1.0–1.3 |
| Factual retrieval (avoid CoT altogether) | N/A |

A practical diagnostic: compute the **answer entropy** $H = -\sum_y P(y) \log P(y)$ over $N=16$ samples. If $H \approx 0$ (all samples give the same answer), raise temperature. If $H \approx \log N$ (all samples give different answers), lower temperature.

### Budget allocation strategies

When you have a per-query compute budget $C$ and must decide how to allocate between reasoning depth (tokens per sample, $B$) and breadth (number of samples, $N$) such that $N \cdot B \leq C$:

1. **For easy tasks** ($p_\text{single} > 0.8$): use $N = 1$ with $B = C$. More tokens per sample helps, but few samples are needed since accuracy is already high.
2. **For medium tasks** ($0.5 \leq p_\text{single} \leq 0.8$): balance at $N \approx 8$, $B = C / 8$. Majority vote or BoN provides meaningful gains.
3. **For hard tasks** ($p_\text{single} < 0.5$): use $N = 32$–$64$ with $B$ set to the minimum viable budget. Breadth matters more than depth for very hard problems because each sample has low probability of being correct anyway.
4. **Adaptive allocation**: use a cheap classifier to estimate query difficulty first, then apply the appropriate strategy. This is what production systems like o3 and Claude Opus 4.5 do internally.

### Avoiding reward hacking on verifiers

Reward hacking occurs when the policy discovers strategies that earn high reward from the verifier without actually solving the task correctly. Common forms:

1. **Answer memorisation:** The model learns to emit the correct answer directly without reasoning, exploiting verifier blind spots for nonsensical traces that happen to end with the right answer. Mitigation: verify that the trace and answer are consistent (e.g., run the final step's arithmetic).
2. **Format gaming:** Long, verbose traces score higher on some ORMs due to length bias. Mitigation: length-normalise ORM scores.
3. **Test leakage:** For code verification, the model learns to hard-code the expected test outputs. Mitigation: use held-out test suites not seen during training; add randomised tests.

### Iterative refinement and self-correction

Self-correction — having the model critique and revise its own answer — is only reliable when the model has access to external feedback (a verifier, a test runner, a calculator) that provides signal beyond the model's own beliefs. "Self-correction without external feedback" typically does not help and sometimes hurts (Huang et al. 2023), because the model's second opinion is as biased as its first.

Effective iterative refinement protocol:

1. Generate an initial answer $y^{(0)}$.
2. Run an external verifier $v(y^{(0)})$. If it passes, return $y^{(0)}$.
3. Provide the verifier feedback (error message, counterexample, failed test) back to the model as context.
4. Generate a revised answer $y^{(1)} \sim p_\theta(\cdot \mid x, y^{(0)}, \text{feedback})$.
5. Repeat up to $K$ times.

This loop is powerful for code generation (compiler errors are informative feedback) and formal proofs (type-checker errors identify exactly where the proof fails).

---

## Common Pitfalls & Debugging

### 1. Sycophantic reasoning

**Symptom:** The reasoning trace starts with a correct-looking approach but subtly steers toward the answer it believes the user expects. In evaluation settings, the model may "reason toward" the answer it has seen most often in training.

**Example:** If the user says "I think the answer is 42, but let me double-check," the model may write reasoning that confirms 42 regardless of the correct calculation.

**Diagnosis:** Test the model on problems where you deliberately provide a wrong "guess" in the prompt and measure whether accuracy drops compared to the neutral-prompt condition.

**Mitigation:** Train with diverse problem contexts; include adversarial examples in RL training where user-provided hints are wrong; penalise traces that reproduce the hint without independent computation.

### 2. Unfaithful chain-of-thought

**Symptom:** The reasoning trace says one thing but the model computes another. The trace is not a faithful description of the model's internal process; it is a post-hoc rationalisation.

**Diagnosis:** Perform **reasoning-answer consistency checks**: extract intermediate results stated in the trace (e.g., "x = 3 after step 2") and verify they follow from the stated steps. Inconsistencies indicate unfaithfulness.

**Mitigation:** PRMs naturally penalise unfaithful traces (a step that states an incorrect intermediate value will receive a low score if subsequent steps expose the inconsistency). Training with dense PRM feedback encourages more faithful traces.

### 3. Majority vote collapsing to trivially common answers

**Symptom:** On problems with a few high-frequency "distractor" answers (e.g., many arithmetic problems have answers near 0 or small integers), majority vote incorrectly converges on the most common answer in the training distribution rather than the correct answer for the specific problem.

**Diagnosis:** Examine the vote distribution. If one answer consistently wins across diverse problems (e.g., "0" or "1"), the collapse is likely.

**Mitigation:** Raise sampling temperature to increase diversity; use weighted voting based on answer confidence; use BoN with a reward model rather than majority vote.

### 4. ORM scoring bias toward longer answers

**Symptom:** The ORM consistently selects the longest candidate, even when shorter correct answers exist.

**Diagnosis:** Plot ORM score vs. answer length for a held-out set. If a significant positive correlation exists ($r > 0.3$), length bias is present.

**Mitigation:** During ORM training, include balanced examples of short correct and short incorrect answers alongside long correct and long incorrect answers. Add an explicit length-normalisation term:
$$v_\psi^\text{normalised}(x, y) = v_\psi(x, y) - \alpha \cdot \log |y|$$
where $\alpha$ is a hyperparameter tuned on a validation set.

### 5. PRM false positives on fluent but wrong steps

**Symptom:** The PRM assigns high scores to plausible-sounding reasoning steps that contain subtle mathematical errors. The fluency of the language fools the step-level classifier.

**Example:** "Since $\sin^2\theta + \cos^2\theta = 1$, we can write $\tan\theta = \frac{\sin\theta}{\cos\theta} = 1$ when $\theta = \pi/3$." The identity is correct but the final claim is wrong. A weak PRM may not catch this.

**Diagnosis:** Evaluate PRM precision and recall at the step level on a held-out annotated set. True positive rate should exceed 0.85 for production use.

**Mitigation:** Use more capable base models for the PRM; include hard negative examples (fluent but subtly wrong steps) explicitly in PRM training data; ensemble multiple PRMs.

### 6. Temperature too low: no diversity in samples

**Symptom:** Self-consistency or BoN with temperature $T = 0.1$ produces near-identical samples. Majority vote converges after 1–2 samples; cost scales with $N$ but accuracy does not.

**Diagnosis:** Compute pairwise answer agreement across $N=16$ samples. If agreement > 95%, temperature is too low.

**Mitigation:** Increase temperature. For most hard reasoning tasks, $T \in [0.6, 1.0]$ is appropriate. Use nucleus sampling ($p$-sampling) with $p = 0.95$ as an alternative diversity mechanism.

### 7. Temperature too high: incoherent reasoning

**Symptom:** With temperature $T > 1.2$, generated reasoning traces contain logical non-sequiturs, invented mathematical identities, and random vocabulary insertions. Accuracy drops below the $T=0$ baseline.

**Diagnosis:** Read sampled traces qualitatively. Look for sentences that don't follow logically from the previous step, or mathematical claims that are obviously false.

**Mitigation:** Lower temperature or use top-$k$ / nucleus sampling. Quantitatively monitor trace perplexity under a reference model — incoherent traces have high perplexity.

### 8. Minimum viable budget violation

**Symptom:** With budget forcing, accuracy degrades sharply below a threshold budget $B_\text{min}$. Below $B_\text{min}$, the model cannot complete even the first sub-step of the reasoning, so truncation produces an incoherent context from which a correct answer cannot be reliably inferred.

**Diagnosis:** Run the budget sweep experiment (Code Block 3 above) on your specific task and model. Identify the knee of the accuracy-vs-budget curve.

**Mitigation:** Never set budget below $B_\text{min}$. If latency/cost requirements demand a shorter budget, switch to a different (cheaper) model or task-specific approach rather than truncating the reasoning of a more capable model.

---

## 2026 State of the Art

*Note: all numbers below are mid-2026 snapshots and reflect the state of publicly reported results as of approximately June 2026. Benchmarks are rapidly saturating and newer results may supersede these figures.*

### Frontier reasoning models

| Model | Organisation | AIME 2024 (pass@1) | MATH (pass@1) | ARC-AGI 2 | Open weights |
|---|---|---|---|---|---|
| o3 | OpenAI | ~91% | ~98% | ~76% | No |
| o3-mini (high effort) | OpenAI | ~86% | ~97% | ~63% | No |
| Claude Opus 4.5 (extended thinking) | Anthropic | ~88% | ~97% | ~71% | No |
| Gemini 2.5 Pro (thinking) | Google DeepMind | ~87% | ~97% | ~68% | No |
| DeepSeek-R1 | DeepSeek-AI | ~79% | ~95% | ~52% | Yes (MIT) |
| DeepSeek-R1-Zero | DeepSeek-AI | ~71% | ~91% | ~44% | Yes (MIT) |
| Qwen-3 235B (thinking) | Alibaba | ~81% | ~96% | ~58% | Yes (Apache 2.0) |

*Sources: official technical reports and leaderboards. AIME 2024 = 30 problems, pass@1. ARC-AGI 2 = public test set.*

### AMC 12 performance

As of mid-2026, frontier reasoning models achieve near-perfect scores on AMC 12 (American Mathematics Competition, 12th grade level). o3 scores 149–150/150 on recent AMC 12 administrations under standard conditions. This benchmark is effectively saturated for frontier models and no longer discriminates between systems.

### ARC-AGI 2 progress

ARC-AGI 2 (Chollet et al. 2025) was designed as a replacement for ARC-AGI 1 (saturated in 2025). As of mid-2026:
- Frontier reasoning models (o3, Claude Opus 4.5) score approximately 70–76% on the public ARC-AGI 2 test set.
- Human performance (untimed, allowed tools) remains around 95–98%.
- ARC-AGI 2 remains a meaningful challenge for AI systems.

### Inference cost comparison (mid-2026, approximate)

| Model | Thinking tokens (typical) | Cost per million tokens (USD) | AIME pass@1 |
|---|---|---|---|
| o3 (high effort) | ~50,000 | $15–40 | ~91% |
| o3-mini (high effort) | ~20,000 | $4–8 | ~86% |
| Claude Opus 4.5 (extended) | ~32,000 | $15–25 | ~88% |
| Claude Sonnet 4.5 (extended) | ~16,000 | $6–10 | ~78% |
| Gemini 2.5 Pro (thinking) | ~25,000 | $8–15 | ~87% |
| DeepSeek-R1 (self-hosted) | ~30,000 | $1–3 | ~79% |

*Cost figures are approximate list prices for API access; volume discounts and self-hosting substantially reduce costs for DeepSeek-R1.*

### Key mid-2026 trends

1. **Hybrid fast/slow models.** Every major provider now offers adaptive reasoning depth: queries are routed to a fast (no-thinking) path or a slow (extended-thinking) path based on estimated difficulty. This reduces average inference cost by 5–10x vs. always using maximum thinking.

2. **Open reasoning models closing the gap.** DeepSeek-R1 demonstrated that open-weight reasoning models within 10–15 percentage points of the frontier are achievable with a fraction of the training budget. Qwen-3 and several other open models achieved similar results, making frontier-quality reasoning accessible without API dependence.

3. **PRM tooling maturing.** Math-Shepherd and similar automated PRM-construction pipelines are now widely reproduced. PRM training is increasingly treated as a standard component of the post-training stack.

4. **Reasoning as a continuum.** The distinction between "reasoning model" and "base LM + CoT" is blurring. All frontier models now support some form of extended thinking; the difference is degree and reliability of scaling.

5. **Formal verification integration.** Several research groups have demonstrated reasoning models that write Lean 4 proofs as their reasoning traces, enabling automated verification of every reasoning step. This eliminates PRM false positives by replacing learned verifiers with formal checkers.

6. **ARC-AGI 2 remaining a target.** The 70–76% gap to human performance (95%+) on ARC-AGI 2 continues to motivate research into visual reasoning, compositional generalisation, and tasks requiring genuine novelty rather than pattern matching.

---

## Hands-On Exercise

### Exercise 1: Implement self-consistency and plot accuracy vs N

**Goal.** Reproduce the self-consistency accuracy curve from Wang et al. (2022) using a local or API-accessible language model on a simple arithmetic or commonsense reasoning benchmark.

**Steps:**

1. Select a small reasoning benchmark (e.g., a 50-problem subset of GSM8K or the 25 SVAMP problems). Collect ground-truth answers.

2. For each problem, sample $N$ CoT responses at temperature $T = 0.8$ for $N \in \{1, 2, 4, 8, 16, 32\}$. Store all responses.

3. Extract the final numerical answer from each response using a simple parser (look for the last number in the text, or a line matching "The answer is X").

4. Apply majority vote for each $N$ value and compute accuracy on the full benchmark.

5. Plot accuracy (y-axis) vs $N$ (x-axis, log scale). Overlay the theoretical binomial bound using the single-sample accuracy $p$ estimated from $N=1$ results.

6. **Stretch goal:** Implement weighted voting using the model's log-probability of the answer tokens, and add this as a third curve.

**Expected output:** A plot showing accuracy improving from ~55–65% at $N=1$ to ~75–85% at $N=32$ for a mid-sized model on GSM8K, with diminishing returns visible beyond $N=16$.

**Deliverable:** A self-contained Python script that produces the plot with `matplotlib` or `plotly`. The script should be reproducible from a fixed random seed.

---

### Exercise 2: Train a toy ORM on a simple arithmetic dataset

**Goal.** Build intuition for ORM training and evaluation by training a small classifier to distinguish correct from incorrect answers on single-digit multiplication problems.

**Steps:**

1. **Dataset generation.** Generate 10,000 arithmetic problems of the form "What is $a \times b$?" with $a, b \in [1, 9]$. For each, generate 4 candidate answers: the correct answer and 3 wrong answers (nearby integers, common errors like $a + b$, and random integers in [1, 81]).

2. **Feature extraction.** For each (question, answer) pair, extract simple features: the two operands, the candidate answer value, whether the answer equals $a + b$, $a - b$, $|a - b|$, and whether the answer is in [1, 81].

3. **ORM training.** Train a logistic regression or small MLP on these features to predict $r \in \{0, 1\}$ (correct or incorrect). Use 80/20 train/test split. Report precision, recall, and F1.

4. **BoN evaluation.** For a held-out set of 500 new problems, generate 4 candidate answers per problem and use your ORM to select the best one. Compute BoN-4 accuracy.

5. **Ablation.** Compare: (a) ORM selection, (b) random selection (baseline), (c) always selecting the correct-looking format (e.g., must be in [1, 81]). Quantify the marginal value of the ORM over simple heuristics.

6. **Length bias probe.** Add answer-string-length as a feature and retrain. Does the ORM learn to prefer longer answer strings? Add a regularisation term to suppress this.

**Expected output:** An ORM with >90% accuracy on the test set (the task is easy), and a BoN-4 accuracy >98% (substantially above the ~75% per-sample accuracy if wrong answers are plausible).

**Deliverable:** A Jupyter notebook with all steps, confusion matrix, and a brief analysis of what the ORM learned.

---

### Exercise 3: Compare zero-shot vs few-shot CoT on a reasoning benchmark

**Goal.** Empirically measure the contribution of (a) no CoT, (b) zero-shot CoT, and (c) few-shot CoT to accuracy on a structured reasoning benchmark, and characterise when each strategy wins.

**Steps:**

1. **Benchmark selection.** Use the StrategyQA dataset (commonsense reasoning requiring implicit multi-hop reasoning) or AQuA-RAT (algebraic reasoning with rationales). Select 100 problems.

2. **Condition A — Direct answer:** Prompt the model with just the question, no CoT instruction. Record accuracy.

3. **Condition B — Zero-shot CoT:** Append "Let's think step by step." to each question. Record accuracy.

4. **Condition C — Few-shot CoT (correct exemplars):** Prepend 4 hand-written CoT exemplars to each question. Record accuracy.

5. **Condition D — Few-shot CoT (incorrect exemplars):** Deliberately include reasoning exemplars that have wrong intermediate steps but correct final answers. Record accuracy.

6. **Analysis:**
   - Compare accuracy across conditions A–D. What is the marginal gain of zero-shot CoT over direct answer?
   - Does few-shot CoT outperform zero-shot CoT? By how much?
   - How sensitive is the model to the quality of exemplar reasoning (condition D vs C)?
   - Break down accuracy by problem difficulty (use the annotated difficulty field in StrategyQA if available). Does CoT help more on hard or easy problems?

7. **Stretch goal:** Add condition E — self-consistency with $N=8$ on the best CoT condition. How much further does majority vote improve accuracy?

**Expected output:** A table comparing accuracy across conditions with 95% confidence intervals (use bootstrap resampling over the 100 problems). A qualitative analysis of failure modes in each condition.

**Deliverable:** A short report (2–4 pages) with the accuracy table, error analysis, and a recommendation for which CoT strategy to use for the given benchmark.

---

## Further Reading

- DeepSeek-AI. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning." arXiv:2501.12948, 2025. The primary reference for RL-trained reasoning models without SFT warmup; includes detailed analysis of emergent reasoning behaviours and AIME 2024 results.

- Wei, J., Wang, X., Schuurmans, D., Bosma, M., Xia, F., Chi, E., Le, Q. V., and Zhou, D. "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models." arXiv:2201.11903, NeurIPS 2022. The foundational paper establishing that CoT prompting dramatically improves reasoning in sufficiently large language models.

- Wang, X., Wei, J., Schuurmans, D., Le, Q. V., Chi, E., Narang, S., Chowdhery, A., and Zhou, D. "Self-Consistency Improves Chain of Thought Reasoning in Language Models." arXiv:2203.11171, ICLR 2023. Introduces majority voting over multiple CoT samples; includes theoretical analysis and empirical validation across arithmetic, symbolic, and commonsense reasoning benchmarks.

- Snell, C., Lee, J., Xu, K., and Kumar, A. "Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Model Parameters." arXiv:2408.03314, 2024. Derives test-time compute scaling laws and establishes the compute-optimal frontier for inference vs. training allocation.

- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., and Cobbe, K. "Let's Verify Step by Step." arXiv:2305.20050, ICML 2024. The primary reference for Process Reward Models; introduces the PRM800K dataset of human-annotated reasoning steps and demonstrates PRM's superiority over ORM for best-of-N selection on MATH.

- Wang, P., Li, L., Shao, Z., Xu, R., Dai, D., Li, Y., Chen, D., Wu, Y., and Sui, Z. "Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations." arXiv:2312.08935, ACL 2024. Introduces automated PRM training via Monte Carlo rollout-based step labelling, removing the need for expensive human annotations.

- Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., and Iwasawa, Y. "Large Language Models are Zero-Shot Reasoners." arXiv:2205.11916, NeurIPS 2022. Demonstrates that appending "Let's think step by step" to prompts elicits CoT reasoning without exemplars.

- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y., Wu, Y., and Guo, D. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024. Introduces GRPO and applies it to mathematical reasoning, establishing the training recipe used in DeepSeek-R1.

- Huang, J., Gu, S. S., Hou, L., Wu, Y., Wang, X., Yu, H., and Han, J. "Large Language Models Cannot Self-Correct Reasoning Yet." arXiv:2310.01848, 2023. Important negative result showing that self-correction without external feedback does not improve and often hurts accuracy.

---

## Related Topics

- [§5.4 Alignment: RLHF, DPO & GRPO](04-alignment-rlhf-dpo-grpo.md) — The RL training methods (PPO, GRPO) used in reasoning model training are the same methods used for alignment; this chapter assumes familiarity with those foundations.

- [Part 6: Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — Practical implementation of reasoning pipelines in production systems, including API design for extended thinking, cost management, and latency-accuracy tradeoffs at scale.

- [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md) — Attention mechanisms, autoregressive generation, and token probability distributions that underpin all TTC methods; the scaling laws for training compute that TTC scaling laws complement.
