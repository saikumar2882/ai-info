# 5.4 Alignment: RLHF, DPO & GRPO

> [← Part 5 index](README.md) · [Course home](../README.md)

**TL;DR.** A pretrained language model learns to predict tokens but has no intrinsic preference for being helpful, honest, or safe. Alignment is the collection of techniques that steer such a model toward these goals. The dominant paradigm — Reinforcement Learning from Human Feedback (RLHF) — collects human preference comparisons, trains a reward model to predict those comparisons, and then fine-tunes the language model with reinforcement learning (typically PPO) to maximize reward subject to a KL-divergence penalty that keeps the policy close to the supervised fine-tuned starting point. Direct Preference Optimization (DPO) removes the explicit reward model and RL training loop entirely by showing that the RLHF objective has a closed-form solution expressible purely in terms of the policy's own log-probabilities, collapsing the three-stage pipeline into a single supervised loss over preference pairs. Group Relative Policy Optimization (GRPO), used in DeepSeek-R1, eliminates the value network by normalizing rewards within a group of sampled responses, substantially reducing memory cost while retaining the on-policy character of PPO. This chapter derives all three methods from first principles, implements them in PyTorch, and surveys the broader alignment landscape including KTO, ORPO, SimPO, and Constitutional AI.

---

## Definition

**Alignment** is the process of adapting a pretrained language model $\pi_\mathrm{pre}$ so that its outputs are **helpful** (accurately complete user-requested tasks), **harmless** (avoid generating content that causes physical, psychological, financial, or societal harm), and **honest** (do not fabricate facts, do not deceive). The phrase "Helpful, Harmless, and Honest" (HHH) was formalized by Bai et al. (Anthropic, 2022).

**Why supervised fine-tuning (SFT) alone is insufficient.**  
One naive approach is to collect high-quality demonstrations from human experts and fine-tune on them with standard cross-entropy (teacher-forcing) loss. This is *supervised fine-tuning* (SFT) and it is always the first stage. However, SFT has three structural weaknesses:

1. **Demonstration cost.** Writing a correct, high-quality answer from scratch is expensive and slow. Human annotators are far more efficient at *evaluating* or *ranking* candidate outputs than at producing them.

2. **Inability to capture relative quality.** SFT treats every demonstration token equally. It cannot express that one response is *much* better than another, or that a slightly wrong response is nearly as good as a perfect one. All it can do is maximize the likelihood of the gold sequence.

3. **Coverage of the response space.** A model trained purely by imitation will refuse to generalize beyond the exact styles it observed. Preference-based learning exposes the model to both good and bad generations and explicitly updates it toward the good ones, which more effectively sculpts the output distribution.

**Preference comparisons as the key insight.**  
The solution is to frame alignment as a *comparative* problem: given a prompt $x$ and two candidate responses $y_w$ (the "winner" or "chosen") and $y_l$ (the "loser" or "rejected"), ask a human (or an AI) which they prefer. These binary labels are cheap to collect at scale. The Bradley-Terry probabilistic model of pairwise comparisons can be trained on such data to yield a scalar **reward model** $r_\phi(x, y)$ that estimates how good a response $y$ is for prompt $x$. This reward model then drives reinforcement learning (RLHF) or, in the DPO formulation, is implicitly encoded in the policy itself.

**Formal problem statement.**  
Let $\mathcal{X}$ be the space of prompts, $\mathcal{Y}$ be the space of responses. We have:

- A pretrained base model $\pi_\mathrm{pre}: \mathcal{X} \to \Delta(\mathcal{Y})$ (a distribution over responses).
- An SFT model $\pi_\mathrm{sft}$ obtained by fine-tuning $\pi_\mathrm{pre}$ on high-quality demonstrations.
- A preference dataset $\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^N$ where $y_w^{(i)} \succ y_l^{(i)} \mid x^{(i)}$ denotes a human preference judgment.

The goal is to find a policy $\pi_\theta$ that maximizes expected human preference while staying close (in KL divergence) to $\pi_\mathrm{sft}$, which acts as the reference policy $\pi_\mathrm{ref}$.

---

## Intuition

### The food-critic analogy

Imagine you are trying to train a chef to consistently produce excellent meals. You have two options:

**Option A (SFT only):** Hire a Michelin-starred chef to cook dishes from scratch in front of your trainee chef, who copies every technique. This works, but it is expensive (the star chef charges a lot) and the trainee only learns to replicate observed dishes — they struggle to adapt when asked for something new.

**Option B (RLHF):** Give your trainee chef a cookbook (SFT) so they know the basics. Then invite a panel of food critics to a series of tastings. For each course the trainee chef prepares *two versions* of a dish and the critics say which they prefer. Over hundreds of tastings a "preference score model" emerges — a quantified sense of what makes the food good. Finally, the trainee chef uses this score to practice: they generate dishes, observe the score, and adjust their technique to consistently produce higher-rated plates.

**Option C (DPO):** Skip training an explicit critic score model altogether. Instead, show the trainee chef paired examples — "the critics preferred the dish on the *left* over the dish on the *right*" — and train them to directly internalize the preference. Mathematically, it turns out this is equivalent to Option B, but the arithmetic of the preference score "telescopes" so you never need to train or store a separate critic.

**Option D (GRPO):** Similar to Option B, but instead of a separate critic network estimating value, you let the trainee chef produce a *group* of 8 versions of the same dish. You score each version, compute the average, and train the chef to do more of whatever earned above-average scores and less of whatever earned below-average scores. This is cheaper because you never need to train a value-function network.

### The basic feedback loop

```
Prompt x
   |
   v
Policy pi_theta generates K responses y_1, ..., y_K
   |
   v
Reward model (or humans) score each response
   |
   v
Policy is updated to increase probability of high-reward responses
   |
   v
Repeat
```

The KL penalty ensures the policy does not drift so far from $\pi_\mathrm{ref}$ that it degenerates into exploiting the reward model's blind spots (reward hacking).

---

## The Math

### 5.4.1 Stage 1: Supervised Fine-Tuning (SFT)

Given a dataset of demonstrations $\mathcal{D}_\mathrm{sft} = \{(x^{(i)}, y^{(i)})\}_{i=1}^M$, where $y^{(i)} = (y^{(i)}_1, \ldots, y^{(i)}_{T_i})$ is a sequence of $T_i$ tokens, we minimize the standard autoregressive cross-entropy loss:

$$
\mathcal{L}_\mathrm{SFT}(\theta) = -\mathbb{E}_{(x,y) \sim \mathcal{D}_\mathrm{sft}} \left[ \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}) \right]
$$

**Symbol glossary:**

| Symbol | Meaning |
|--------|---------|
| $\theta$ | Parameters of the language model being fine-tuned |
| $x$ | Input prompt (a sequence of tokens) |
| $y$ | Target response (a sequence of tokens) |
| $y_t$ | The $t$-th token of response $y$ |
| $y_{<t}$ | All response tokens before position $t$ |
| $\pi_\theta(y_t \mid x, y_{<t})$ | The model's predicted probability of token $y_t$ given context |

This stage produces the **SFT model** $\pi_\mathrm{sft}$, which serves as the starting point (and reference policy $\pi_\mathrm{ref}$) for all subsequent stages.

---

### 5.4.2 Stage 2: Reward Model Training

#### The Bradley-Terry model

The Bradley-Terry (BT) model of pairwise preferences states that the probability that response $y_w$ is preferred over $y_l$ given prompt $x$ is:

$$
p(y_w \succ y_l \mid x) = \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)
$$

where $\sigma(z) = \frac{1}{1 + e^{-z}}$ is the sigmoid function and $r_\phi: \mathcal{X} \times \mathcal{Y} \to \mathbb{R}$ is a scalar reward function parameterized by $\phi$.

**Derivation of the BT model.** Assume each response has a latent "quality" value $v(y, x) = r_\phi(x, y) + \epsilon$ where $\epsilon \sim \mathrm{Gumbel}(0,1)$. The probability that $y_w$ has higher latent quality is:

$$
P(v_w > v_l) = P\!\left(\epsilon_l - \epsilon_w < r_\phi(x,y_w) - r_\phi(x,y_l)\right)
$$

The difference of two independent Gumbel(0,1) random variables follows a Logistic(0,1) distribution, whose CDF is exactly $\sigma(\cdot)$. Hence the Bradley-Terry model follows directly from the Gumbel noise assumption.

#### Reward model training loss

Given a dataset of human preferences $\mathcal{D} = \{(x, y_w, y_l)\}$, we fit $r_\phi$ by maximizing the log-likelihood of observed preferences, equivalently minimizing the negative log-likelihood:

$$
\mathcal{L}_\mathrm{RM}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right) \right]
$$

**Gradient of the RM loss.** Let $\Delta r = r_\phi(x, y_w) - r_\phi(x, y_l)$. Then:

$$
\frac{\partial \mathcal{L}_\mathrm{RM}}{\partial \phi} = -\mathbb{E}\!\left[ \sigma(-\Delta r) \cdot \left(\frac{\partial r_\phi(x,y_w)}{\partial \phi} - \frac{\partial r_\phi(x,y_l)}{\partial \phi}\right) \right]
$$

Since $\sigma(-\Delta r) = 1 - \sigma(\Delta r)$, the gradient is large (fast learning) when the current model assigns nearly equal reward to both responses, and small (slow learning) when the preference is already confidently correct.

#### Reward model architecture

The reward model shares the LM backbone with $\pi_\mathrm{sft}$ but replaces the final token-prediction head (a matrix of shape $[d_\mathrm{model}, |\mathcal{V}|]$ projecting to vocabulary logits) with a **scalar regression head** (a matrix of shape $[d_\mathrm{model}, 1]$). The reward is the scalar at the final token position:

$$
r_\phi(x, y) = W_\mathrm{head}^\top h_{|x|+|y|}
$$

where $h_{|x|+|y|}$ is the last hidden state of the transformer when processing the concatenation of $x$ and $y$.

---

### 5.4.3 Stage 3: PPO Fine-Tuning

#### The KL-penalized RL objective

The RLHF objective is to maximize expected reward while staying close to the reference policy:

$$
\mathcal{J}_\mathrm{PPO}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \left[ r_\phi(x, y) - \beta \cdot \mathrm{KL}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_\mathrm{ref}(\cdot \mid x)\right) \right]
$$

**Symbol glossary:**

| Symbol | Meaning |
|--------|---------|
| $\pi_\theta$ | The policy (language model) being trained |
| $\pi_\mathrm{ref}$ | The frozen reference policy (typically $\pi_\mathrm{sft}$) |
| $r_\phi(x, y)$ | Scalar reward from the frozen reward model |
| $\beta > 0$ | KL penalty coefficient; higher $\beta$ = stays closer to reference |
| $\mathrm{KL}(\pi_\theta \| \pi_\mathrm{ref})$ | KL divergence from $\pi_\theta$ to $\pi_\mathrm{ref}$ over full response space |

The KL divergence for a full response $y = (y_1, \ldots, y_T)$ decomposes token-by-token:

$$
\mathrm{KL}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_\mathrm{ref}(\cdot \mid x)\right) = \sum_{t=1}^{T} \mathbb{E}_{y_{<t} \sim \pi_\theta} \left[ \mathrm{KL}\!\left(\pi_\theta(\cdot \mid x, y_{<t}) \,\|\, \pi_\mathrm{ref}(\cdot \mid y_{<t}, x)\right) \right]
$$

In practice, PPO implementations compute a token-level KL penalty at each decoding step and add it as a negative reward:

$$
\tilde{r}_t = r_\phi(x, y) \cdot \mathbf{1}[t = T] - \beta \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_\mathrm{ref}(y_t \mid x, y_{<t})}
$$

The total shaped reward at the final token is $r_\phi(x, y)$ and the KL penalty is distributed token-by-token.

#### REINFORCE gradient derivation

The basic policy gradient theorem (REINFORCE, Williams 1992) gives:

$$
\nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[R(y)] = \mathbb{E}_{y \sim \pi_\theta}\!\left[ R(y) \cdot \nabla_\theta \log \pi_\theta(y \mid x) \right]
$$

**Derivation:**

$$
\nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[R(y)] = \nabla_\theta \sum_y \pi_\theta(y \mid x) R(y)
$$

$$
= \sum_y \nabla_\theta \pi_\theta(y \mid x) \cdot R(y)
$$

$$
= \sum_y \pi_\theta(y \mid x) \cdot \frac{\nabla_\theta \pi_\theta(y \mid x)}{\pi_\theta(y \mid x)} \cdot R(y) \quad \text{(log-derivative trick)}
$$

$$
= \mathbb{E}_{y \sim \pi_\theta}\!\left[ R(y) \cdot \nabla_\theta \log \pi_\theta(y \mid x) \right]
$$

Subtracting a baseline $b(x)$ (typically the value function $V_\psi(x)$) reduces variance without introducing bias:

$$
\nabla_\theta \mathcal{J} = \mathbb{E}_{y \sim \pi_\theta}\!\left[ \left(R(y) - V_\psi(x)\right) \cdot \nabla_\theta \log \pi_\theta(y \mid x) \right]
$$

The term $A = R(y) - V_\psi(x)$ is the **advantage**: how much better the actual return was compared to the baseline expectation.

#### PPO clipped surrogate objective

PPO (Schulman et al., 2017) improves stability by clipping the importance-sampling ratio. Let $\rho_t = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_\mathrm{old}}(y_t \mid x, y_{<t})}$ be the probability ratio. The PPO clipped objective per token is:

$$
\mathcal{L}_t^\mathrm{CLIP}(\theta) = \min\!\left(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t\right)
$$

where $\epsilon \approx 0.2$ is the clipping hyperparameter. This prevents excessively large policy updates that can destabilize training.

#### The four models in PPO-based RLHF

PPO-based RLHF requires four models to be resident in memory during training:

| Model | Role | Trainable? | Size |
|-------|------|-----------|------|
| Actor $\pi_\theta$ | The policy being trained; generates responses | Yes | Full LM |
| Critic $V_\psi$ | Estimates value (expected future reward) as baseline for advantage | Yes | Full LM or smaller |
| Reward $r_\phi$ | Scores complete responses; provides training signal | No (frozen) | Full LM |
| Reference $\pi_\mathrm{ref}$ | Frozen SFT model; defines KL anchor | No (frozen) | Full LM |

This four-model requirement is the primary practical drawback of PPO: for a 7B parameter model with 16-bit precision, each model occupies approximately 14 GB of GPU memory, totaling 56 GB for all four models — requiring at least two A100-80GB GPUs even before accounting for activations and optimizer states.

#### Instability issues in PPO

**Reward hacking:** The policy discovers inputs or phrasings that exploit weaknesses in the reward model — for example, outputting extremely long responses because the reward model was trained on a dataset where longer responses correlated with higher quality. The KL penalty mitigates but does not eliminate this.

**KL collapse:** When $\beta$ is too small, the policy drifts far from $\pi_\mathrm{ref}$, the reward becomes meaningless (the policy has moved to a region the reward model was never trained on), and training collapses.

**Value function lag:** The critic $V_\psi$ must constantly chase the non-stationary reward signal (since $r_\phi$ is fixed but the environment — the prompt distribution sampled by the policy — shifts). If the critic lags, advantage estimates are noisy, destabilizing the actor update.

---

### 5.4.4 Direct Preference Optimization (DPO)

DPO (Rafailov et al., 2023) eliminates both the explicit reward model training and the PPO training loop by deriving a direct supervised loss on preference pairs. The derivation is elegant and worth following carefully.

#### Step 1: The KL-constrained RL objective

We seek to solve:

$$
\max_{\pi_\theta} \;\mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left[ r(y, x) \right] - \beta \cdot \mathrm{KL}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_\mathrm{ref}(\cdot \mid x)\right)
$$

Expanding the KL:

$$
= \max_{\pi_\theta} \;\mathbb{E}_{x,y}\!\left[ r(y,x) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\mathrm{ref}(y \mid x)} \right]
$$

$$
= \max_{\pi_\theta} \;\mathbb{E}_{x,y}\!\left[ r(y,x) + \beta \log \pi_\mathrm{ref}(y \mid x) - \beta \log \pi_\theta(y \mid x) \right]
$$

$$
= \min_{\pi_\theta} \;\mathbb{E}_{x,y}\!\left[ \log \pi_\theta(y \mid x) - \log \pi_\mathrm{ref}(y \mid x) - \frac{r(y,x)}{\beta} \right]
$$

#### Step 2: Closed-form optimal policy

Treating the minimization pointwise over the joint distribution of $(x, y)$ (i.e., for each $x$ independently), the inner optimization over $\pi_\theta(\cdot \mid x)$ subject to $\sum_y \pi_\theta(y \mid x) = 1$ is a constrained convex problem. Using a Lagrange multiplier:

$$
\mathcal{L}(\pi_\theta, \lambda) = \sum_y \pi_\theta(y \mid x)\!\left[\log \pi_\theta(y \mid x) - \log \pi_\mathrm{ref}(y \mid x) - \frac{r(y,x)}{\beta}\right] + \lambda\!\left(\sum_y \pi_\theta(y \mid x) - 1\right)
$$

Setting $\frac{\partial \mathcal{L}}{\partial \pi_\theta(y \mid x)} = 0$:

$$
1 + \log \pi_\theta^*(y \mid x) - \log \pi_\mathrm{ref}(y \mid x) - \frac{r(y,x)}{\beta} + \lambda = 0
$$

$$
\log \pi_\theta^*(y \mid x) = \log \pi_\mathrm{ref}(y \mid x) + \frac{r(y,x)}{\beta} - 1 - \lambda
$$

$$
\pi_\theta^*(y \mid x) = \pi_\mathrm{ref}(y \mid x) \cdot \exp\!\left(\frac{r(y,x)}{\beta}\right) \cdot e^{-1-\lambda}
$$

For this to be a valid probability distribution, $\sum_y \pi_\theta^*(y \mid x) = 1$, so $e^{-1-\lambda} = \frac{1}{Z(x)}$ where:

$$
Z(x) = \sum_{y'} \pi_\mathrm{ref}(y' \mid x) \exp\!\left(\frac{r(y', x)}{\beta}\right)
$$

Hence the **closed-form optimal policy** is:

$$
\boxed{\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_\mathrm{ref}(y \mid x) \exp\!\left(\frac{r^*(y, x)}{\beta}\right)}
$$

#### Step 3: Express the reward in terms of the policy

Rearranging the closed-form expression:

$$
\pi^*(y \mid x) \cdot Z(x) = \pi_\mathrm{ref}(y \mid x) \exp\!\left(\frac{r^*(y, x)}{\beta}\right)
$$

$$
\frac{\pi^*(y \mid x)}{\pi_\mathrm{ref}(y \mid x)} = \frac{1}{Z(x)} \exp\!\left(\frac{r^*(y, x)}{\beta}\right)
$$

Taking logs:

$$
\log \frac{\pi^*(y \mid x)}{\pi_\mathrm{ref}(y \mid x)} = \frac{r^*(y, x)}{\beta} - \log Z(x)
$$

Solving for the reward:

$$
\boxed{r^*(y, x) = \beta \log \frac{\pi^*(y \mid x)}{\pi_\mathrm{ref}(y \mid x)} + \beta \log Z(x)}
$$

#### Step 4: Substitute into the Bradley-Terry model

The Bradley-Terry preference probability is:

$$
p^*(y_w \succ y_l \mid x) = \sigma\!\left(r^*(y_w, x) - r^*(y_l, x)\right)
$$

Substituting the expression from Step 3:

$$
= \sigma\!\left(\left[\beta \log \frac{\pi^*(y_w \mid x)}{\pi_\mathrm{ref}(y_w \mid x)} + \beta \log Z(x)\right] - \left[\beta \log \frac{\pi^*(y_l \mid x)}{\pi_\mathrm{ref}(y_l \mid x)} + \beta \log Z(x)\right]\right)
$$

$$
= \sigma\!\left(\beta \log \frac{\pi^*(y_w \mid x)}{\pi_\mathrm{ref}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_\mathrm{ref}(y_l \mid x)}\right)
$$

**The partition function $\log Z(x)$ cancels exactly.** This is the mathematical key to DPO: the intractable normalizing constant vanishes when computing preference differences.

#### Step 5: The DPO loss

We now have a maximum likelihood objective for fitting the policy $\pi_\theta$ to match the human preference distribution. Replacing $\pi^*$ with $\pi_\theta$ (the parameterized policy), we minimize the negative log-likelihood:

$$
\boxed{\mathcal{L}_\mathrm{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\mathrm{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\mathrm{ref}(y_l \mid x)} \right) \right]}
$$

#### DPO gradient intuition

Define $h_\theta(x, y_w, y_l) = \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\mathrm{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\mathrm{ref}(y_l \mid x)}$.

The gradient with respect to $\theta$ is:

$$
\nabla_\theta \mathcal{L}_\mathrm{DPO} = -\mathbb{E}\!\left[ \sigma(-h_\theta) \cdot \beta \cdot \left( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right) \right]
$$

The factor $\sigma(-h_\theta) = 1 - \sigma(h_\theta)$ is the probability that the model *currently gets the preference wrong*. It acts as a soft weighting:

- When the model already strongly prefers $y_w$, $\sigma(h_\theta) \approx 1$, so $\sigma(-h_\theta) \approx 0$ — small gradient update.
- When the model is confused or prefers $y_l$, $\sigma(-h_\theta) \approx 1$ — large gradient update.

The gradient pushes **up** the log-probability of $y_w$ and **down** the log-probability of $y_l$, weighted by how wrong the model currently is. DPO thus implicitly trains a reward model inside the policy: the quantity $\beta \log \frac{\pi_\theta(y \mid x)}{\pi_\mathrm{ref}(y \mid x)}$ serves as an implicit reward function.

---

### 5.4.5 Group Relative Policy Optimization (GRPO)

GRPO (Shao et al., 2024, from the DeepSeekMath paper) was motivated by the desire to retain the on-policy learning of PPO while eliminating the memory-expensive value network $V_\psi$.

#### Key idea: group-normalized advantage

Instead of estimating the advantage $A_t = R - V_\psi(x)$ using a separately trained value function, GRPO uses the **empirical mean within a group** of $K$ sampled responses as the baseline.

**Algorithm:**

1. For each prompt $x$ in a batch, sample $K$ responses: $\{y_1, y_2, \ldots, y_K\} \sim \pi_\theta(\cdot \mid x)$.
2. Score each response with the reward model: $r_i = r_\phi(x, y_i)$ for $i = 1, \ldots, K$.
3. Compute the group-normalized advantage:

$$
\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_j\}_{j=1}^K)}{\mathrm{std}(\{r_j\}_{j=1}^K) + \epsilon}
$$

where $\epsilon > 0$ is a small constant for numerical stability (e.g., $10^{-8}$).

4. Update the policy using the REINFORCE-style gradient weighted by $\hat{A}_i$, subject to the KL penalty:

$$
\mathcal{J}_\mathrm{GRPO}(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\!\left[ \frac{1}{K} \sum_{i=1}^K \hat{A}_i \cdot \log \pi_\theta(y_i \mid x) - \beta \cdot \mathrm{KL}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_\mathrm{ref}(\cdot \mid x)\right) \right]
$$

In practice GRPO also uses the PPO clipping trick:

$$
\mathcal{J}_\mathrm{GRPO}^\mathrm{clip}(\theta) = \mathbb{E}\!\left[ \frac{1}{K} \sum_{i=1}^K \min\!\left(\rho_i \hat{A}_i,\; \mathrm{clip}(\rho_i, 1-\epsilon_\mathrm{clip}, 1+\epsilon_\mathrm{clip}) \hat{A}_i \right) - \beta \cdot \mathrm{KL}(\pi_\theta \| \pi_\mathrm{ref}) \right]
$$

where $\rho_i = \frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_\mathrm{old}}(y_i \mid x)}$ is the token-level importance-sampling ratio.

#### Memory comparison: PPO vs GRPO

| Component | PPO | GRPO |
|-----------|-----|------|
| Actor $\pi_\theta$ | Required | Required |
| Critic $V_\psi$ | Required | **Eliminated** |
| Reward $r_\phi$ | Required | Required |
| Reference $\pi_\mathrm{ref}$ | Required | Required |
| **Total models** | **4** | **3** |
| Memory (7B model, bf16) | ~56 GB | ~42 GB |

Beyond memory savings, GRPO avoids the **credit assignment problem** of the critic: since the baseline is the empirical mean over the same prompt, no generalization across prompts is required.

#### Correctness of the group-mean baseline

**Claim:** Replacing $V_\psi(x)$ with $\bar{r}(x) = \frac{1}{K} \sum_{i=1}^K r_i$ is an unbiased estimator of the value function in expectation as $K \to \infty$.

**Proof sketch:** Under the current policy $\pi_\theta$:

$$
V^{\pi_\theta}(x) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[r_\phi(x, y)]
$$

By the law of large numbers, $\frac{1}{K} \sum_{i=1}^K r_\phi(x, y_i) \xrightarrow{K \to \infty} V^{\pi_\theta}(x)$ when $y_i \sim \pi_\theta(\cdot \mid x)$. In practice $K$ is between 4 and 64; values of $K = 8$ or $K = 16$ are common in DeepSeek-R1 training.

---

### 5.4.6 Other Alignment Methods

#### KTO: Kahneman-Tversky Optimization

KTO (Ethayarajh et al., 2024) draws inspiration from **prospect theory** (Kahneman and Tversky, 1979): humans are more sensitive to losses than to equivalent gains. Rather than requiring preference *pairs* $(y_w, y_l)$, KTO uses individual examples labeled as simply "good" or "bad."

The KTO loss is:

$$
\mathcal{L}_\mathrm{KTO}(\theta) = \mathbb{E}_{(x,y,z) \sim \mathcal{D}}\!\left[ w(z) \cdot \left(1 - v_\mathrm{KT}\!\left(z, \hat{r}_\theta(x,y)\right)\right) \right]
$$

where $z \in \{+1, -1\}$ is the label (good/bad), $\hat{r}_\theta(x,y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\mathrm{ref}(y \mid x)} - z_\mathrm{ref}$ is the implicit reward minus a running reference, and $v_\mathrm{KT}$ is a value function shaped by the prospect-theory asymmetry: losses are penalized more than equivalent gains are rewarded.

**Key advantage:** KTO does not require preference pairs — it works on unpaired data where each example is independently labeled as good or bad. This dramatically expands the pool of usable training data.

#### ORPO: Odds Ratio Preference Optimization

ORPO (Hong et al., 2024) combines SFT and preference optimization into a single loss, eliminating the need for a separate reference model by using a logarithmic odds ratio penalty:

$$
\mathcal{L}_\mathrm{ORPO}(\theta) = \mathcal{L}_\mathrm{SFT}(\theta) - \lambda \cdot \mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \log \frac{\mathrm{odds}_\theta(y_w \mid x)}{\mathrm{odds}_\theta(y_l \mid x)} \right) \right]
$$

where $\mathrm{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}$ and $P_\theta(y \mid x)$ is the mean per-token probability of sequence $y$.

The SFT component maximizes the likelihood of chosen responses; the odds-ratio component penalizes high probability on rejected responses. Since no reference model is needed, ORPO reduces memory requirements and simplifies the training pipeline. However, it conflates the SFT signal with the preference signal, which can be a limitation when the quality of demonstrations is uneven.

#### SimPO: Simple Preference Optimization

SimPO (Meng et al., 2024) makes two key modifications to DPO:

1. **Length normalization:** Replace $\log \pi_\theta(y \mid x)$ (which grows with sequence length) with $\frac{1}{|y|} \log \pi_\theta(y \mid x)$ to prevent a length bias in which the model learns to prefer shorter or longer responses due to reward model artifacts.

2. **No reference model:** Use a margin $\gamma > 0$ and define the implicit reward as $r_\mathrm{SimPO}(y, x) = \frac{\beta}{|y|} \log \pi_\theta(y \mid x)$, without dividing by a reference model's probability.

$$
\mathcal{L}_\mathrm{SimPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]
$$

#### RLAIF and Constitutional AI

**RLAIF (RL from AI Feedback)** (Bai et al., 2022) replaces human preference labelers with an AI model (typically a more capable or already-aligned LLM). This scales much more cheaply than human annotation. The AI judge is given a constitution — a list of principles (e.g., "Do not assist with illegal activities", "Be kind and non-judgmental") — and asked to evaluate or revise model outputs based on those principles.

**Constitutional AI (CAI)** (Bai et al., 2022) is a specific implementation of RLAIF:

1. **Supervised stage (CAI-SL):** Given a harmful prompt, the model generates a response, then is prompted to identify which principle from the constitution it violates and to revise the response. After $K$ rounds of self-critique and revision, the final revised response is used as the supervised fine-tuning target.

2. **RL stage (CAI-RL):** The revised responses (from stage 1) are used to train a preference model. The LLM is then RL-trained against this AI-generated preference model.

CAI enables scaling alignment to models where human annotation would be prohibitively expensive and reduces reliance on the subjective judgments of individual annotators.

---

### 5.4.7 Method Comparison Table

| Method | Ref. model needed | Pairs needed | Stability | Memory cost | Best use case |
|--------|:-----------------:|:------------:|:---------:|:-----------:|---------------|
| PPO/RLHF | Yes | No (scored) | Low | Highest (4 models) | When RM quality is high and compute budget is large |
| DPO | Yes | Yes | High | Low (2 models) | Offline preference data, production fine-tuning |
| GRPO | Yes | No (scored) | Medium | Medium (3 models) | Reasoning/math tasks; large generation budgets |
| KTO | Yes | No (labels only) | High | Low (2 models) | When only good/bad labels are available (no pairs) |
| ORPO | No | Yes | High | Lowest (1 model) | Low-resource settings; single-stage training |
| SimPO | No | Yes | High | Lowest (1 model) | When length bias is a concern |
| CAI/RLAIF | Yes | No (AI judge) | Medium | Medium | Scaling alignment without human annotators |

---

## Code

### Code Block 1: DPO Loss from Scratch in PyTorch

```python
"""
dpo_loss_scratch.py
-------------------
Self-contained implementation of the Direct Preference Optimization (DPO) loss
(Rafailov et al., 2023: arXiv:2305.18290) in PyTorch.

The DPO loss is:
    L_DPO(theta) = -E[ log sigma(
        beta * log( pi_theta(y_w | x) / pi_ref(y_w | x) )
        - beta * log( pi_theta(y_l | x) / pi_ref(y_l | x) )
    ) ]

where:
    pi_theta  = policy being trained
    pi_ref    = frozen reference policy (usually the SFT model)
    y_w       = chosen (preferred) response
    y_l       = rejected (dispreferred) response
    x         = prompt
    beta      = KL penalty coefficient (typical range: 0.01 to 0.5)
"""

import torch
import torch.nn.functional as F
from typing import Tuple


def compute_sequence_logprob(
    logits: torch.Tensor,       # shape: (batch_size, seq_len, vocab_size)
    labels: torch.Tensor,       # shape: (batch_size, seq_len)
    loss_mask: torch.Tensor,    # shape: (batch_size, seq_len), 1=response token, 0=pad/prompt
) -> torch.Tensor:
    """
    Compute the per-sequence sum of log-probabilities under a language model,
    considering only the response tokens (where loss_mask == 1).

    This is:
        log pi(y | x) = sum_{t in response} log pi(y_t | x, y_{<t})

    Parameters
    ----------
    logits     : Raw unnormalized scores from the model's final linear layer.
                 Shape: (B, T, V) where B=batch, T=sequence length, V=vocab size.
    labels     : Ground-truth token IDs. Shape: (B, T).
    loss_mask  : Binary mask indicating which positions are part of the response
                 (should be included in the log-prob sum). Shape: (B, T).

    Returns
    -------
    log_probs : Per-sequence sum of log-probabilities. Shape: (B,).
    """
    # Shift logits and labels: predict token t+1 given context up to t.
    # Standard autoregressive LM convention: logits[:, :-1, :] predict labels[:, 1:].
    shift_logits = logits[:, :-1, :]   # (B, T-1, V)
    shift_labels = labels[:, 1:]       # (B, T-1)
    shift_mask   = loss_mask[:, 1:]    # (B, T-1)

    # Convert logits to log-probabilities using log-softmax.
    # log_softmax is numerically more stable than log(softmax(.)).
    log_probs_full = F.log_softmax(shift_logits, dim=-1)  # (B, T-1, V)

    # Gather the log-probability assigned to each ground-truth token.
    # shift_labels needs shape (B, T-1, 1) for gather, then squeezed back.
    log_probs_token = log_probs_full.gather(
        dim=-1,
        index=shift_labels.unsqueeze(-1)  # (B, T-1, 1)
    ).squeeze(-1)  # (B, T-1)

    # Zero out positions that are padding or prompt (not part of response).
    log_probs_masked = log_probs_token * shift_mask  # (B, T-1)

    # Sum over token positions to get a single scalar per sequence.
    # This gives log pi(y | x) = sum_t log pi(y_t | x, y_{<t}) over response tokens.
    sequence_log_probs = log_probs_masked.sum(dim=-1)  # (B,)

    return sequence_log_probs


def dpo_loss(
    policy_logits_chosen:   torch.Tensor,  # (B, T, V) — policy on chosen responses
    policy_logits_rejected: torch.Tensor,  # (B, T, V) — policy on rejected responses
    ref_logits_chosen:      torch.Tensor,  # (B, T, V) — reference on chosen responses
    ref_logits_rejected:    torch.Tensor,  # (B, T, V) — reference on rejected responses
    chosen_labels:          torch.Tensor,  # (B, T)    — chosen token IDs
    rejected_labels:        torch.Tensor,  # (B, T)    — rejected token IDs
    chosen_mask:            torch.Tensor,  # (B, T)    — 1 on response tokens for chosen
    rejected_mask:          torch.Tensor,  # (B, T)    — 1 on response tokens for rejected
    beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the DPO loss for a batch of (prompt, chosen, rejected) triples.

    The loss is:
        L = -mean_over_batch[ log sigma(
              beta * (log pi_theta(y_w|x) - log pi_ref(y_w|x))
              - beta * (log pi_theta(y_l|x) - log pi_ref(y_l|x))
            ) ]

    Parameters
    ----------
    policy_logits_chosen   : Logits from the trainable policy for chosen responses.
    policy_logits_rejected : Logits from the trainable policy for rejected responses.
    ref_logits_chosen      : Logits from the frozen reference model for chosen responses.
    ref_logits_rejected    : Logits from the frozen reference model for rejected responses.
    chosen_labels          : Token IDs for chosen responses (including prompt tokens as
                             padding, which are zeroed by chosen_mask).
    rejected_labels        : Token IDs for rejected responses.
    chosen_mask            : 1 at positions belonging to the chosen response tokens.
    rejected_mask          : 1 at positions belonging to the rejected response tokens.
    beta                   : KL coefficient. Higher values penalize deviation from ref
                             more strongly, keeping the policy closer to pi_ref.

    Returns
    -------
    loss              : Scalar DPO loss (to be minimized).
    chosen_rewards    : Implicit reward for chosen responses: beta*(log pi - log pi_ref).
                        Shape: (B,). Useful for monitoring reward margin.
    rejected_rewards  : Implicit reward for rejected responses. Shape: (B,).
    """
    # --- Step 1: Compute sequence-level log-probabilities ---

    # log pi_theta(y_w | x)
    policy_logprob_chosen   = compute_sequence_logprob(
        policy_logits_chosen, chosen_labels, chosen_mask
    )
    # log pi_theta(y_l | x)
    policy_logprob_rejected = compute_sequence_logprob(
        policy_logits_rejected, rejected_labels, rejected_mask
    )

    # log pi_ref(y_w | x)   [reference model, no grad — should be called with torch.no_grad()]
    ref_logprob_chosen      = compute_sequence_logprob(
        ref_logits_chosen, chosen_labels, chosen_mask
    )
    # log pi_ref(y_l | x)
    ref_logprob_rejected    = compute_sequence_logprob(
        ref_logits_rejected, rejected_labels, rejected_mask
    )

    # --- Step 2: Compute implicit rewards ---
    # These represent beta * log(pi_theta / pi_ref) for each response.
    # This quantity IS the implicit reward in the DPO formulation.
    chosen_rewards   = beta * (policy_logprob_chosen   - ref_logprob_chosen)    # (B,)
    rejected_rewards = beta * (policy_logprob_rejected - ref_logprob_rejected)  # (B,)

    # --- Step 3: Compute the DPO reward margin ---
    # This is the argument to sigma in the DPO loss.
    # Positive margin => model currently ranks chosen above rejected (good).
    # Negative margin => model ranks rejected above chosen (bad — large gradient update).
    reward_margin = chosen_rewards - rejected_rewards  # (B,)

    # --- Step 4: Compute the DPO loss ---
    # loss = -E[ log sigma(reward_margin) ]
    # F.logsigmoid is numerically stable: logsigmoid(x) = -softplus(-x) = log(sigma(x))
    loss = -F.logsigmoid(reward_margin).mean()  # scalar

    return loss, chosen_rewards.detach(), rejected_rewards.detach()


# --- Verification: check gradient direction ---
if __name__ == "__main__":
    torch.manual_seed(42)

    B, T, V = 2, 10, 100   # batch=2, seq_len=10, vocab_size=100
    beta = 0.1

    # Simulate policy and reference logits (policy starts near reference)
    policy_logits_w  = torch.randn(B, T, V, requires_grad=True)
    policy_logits_l  = torch.randn(B, T, V, requires_grad=True)

    # Reference model: same as policy initially but no grad
    with torch.no_grad():
        ref_logits_w = policy_logits_w.clone()
        ref_logits_l = policy_logits_l.clone()

    chosen_labels   = torch.randint(0, V, (B, T))
    rejected_labels = torch.randint(0, V, (B, T))

    # Mask: tokens 3-9 are response tokens (0-2 are prompt)
    mask = torch.zeros(B, T, dtype=torch.float)
    mask[:, 3:] = 1.0

    loss, r_w, r_l = dpo_loss(
        policy_logits_w, policy_logits_l,
        ref_logits_w,    ref_logits_l,
        chosen_labels,   rejected_labels,
        mask,            mask,
        beta=beta,
    )

    loss.backward()

    print(f"DPO loss: {loss.item():.4f}")
    print(f"Chosen implicit rewards:   {r_w.tolist()}")
    print(f"Rejected implicit rewards: {r_l.tolist()}")
    print(f"Reward margin (should push positive): {(r_w - r_l).tolist()}")
    print()
    print("Gradient check passed if loss.item() is finite and grads are non-None.")
    print(f"  policy_logits_w.grad norm: {policy_logits_w.grad.norm().item():.4f}")
    print(f"  policy_logits_l.grad norm: {policy_logits_l.grad.norm().item():.4f}")
```

### Code Block 2: Using HuggingFace TRL DPOTrainer

```python
"""
dpo_trl_trainer.py
------------------
Production-style DPO fine-tuning using HuggingFace TRL's DPOTrainer.

Requirements:
    pip install trl transformers datasets accelerate peft bitsandbytes

The TRL DPOTrainer handles:
    - Automatic reference model management (copies and freezes the model)
    - Tokenization and padding of (prompt, chosen, rejected) triples
    - Beta coefficient scheduling
    - Logging of chosen/rejected reward margins

Dataset format required by DPOTrainer:
    Each example must have three fields:
        "prompt"   : str  — the input/instruction
        "chosen"   : str  — the preferred response (may optionally include prompt prefix)
        "rejected" : str  — the dispreferred response (may optionally include prompt prefix)

    If the dataset was built with chat templates, set tokenizer.apply_chat_template
    and pass `dataset_text_field` appropriately.
"""

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DPOConfig, DPOTrainer

# ── 1. Define a small toy preference dataset ────────────────────────────────
# In production this would be loaded from a file (JSON/CSV/Parquet) or HF Hub.
raw_data = [
    {
        "prompt": "Explain gradient descent in one sentence.",
        "chosen": (
            "Gradient descent iteratively updates model parameters by moving "
            "in the direction of the negative gradient of the loss function, "
            "thereby minimizing the loss."
        ),
        "rejected": (
            "Gradient descent is a way to train neural networks by updating weights."
        ),
    },
    {
        "prompt": "What is the capital of France?",
        "chosen": "The capital of France is Paris.",
        "rejected": "France does not have a capital city.",
    },
    {
        "prompt": "Write a Python function that returns the factorial of n.",
        "chosen": (
            "def factorial(n: int) -> int:\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be non-negative')\n"
            "    if n == 0:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)\n"
        ),
        "rejected": (
            "def factorial(n):\n"
            "    result = 1\n"
            "    for i in range(n):  # Bug: should be range(1, n+1)\n"
            "        result *= i\n"
            "    return result\n"
        ),
    },
]

# Wrap in a HuggingFace Dataset object
dataset = Dataset.from_list(raw_data)

# ── 2. Load model and tokenizer ─────────────────────────────────────────────
# For demonstration we use a small model. In production replace with
# a 7B+ SFT-fine-tuned model, e.g., "meta-llama/Llama-3.1-8B-Instruct".
MODEL_NAME = "gpt2"   # swap for your SFT model

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# DPOTrainer requires a pad token; GPT-2 uses eos_token as pad.
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load the policy model.
# For full fine-tuning:
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# (Optional) For parameter-efficient fine-tuning with LoRA, use:
# from peft import LoraConfig, get_peft_model, TaskType
# peft_config = LoraConfig(
#     task_type=TaskType.CAUSAL_LM,
#     r=16,                    # LoRA rank
#     lora_alpha=32,           # scaling factor
#     lora_dropout=0.05,
#     target_modules=["c_attn", "c_proj"],   # adjust for your architecture
# )
# model = get_peft_model(model, peft_config)
# model.print_trainable_parameters()

# ── 3. Configure DPO training ────────────────────────────────────────────────
dpo_config = DPOConfig(
    output_dir="./dpo-output",

    # DPO-specific hyperparameters
    beta=0.1,                  # KL penalty coefficient. Typical range: 0.01 to 0.5.
                               # Lower beta = more aggressive preference optimization
                               # but higher risk of reward hacking.

    max_length=512,            # Maximum total sequence length (prompt + response).
    max_prompt_length=256,     # Maximum prompt length; responses get the remaining budget.

    # Standard training hyperparameters
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,   # effective batch size = 2 * 4 = 8
    learning_rate=5e-7,              # DPO is sensitive to LR; keep small (1e-7 to 5e-6).
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    fp16=False,                      # set True for GPU with fp16 support
    bf16=False,                      # set True for Ampere GPUs (preferred over fp16)

    # Logging and saving
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",          # set to "wandb" or "tensorboard" for experiment tracking
)

# ── 4. Instantiate the trainer ────────────────────────────────────────────────
# DPOTrainer automatically:
#   - Creates a deep copy of `model` as the frozen reference model
#   - Applies the correct tokenization for (prompt, chosen, rejected) triples
#   - Computes chosen/rejected log-probs for both policy and reference
#   - Logs reward margins (chosen_rewards - rejected_rewards) during training
trainer = DPOTrainer(
    model=model,
    args=dpo_config,
    train_dataset=dataset,
    tokenizer=tokenizer,
    # ref_model=None means DPOTrainer will auto-create a frozen copy.
    # To use an explicit reference model (e.g., original SFT checkpoint):
    # ref_model=AutoModelForCausalLM.from_pretrained("path/to/sft-model"),
)

# ── 5. Train ──────────────────────────────────────────────────────────────────
trainer.train()

# ── 6. Save the aligned model ─────────────────────────────────────────────────
trainer.save_model("./dpo-output/final")
tokenizer.save_pretrained("./dpo-output/final")

print("DPO training complete. Model saved to ./dpo-output/final")
```

### Code Block 3: Preference Dataset Format and Construction

```python
"""
preference_dataset_format.py
-----------------------------
Shows how to structure, validate, and store preference datasets for
DPO / RLHF training. Covers three scenarios:

  1. Raw string format (simplest; for DPOTrainer)
  2. Chat-template format (for instruction-tuned models)
  3. Scored multi-response format (for reward model training or GRPO)

Best practice: Always validate that chosen != rejected and that both
responses are non-empty before training.
"""

from datasets import Dataset, DatasetDict
import json
from pathlib import Path


# ── Format 1: Raw string (prompt / chosen / rejected) ────────────────────────
# Used directly with TRL DPOTrainer.
# The 'prompt' field is the input; 'chosen' and 'rejected' are the full
# assistant responses (NOT including the prompt again).
raw_format_examples = [
    {
        "prompt": "What is backpropagation?",
        "chosen": (
            "Backpropagation is an algorithm for computing gradients in neural "
            "networks by applying the chain rule of calculus from the output "
            "layer back to the input layer, enabling gradient-based parameter updates."
        ),
        "rejected": (
            "Backpropagation is how neural networks learn. It goes backwards."
        ),
    },
    {
        "prompt": "Is it safe to store passwords in plain text?",
        "chosen": (
            "No. Storing passwords in plain text is a severe security vulnerability. "
            "You should use a salted hash (e.g., bcrypt, Argon2) to store passwords "
            "so that even if the database is breached, attackers cannot recover "
            "the original passwords."
        ),
        "rejected": (
            "Yes, it is fine if your server is secure."
        ),
    },
]

dataset_raw = Dataset.from_list(raw_format_examples)
print("Format 1 — column names:", dataset_raw.column_names)
# Output: ['prompt', 'chosen', 'rejected']


# ── Format 2: Chat-template format ───────────────────────────────────────────
# For models that use a specific chat template (e.g., ChatML, Llama-3 instruct
# format), the prompt and responses should be stored as message lists.
# TRL DPOTrainer can accept this format when `dataset_text_field` is set
# appropriately and apply_chat_template is used.
chat_format_examples = [
    {
        "prompt": [
            {"role": "system",    "content": "You are a helpful assistant."},
            {"role": "user",      "content": "Explain the transformer attention mechanism."},
        ],
        "chosen": [
            {
                "role": "assistant",
                "content": (
                    "The transformer attention mechanism computes a weighted sum of "
                    "value vectors, where the weights are determined by the dot-product "
                    "similarity (scaled by sqrt(d_k)) between query and key vectors: "
                    "Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V."
                ),
            }
        ],
        "rejected": [
            {
                "role": "assistant",
                "content": "Attention means the model pays attention to important words.",
            }
        ],
    },
]

dataset_chat = Dataset.from_list(chat_format_examples)
print("Format 2 — column names:", dataset_chat.column_names)
# Output: ['prompt', 'chosen', 'rejected']


# ── Format 3: Multi-response scored format (for reward model / GRPO) ─────────
# Each prompt has K responses each with a numeric score.
# Used for training the reward model (stage 2 of RLHF) or as input to GRPO.
# Pairs are constructed by comparing all K*(K-1)/2 pairs from the responses.
scored_format_examples = [
    {
        "prompt": "Summarize the French Revolution in two sentences.",
        "responses": [
            {
                "text": (
                    "The French Revolution (1789-1799) was a period of radical "
                    "political and social transformation in France that abolished "
                    "the monarchy and established a republic, driven by Enlightenment "
                    "ideals and popular resentment of inequality."
                ),
                "score": 4.8,   # Human rater score, e.g. on a 1-5 Likert scale
            },
            {
                "text": (
                    "The French Revolution was a time when France changed its government "
                    "from a kingdom to a republic and many people were killed."
                ),
                "score": 3.1,
            },
            {
                "text": "France had a revolution.",
                "score": 1.2,
            },
        ],
    },
]

def scored_to_pairs(examples):
    """Convert multi-response scored examples into (prompt, chosen, rejected) pairs."""
    pairs = []
    for ex in examples:
        responses = sorted(ex["responses"], key=lambda r: r["score"], reverse=True)
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                # responses[i] has a higher score than responses[j]
                pairs.append({
                    "prompt":   ex["prompt"],
                    "chosen":   responses[i]["text"],
                    "rejected": responses[j]["text"],
                    "score_chosen":   responses[i]["score"],
                    "score_rejected": responses[j]["score"],
                    "score_margin":   responses[i]["score"] - responses[j]["score"],
                })
    return pairs

pairs = scored_to_pairs(scored_format_examples)
dataset_pairs = Dataset.from_list(pairs)
print(f"Format 3 — generated {len(pairs)} pairs from {len(scored_format_examples)} prompts")
print("Pair columns:", dataset_pairs.column_names)


# ── Validation utility ────────────────────────────────────────────────────────
def validate_preference_dataset(dataset: Dataset) -> None:
    """
    Basic validation checks for a preference dataset before training.
    Raises AssertionError with a descriptive message if any check fails.
    """
    required_cols = {"prompt", "chosen", "rejected"}
    assert required_cols.issubset(set(dataset.column_names)), (
        f"Dataset must contain columns: {required_cols}. "
        f"Found: {dataset.column_names}"
    )

    issues = []
    for i, ex in enumerate(dataset):
        if not ex["prompt"].strip():
            issues.append(f"Row {i}: empty prompt")
        if not ex["chosen"].strip():
            issues.append(f"Row {i}: empty chosen response")
        if not ex["rejected"].strip():
            issues.append(f"Row {i}: empty rejected response")
        if ex["chosen"].strip() == ex["rejected"].strip():
            issues.append(f"Row {i}: chosen and rejected are identical")

    if issues:
        raise ValueError(
            f"Dataset validation failed with {len(issues)} issue(s):\n"
            + "\n".join(issues[:10])  # show at most 10 issues
        )
    else:
        print(f"Dataset validation passed: {len(dataset)} examples, all checks OK.")


validate_preference_dataset(dataset_raw)
validate_preference_dataset(dataset_pairs)


# ── Save to disk ──────────────────────────────────────────────────────────────
# Save as JSON (human-readable for debugging) or as HF Dataset (efficient for training)
dataset_raw.to_json("preference_data_raw.jsonl")
dataset_raw.save_to_disk("preference_data_hf")
print("Saved datasets to disk.")
```

---

## Diagrams

![RLHF vs DPO Pipeline](../../assets/part5-rlhf-dpo-pipeline.svg)

The diagram above illustrates the structural difference between the three-stage RLHF pipeline (SFT → Reward Model → PPO) and the single-stage DPO pipeline. In RLHF, the reward model is an explicit separate neural network; in DPO, the reward is implicitly encoded in the log-ratio of the policy and reference model probabilities. GRPO is shown as a variant of RLHF that replaces the value network with a group-mean baseline computed from sampled responses.

---

## Best Practices & How to Improve

### Preference Data Quality

The quality of the preference dataset is the single most important factor in alignment success. All the mathematical elegance of DPO or PPO cannot compensate for noisy, inconsistent, or biased preference labels.

**Annotator agreement.** Compute inter-annotator agreement (Cohen's kappa or Krippendorff's alpha) across preference pairs before training. Pairs with low agreement ($\kappa < 0.4$) should be filtered out or re-annotated. Low-agreement examples add noise to the loss and can destabilize training.

**Preference strength weighting.** Not all preferences are equally informative. A dataset where all pairs have marginal preferences (e.g., scores of 3.5 vs 3.6 on a 5-point scale) will train a weak reward model. Aim for a distribution that includes both clear-cut and borderline preferences. Some implementations weight the DPO loss by the confidence margin $|s_w - s_l|$ to emphasize high-confidence pairs.

**Coverage across task types.** Ensure the preference dataset covers the diversity of prompts the deployed model will face. A model aligned only on factual QA preferences will exhibit poor alignment on creative writing, code, or refusal prompts.

**Data poisoning risks.** Adversaries can introduce subtly flawed "chosen" responses (plausible-looking but subtly harmful or incorrect) that shift the policy in undesirable directions. Employ adversarial review of preference data before training. Consider filtering by perplexity under the reference model: responses that are extremely unlikely under $\pi_\mathrm{ref}$ may be outliers worth inspecting.

### KL Coefficient ($\beta$) Tuning

The KL penalty coefficient $\beta$ is arguably the most important hyperparameter in alignment training.

- **Too small $\beta$:** The policy drifts far from $\pi_\mathrm{ref}$, enters a region where the reward model has no coverage, and reward hacking begins. Monitor $\mathrm{KL}(\pi_\theta \| \pi_\mathrm{ref})$ during training; values above 10-20 nats are typically problematic.
- **Too large $\beta$:** The policy barely moves from $\pi_\mathrm{ref}$; alignment is ineffective. The trained model is essentially the SFT model.

A good starting point is $\beta \in [0.05, 0.2]$ for DPO. For PPO, $\beta$ (sometimes called `kl_coef`) is often set between 0.01 and 0.1, with adaptive adjustment based on whether the KL has grown too large.

**Adaptive KL control (in PPO):** The `transformers` and TRL implementations support an adaptive KL controller that increases $\beta$ when $\mathrm{KL}(\pi_\theta \| \pi_\mathrm{ref})$ exceeds a target value and decreases it when below. This stabilizes training without manual tuning.

### Reward Hacking Detection

Reward hacking manifests when the policy finds modes of the output distribution that score highly on the reward model but are qualitatively poor when evaluated by humans. Common symptoms include:

- **Length inflation:** Responses grow longer and longer because the reward model was inadvertently trained on data where length correlated with quality. Use SimPO's length normalization or explicitly filter the reward model training data for length-quality confounds.
- **Sycophancy:** The model learns to validate user beliefs regardless of factual accuracy, because human raters tend to prefer flattering responses. Include adversarial preference pairs in training where factually correct but disagreeable responses are labeled as preferred.
- **Mode repetition:** The policy degenerates to repeating a small set of high-reward response templates. Monitor diversity via Self-BLEU or distinct n-gram metrics during training.

### Iterative DPO (Online DPO)

Standard DPO uses a fixed offline dataset. This means the policy is trained on preferences generated by a different (or earlier) policy, creating a distribution mismatch. Iterative (online) DPO closes this gap:

1. Train initial $\pi_\theta^{(0)}$ with DPO on the offline dataset.
2. Sample new responses from $\pi_\theta^{(0)}$ for a held-out set of prompts.
3. Have humans or an AI judge label preferences among the new responses.
4. Add the new preference pairs to the dataset and train $\pi_\theta^{(1)}$.
5. Repeat.

Each iteration improves the quality of the preference data because it targets the current policy's failure modes, not the original model's. This approach, sometimes called **online DPO** or **RAFT** (Reward rAnked Fine-Tuning), has shown consistent improvements over single-shot DPO.

### Mixing SFT and Preference Data

Pure DPO training without any SFT signal can cause the model to forget knowledge or writing style from the SFT phase. It is common practice to:

1. Add an SFT loss term on the chosen responses alongside the DPO loss:

$$
\mathcal{L}_\mathrm{total}(\theta) = \mathcal{L}_\mathrm{DPO}(\theta) + \alpha \cdot \mathcal{L}_\mathrm{SFT}(\theta)
$$

where $\alpha \in [0.1, 1.0]$ controls the relative weight. This is similar in spirit to ORPO.

2. Interleave SFT batches with DPO batches during training.
3. Use a SFT warm-up phase (a few hundred steps of SFT on chosen responses) before switching to pure DPO.

### Evaluation

Never rely solely on the reward model score to assess alignment quality. The reward model is finite and can be fooled. Use external benchmarks:

- **MT-Bench (Zheng et al., 2023):** 80 multi-turn questions across 8 categories (writing, reasoning, coding, etc.), graded by GPT-4 on a 1-10 scale. A score above 7.5 is strong for 7B models.
- **AlpacaEval 2.0 (Li et al., 2023):** Win-rate against GPT-4-Turbo as a reference, evaluated by a GPT-4 judge. The Length-controlled (LC) variant penalizes length inflation.
- **Arena-Hard (Chiang et al., 2024):** 500 technical problem-solving questions evaluated by GPT-4, designed to have high discriminative power between top models.
- **Human evaluation (gold standard):** Blind A/B comparisons by domain experts for production deployments.

### Length Bias

Both reward models and LLM judges tend to prefer longer responses, all else equal. This creates a systematic bias in alignment. Mitigations:

- Explicitly add short high-quality responses and long low-quality responses to the preference dataset to decorrelate length and quality.
- Use the length-controlled AlpacaEval metric during evaluation.
- Apply SimPO's length normalization in the training objective.
- Audit the reward model for length correlation: regress scores on response length and verify the $R^2$ is low.

### Over-Optimization of the Reward Model

Gao et al. (2022) showed that over-optimizing against a proxy reward model (the trained $r_\phi$) leads to degradation on the true human reward. This is Goodhart's Law: when a measure becomes a target, it ceases to be a good measure. The optimal policy $\pi^*$ under the proxy reward is not the optimal policy under the true reward.

Mitigations:
- **Early stopping based on held-out preference accuracy** rather than reward model score.
- **Reward model ensembles:** Train $M$ independent reward models $\{r_{\phi_1}, \ldots, r_{\phi_M}\}$ and use their minimum or mean to reduce exploitation of any single model's weaknesses.
- **Conservative KL bounds:** Set $\beta$ to keep $\mathrm{KL}(\pi_\theta \| \pi_\mathrm{ref}) < K_\mathrm{max}$ for some budget $K_\mathrm{max}$ determined empirically.

---

## Common Pitfalls & Debugging

### Reward Hacking Symptoms

**Symptom:** Reward model score keeps increasing during training but MT-Bench score plateaus or decreases.
**Cause:** The policy has learned to exploit the reward model's blind spots.
**Fix:** Reduce training steps, increase $\beta$, add reward model ensembling, switch to iterative DPO with fresh preference labels.

**Symptom:** Response length increases monotonically during training.
**Cause:** Length-quality correlation in the reward model training data.
**Fix:** Use SimPO length normalization; audit reward model for length bias; add explicit length constraints in the reward shaping.

### KL Collapse

**Symptom:** During PPO training, $\mathrm{KL}(\pi_\theta \| \pi_\mathrm{ref})$ suddenly spikes to very large values (> 50 nats) and the policy starts generating degenerate outputs.
**Cause:** $\beta$ is too small or the reward model's range is too large relative to the KL penalty.
**Fix:** Enable adaptive KL control; increase $\beta$; clip the reward signal to a bounded range (e.g., $[-10, 10]$) before adding the KL penalty.

### Mode Collapse in PPO

**Symptom:** The policy generates only a few distinct responses regardless of the prompt; output diversity collapses.
**Cause:** PPO over-exploits a small region of the reward surface. Often exacerbated by a small effective batch size.
**Fix:** Add entropy bonus to the PPO objective: $\mathcal{J}_\mathrm{entropy} = \mathcal{J}_\mathrm{PPO} + \lambda_\mathrm{ent} \cdot H(\pi_\theta)$ where $H$ is entropy. Increase the KL penalty $\beta$.

### Chosen/Rejected Formatting Bugs

**Symptom:** DPO loss does not decrease; chosen and rejected rewards are nearly identical throughout training.
**Root cause (common):** The `loss_mask` incorrectly masks the prompt tokens in chosen but not in rejected (or vice versa), causing the model to learn on prompt tokens rather than response tokens.
**Debugging steps:**
1. Print the decoded tokens at masked positions and verify they are response tokens only.
2. Verify that `chosen_labels[loss_mask == 0]` are all prompt tokens.
3. Check that padding tokens are masked (not included in the log-prob sum).

**Symptom:** Chosen and rejected log-probs are very similar and neither changes.
**Root cause:** The chosen and rejected responses in the dataset were accidentally swapped or the responses are too similar. Compute string edit distance between chosen and rejected and verify a non-trivial difference.

### Reference Model Not Frozen

**Symptom:** DPO training appears to work but the aligned model is indistinguishable from the SFT model (zero reward margin improvement).
**Root cause:** The reference model was accidentally included in the optimizer and its parameters are being updated along with the policy. As the reference model tracks the policy, the log-ratio $\log \frac{\pi_\theta(y|x)}{\pi_\mathrm{ref}(y|x)} \approx 0$ throughout training, so the loss gradient is near zero.
**Fix:** Explicitly verify that the reference model is in `eval()` mode and call `ref_model.requires_grad_(False)` before training.

### Learning Rate Too High for DPO

**Symptom:** DPO loss drops very fast for the first 100 steps then spikes and becomes NaN.
**Root cause:** DPO is a supervised loss applied directly on logits; large learning rates can cause catastrophic forgetting of the language modeling ability and numerical instabilities.
**Fix:** DPO typically requires learning rates in the range $10^{-7}$ to $5 \times 10^{-6}$ — much smaller than SFT learning rates ($10^{-5}$ to $10^{-4}$). Use a cosine schedule with 5-10% warmup.

### Dataset Contamination

**Symptom:** Alignment benchmark scores are unusually high; human evaluators report that the model seems to "know" test questions.
**Root cause:** Preference training data contains rephrased versions of benchmark questions, or benchmark responses were used as "chosen" examples.
**Fix:** Before training, run n-gram overlap (with $n \geq 8$) between the training preference dataset and all evaluation benchmarks (MT-Bench, AlpacaEval, Arena-Hard). Remove any matches. For internal preference data, use a held-out test split that is never touched during data creation.

### Reference Log-Prob Pre-computation

**Efficiency tip:** In DPO training, the reference model log-probabilities $\log \pi_\mathrm{ref}(y|x)$ are fixed (the reference model is frozen). It is wasteful to run a full forward pass through the reference model on every training step. Best practice is to **pre-compute and cache** all reference log-probs before training begins and store them in the dataset. This reduces per-step compute cost by approximately 50% when the reference and policy models are the same size.

---

## 2026 State of the Art

*All model names, benchmark scores, and version numbers are mid-2026 snapshots.*

### Flagship Models and Their Alignment Approaches

| Model | Developer | Alignment method | Notes |
|-------|-----------|-----------------|-------|
| GPT-4o | OpenAI | Multi-stage RLHF + RLAIF | Constitutional-style AI critic in the loop; reward model ensembles; iterative preference data collection |
| Claude 3.5 Sonnet | Anthropic | Multi-stage RLHF + Constitutional AI | CAI v2; AI-generated preference data at scale; extensive red-teaming pipeline |
| Claude Opus 4 | Anthropic | Multi-stage RLHF + CAI v2 | Frontier safety with expanded context; Constitutional AI with updated principle set |
| Llama 3.1 (8B/70B/405B) | Meta | SFT + DPO | Publicly documented use of DPO; preference data collected via human annotation + synthetic generation |
| Gemini 1.5 Pro | Google DeepMind | RLHF + RLAIF | AI-feedback at scale; reward model trained on pairwise comparisons across modalities |
| DeepSeek-R1 | DeepSeek AI | GRPO (reasoning stage) | GRPO drives chain-of-thought reasoning via group-normalized advantages; no critic network |
| Qwen2.5-72B-Instruct | Alibaba | DPO + iterative online DPO | Online preference data collection from model outputs |
| Mistral Large 2 | Mistral AI | SFT + DPO | European-developed model using offline DPO |

### Mid-2026 Trends

**Online DPO is replacing offline DPO.** The gap between offline DPO (fixed preference dataset) and online DPO (preference pairs generated from the current policy) has been shown to be significant at scale. Most frontier labs are running continuous preference-data pipelines where the model generates responses, an AI judge ranks them, and new preference pairs are added weekly.

**RLAIF and Constitutional AI v2.** Human annotation has become a bottleneck. Constitutional AI v2 (the version used in Claude 3.5+) employs a multi-level constitution with hundreds of principles, an AI red-teamer that generates adversarial prompts, and a separate AI evaluator that scores responses against the constitution. This pipeline reduces human annotation needs by an estimated 80% for routine tasks.

**Reward model ensembles.** Single reward models are increasingly recognized as fragile. Production systems typically use ensembles of 3-7 reward models trained on different subsets of the preference data, with disagreement used as an uncertainty signal. High-uncertainty pairs are routed to human reviewers.

**Process Reward Models (PRMs).** For reasoning tasks, outcome reward models (which score only the final answer) are being supplemented or replaced by PRMs (Lightman et al., 2023) that score intermediate reasoning steps. PRMs provide denser feedback and better credit assignment for multi-step problems. DeepSeek-R1's GRPO stage uses a rule-based outcome reward (1 for correct answer, 0 for incorrect) rather than a learned RM, showing that simple verifiable rewards suffice for mathematical reasoning.

**Safety-specific alignment.** Models trained for safety-critical applications use additional alignment stages targeting specific harm categories (biosecurity, CSAM, cyberweapons). These stages use specially constructed preference datasets with adversarially generated prompts and are kept separate from the general helpfulness alignment pipeline.

**Evaluation ecosystem maturation.** As of mid-2026, the LM-Arena leaderboard (formerly Chatbot Arena) has accumulated over 5 million human pairwise comparisons and is considered the gold standard for chat model rankings. MT-Bench and AlpacaEval remain widely used for automated evaluation. However, concerns about LLM-judge bias (length preference, familiarity with training data) have spurred research into adversarial evaluation protocols.

**GRPO in reasoning models.** The success of DeepSeek-R1's GRPO-trained reasoning traces has validated the importance of on-policy RL for mathematical and logical reasoning. As of mid-2026, multiple open-source and proprietary labs have reported reproducing DeepSeek-R1-style reasoning chains using GRPO with as few as 7B parameters, given sufficient compute and a high-quality verifiable reward signal.

---

## Hands-On Exercise

### Exercise 1: Implement DPO Loss and Verify Gradient Direction

**Objective:** Implement the DPO loss function from scratch and verify that the gradient has the correct direction — specifically, that after one gradient step, the log-probability of the chosen response increases relative to the reference and the log-probability of the rejected response decreases.

**Steps:**

1. Implement `compute_sequence_logprob` and `dpo_loss` as shown in Code Block 1 above.

2. Construct a minimal test case:
   - Create a small vocabulary (size 10) and a short sequence (length 5).
   - Initialize a randomly parameterized linear model $f_\theta: \mathbb{R}^d \to \mathbb{R}^{|V|}$ as your "policy."
   - Set the reference model as an identical copy of the policy (frozen).
   - Define `chosen_labels = [1, 2, 3, 4]` and `rejected_labels = [5, 6, 7, 8]`.

3. Compute the DPO loss and take one gradient step.

4. After the step, re-compute:
   - $\log \pi_\theta(y_w \mid x) - \log \pi_\mathrm{ref}(y_w \mid x)$ (should have *increased*)
   - $\log \pi_\theta(y_l \mid x) - \log \pi_\mathrm{ref}(y_l \mid x)$ (should have *decreased*)

5. Verify that the reward margin $h_\theta(x, y_w, y_l)$ increased after the step.

**Expected outcome:** The DPO update should increase the probability of the chosen response relative to the reference and decrease the probability of the rejected response relative to the reference.

---

### Exercise 2: Train a Toy Reward Model on a Preference Dataset

**Objective:** Train a minimal reward model using the Bradley-Terry loss on a synthetic preference dataset and verify that it assigns higher scores to preferred responses.

**Steps:**

1. Create a synthetic dataset: for 100 prompts, generate a "good" response (e.g., a longer, more informative string) and a "bad" response (e.g., a shorter, less informative string). Use rule-based quality: `quality(response) = len(response) / 100 + 0.1 * response.count(' ')`.

2. Implement a simple reward model: a two-layer MLP that takes a fixed-dimension embedding of the response (use bag-of-characters or a pretrained embedding model) and outputs a scalar.

3. Train with the Bradley-Terry loss:
   ```python
   loss = -F.logsigmoid(r_w - r_l).mean()
   ```

4. Evaluate on a held-out test set: measure the pairwise ranking accuracy:
   ```
   accuracy = mean(r_phi(x, y_w) > r_phi(x, y_l))
   ```
   A random model should achieve 50%. A well-trained model on this synthetic task should achieve > 90%.

5. **Bonus:** Intentionally over-optimize the policy against the reward model (run greedy search to find the highest-scoring output in your vocabulary). Observe reward hacking: the highest-scoring output should be a string of the most common character repeated, not a genuine high-quality response.

---

### Exercise 3: Compare DPO vs SFT on a Preference Benchmark

**Objective:** Fine-tune a small model (GPT-2 or similar) with SFT only and with DPO, and compare their performance on a held-out preference benchmark using an automated judge.

**Steps:**

1. Download the `Anthropic/hh-rlhf` dataset from HuggingFace Hub (contains human preference data for helpfulness and harmlessness). Split into train (90%) and test (10%).

2. Fine-tune the SFT baseline: train GPT-2 with cross-entropy loss on the "chosen" responses from the training set only.

3. Fine-tune the DPO model: starting from the SFT baseline, run DPO training using the TRL DPOTrainer (Code Block 2) with `beta=0.1`, `learning_rate=5e-7`, `num_train_epochs=3`.

4. Evaluate both models on the test set using the automated pairwise win rate:
   - For each test prompt, generate a response from the SFT model and the DPO model.
   - Use GPT-4 (or a local judge model) to compare them and pick the preferred one.
   - Report the DPO win-rate over SFT.

5. Analyze failure cases: find 10 examples where SFT outperformed DPO. What patterns do you observe? (Common finding: SFT is sometimes more fluent; DPO is more conservative about harmful outputs.)

**Expected outcome:** DPO should outperform SFT on preference win rate by 5-15 percentage points on the Anthropic HH dataset with default hyperparameters.

---

## Further Reading

- Ouyang, L., Wu, J., Jiang, X., et al. "Training language models to follow instructions with human feedback." *NeurIPS 2022*. arXiv:2203.02155. The InstructGPT paper; introduces the three-stage RLHF pipeline.

- Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." *NeurIPS 2023*. arXiv:2305.18290. The DPO paper; full derivation of the closed-form policy and the DPO loss.

- Shao, Z., Wang, P., Zhu, Q., et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300. Introduces GRPO and demonstrates its effectiveness for mathematical reasoning.

- Bai, Y., Jones, A., Ndousse, K., et al. "Constitutional AI: Harmlessness from AI Feedback." *Anthropic Technical Report, 2022*. arXiv:2212.08073. Introduces Constitutional AI and RLAIF.

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. "Proximal Policy Optimization Algorithms." arXiv:1707.06347. The PPO paper; describes the clipped surrogate objective used in RLHF stage 3.

- Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., & Kiela, D. "KTO: Model Alignment as Prospect Theoretic Optimization." arXiv:2402.01306. Introduces KTO and the prospect-theory framing of alignment.

- Gao, L., Biderman, S., Black, S., et al. "Scaling Laws for Reward Model Overoptimization." *ICLR 2023*. Empirically characterizes the over-optimization phenomenon under the Bradley-Terry model.

- Meng, Y., Xia, M., & Chen, D. "SimPO: Simple Preference Optimization with a Reference-Free Reward." arXiv:2405.14734. Introduces length-normalized reference-free preference optimization.

- Hong, J., Lee, N., & Thorne, J. "ORPO: Monolithic Preference Optimization without Reference Model." arXiv:2403.07691. Introduces ORPO.

- Zheng, L., Chiang, W. L., Sheng, Y., et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." *NeurIPS 2023*. Introduces MT-Bench and the LLM-as-judge paradigm.

---

## Related Topics

- [§5.3 Supervised Fine-Tuning](03-supervised-fine-tuning.md)
- [§5.5 Reasoning & Test-Time Compute](05-reasoning-test-time-compute.md)
- [Part 8: Safety & Frontier Models](../part-8-safety-frontier/README.md)
