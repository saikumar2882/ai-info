# 8.4 Frontier Directions (2026 and Beyond)

> [← Part 8 index](README.md) · [Course home](../README.md)

**TL;DR.** The frontier as of mid-2026 has shifted from "can models do X?" to "can we make models do X reliably, cheaply, safely, and autonomously?" The defining themes are: agents executing long-horizon tasks (reliability and safety remain unsolved), test-time compute scaling (think-longer as a primary capability axis), native multimodality, efficiency through MoE and quantization, and interpretability and governance maturing from research toward production. Frontier closed models converge on benchmarks; competition shifts to tooling, ecosystem, and agentic reliability. Strong open-weight models close the gap every quarter. Knowing the trajectory helps you invest learning time wisely.

> **Warning:** This is a mid-2026 snapshot. The frontier moves monthly. Treat specific model names and benchmark numbers as reference points, not permanent facts. Track primary sources — lab technical reports, arXiv `cs.CL`/`cs.LG`, model cards.

## Definition

**Frontier AI** refers to the leading edge of AI capability — models and systems at the boundary of what current techniques can achieve, typically requiring the largest compute budgets and the most advanced research.

**Agentic AI** refers to systems that pursue goals over multiple steps, use tools, and make decisions in dynamic environments — as opposed to single-turn question-answering.

**World models** are learned simulators of how an environment transitions given actions, enabling planning without executing real actions.

**Continual learning** is the ability to learn from new data over time without catastrophically forgetting previously learned knowledge.

## Intuition

Imagine the history of aviation: early planes barely flew; then reliability became the problem; then fuel efficiency; then automation; now the challenge is full autonomy (self-driving aircraft) and safety certification. LLMs have followed a similar arc compressed into a few years.

We are now in the "reliability and automation" phase: models can do impressive things, but making them do those things correctly on every query, in every context, without human supervision, is the hard part. The next frontier — agentic autonomy — is roughly analogous to self-flying aircraft: possible in controlled settings, still risky in the real world, and requiring new safety frameworks.

Test-time compute scaling is a new insight: instead of always making bigger models, you can make smarter ones by letting them "think longer" — generating many candidate solutions, checking them, backtracking, and selecting the best. This is analogous to giving a chess engine more time to search rather than making it faster at each move.

## The Math

### Test-Time Compute: Sampling + Verification

The simplest test-time scaling method is **Best-of-N sampling**: generate $N$ completions from a policy $\pi$ and select the best by a verifier $V$:

$$y^* = \arg\max_{y_1,\ldots,y_N \sim \pi} V(y_i)$$

If each completion has probability $p$ of being correct, the probability that at least one is correct after $N$ samples is:

$$P(\text{at least one correct}) = 1 - (1-p)^N$$

For $p = 0.1$ and $N = 100$: $P = 1 - 0.9^{100} \approx 0.99997$. The key insight: with a reliable verifier (e.g., a unit-test runner for code, a proof checker for math), you can achieve high reliability on hard problems by sampling many times and checking — even if each individual attempt is unlikely to succeed.

### Process Reward Models (PRMs)

A process reward model scores individual reasoning *steps*, not just final answers. For a chain-of-thought trace $r = (s_1, s_2, \ldots, s_T, a)$ where $s_i$ are reasoning steps and $a$ is the final answer:

$$V_\text{PRM}(r) = \prod_{t=1}^T P(\text{step}_t \text{ is correct} \mid s_1,\ldots,s_t)$$

or equivalently, using the minimum step probability (pessimistic aggregation):

$$V_\text{PRM}(r) = \min_{t} P(\text{correct}_t \mid s_1,\ldots,s_t)$$

PRMs allow **early termination** of bad reasoning chains (saving compute) and **credit assignment** during RL training. OpenAI's o3, DeepSeek-R1, and Gemini Thinking all use PRM-style training.

### Monte Carlo Tree Search for Language Models

For reasoning tasks with verifiable outcomes, MCTS can be applied:

$$\text{UCB}(n) = \frac{W(n)}{N(n)} + c\sqrt{\frac{\ln N(\text{parent}(n))}{N(n)}}$$

where $W(n)$ is total value accumulated through node $n$, $N(n)$ is visit count, and $c$ controls exploration-exploitation tradeoff. In the LLM setting: tree nodes are reasoning states (partial responses), edges are generation steps, and leaf values come from a PRM or outcome verifier. AlphaCode 2 and similar systems use MCTS-like search at inference time.

### Long Context: Memory Hierarchy

The challenge of very long contexts ($>1$M tokens) can be modeled as a hierarchy:

$$\text{Context cost} = O(n^2) \text{ (attention)} \quad \text{vs.} \quad \text{retrieval cost} = O(1) + O(k) \text{ (vector search + rerank)}$$

The crossover point where retrieval is cheaper than full attention depends on hardware and model size. As context windows grow (Llama 4 Scout: 10M tokens), the optimal strategy shifts from always-retrieve toward sometimes-stuff — but attention FLOPs still scale quadratically, so the economics change slowly.

**Context compaction** (used in Claude's extended thinking): periodically summarize and compress the context, replacing old tokens with a summary, to keep the effective context bounded. This introduces a lossy compression tradeoff.

### MoE Scaling Laws

For Mixture-of-Experts with $E$ experts and $k$ active per token:

$$\text{FLOPs/token} = k/E \cdot \text{FLOPs}_\text{dense}$$

But to match a dense model's quality, the MoE model needs roughly $E/k$ more total parameters (distributed across experts). The "upcycling efficiency" — quality per active FLOP — is approximately:

$$\text{MoE quality gain} \approx \log(E/k)$$

(empirical result, not derived). For $E=8, k=2$: active FLOPs = 25% of equivalent dense, with ~15-20% quality improvement. This is why MoE is the dominant architecture for scaling at the frontier.

### Synthetic Data and Model Collapse

When models train on their own outputs, the data distribution can collapse toward the model's prior (Shumailov et al. 2024 — "Model Collapse"). For each generation of training on synthetic data, the variance of the output distribution contracts:

$$\sigma^2_{t+1} \approx \sigma^2_t - \frac{(\sigma^2_t)^2}{n_t \sigma^2_0}$$

where $n_t$ is the synthetic sample count and $\sigma^2_0$ is the true data variance. In practice: collapse is mitigated by (a) always including original human data, (b) using verifiable signals (test passing, ground truth) to filter synthetic data, (c) diversity-enforcing sampling strategies.

## Code

```python
"""
Frontier Techniques: Sampling, Verification, and Agentic Patterns
==================================================================
Runnable demonstrations of test-time compute, tool use, and agent loops.
"""

import asyncio
import json
import random
import time
from typing import Callable, Optional
from dataclasses import dataclass, field


# ── 1. Best-of-N Sampling with a Verifier ────────────────────────────────────

def best_of_n_sampling(
    generate_fn: Callable[[str], str],   # LLM generate function
    verify_fn: Callable[[str, str], float],  # returns quality score in [0,1]
    prompt: str,
    n: int = 8,
    temperature: float = 0.7,
) -> tuple[str, float, list[float]]:
    """
    Generate N independent completions and return the one with
    the highest verifier score. The verifier is the key component
    — must be reliable and cheap relative to generation.
    """
    candidates = []
    scores = []

    for _ in range(n):
        response = generate_fn(prompt)  # in production: call LLM API with temperature
        score = verify_fn(prompt, response)
        candidates.append(response)
        scores.append(score)

    best_idx = max(range(n), key=lambda i: scores[i])
    return candidates[best_idx], scores[best_idx], scores


def code_verifier(prompt: str, response: str) -> float:
    """
    Example verifier: run the generated code and score by test-pass rate.
    In production this runs in a sandbox (Docker, E2B, etc.).
    """
    # Extract code from response (simplified)
    import re
    code_match = re.search(r"```python\n(.*?)```", response, re.DOTALL)
    if not code_match:
        return 0.0

    code = code_match.group(1)
    # Run tests (pseudocode — never exec() untrusted code directly!)
    # result = sandbox.run(code, tests)
    # return result.pass_rate
    return random.random()  # placeholder


# ── 2. Simple ReAct Agent Loop ────────────────────────────────────────────────

@dataclass
class AgentStep:
    thought: str
    action: Optional[str]
    action_input: Optional[dict]
    observation: Optional[str]


@dataclass
class AgentTrace:
    goal: str
    steps: list[AgentStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    success: bool = False


class ReActAgent:
    """
    Minimal ReAct (Yao et al. 2022) agent loop.
    Alternates: Think → Act → Observe → Think → ...
    """
    def __init__(
        self,
        llm_fn: Callable[[str], str],
        tools: dict[str, Callable],
        max_steps: int = 10,
    ):
        self.llm_fn = llm_fn
        self.tools = tools
        self.max_steps = max_steps

    def _build_prompt(self, goal: str, trace: AgentTrace) -> str:
        tool_descs = "\n".join(
            f"- {name}: {fn.__doc__ or 'no description'}"
            for name, fn in self.tools.items()
        )
        history = ""
        for step in trace.steps:
            history += f"\nThought: {step.thought}"
            if step.action:
                history += f"\nAction: {step.action}({json.dumps(step.action_input)})"
                history += f"\nObservation: {step.observation}"

        return f"""You are an agent. Available tools:
{tool_descs}

Goal: {goal}
{history}

Next thought (then either Action: tool_name({{...}}) or Answer: final answer):"""

    def run(self, goal: str) -> AgentTrace:
        trace = AgentTrace(goal=goal)

        for step_num in range(self.max_steps):
            prompt = self._build_prompt(goal, trace)
            response = self.llm_fn(prompt)

            # Parse response (simplified — real agents use structured output)
            step = AgentStep(thought="", action=None, action_input=None, observation=None)

            if "Answer:" in response:
                step.thought = response.split("Answer:")[0].replace("Thought:", "").strip()
                trace.final_answer = response.split("Answer:")[1].strip()
                trace.success = True
                trace.steps.append(step)
                break

            elif "Action:" in response:
                parts = response.split("Action:")
                step.thought = parts[0].replace("Thought:", "").strip()
                action_str = parts[1].strip()

                # Parse: tool_name({"arg": "val"})
                try:
                    import re
                    m = re.match(r"(\w+)\((\{.*?\})\)", action_str, re.DOTALL)
                    if m:
                        step.action = m.group(1)
                        step.action_input = json.loads(m.group(2))
                    else:
                        step.action = action_str.split("(")[0].strip()
                        step.action_input = {}

                    # Execute tool (with security checks in production)
                    if step.action in self.tools:
                        try:
                            result = self.tools[step.action](**(step.action_input or {}))
                            step.observation = str(result)
                        except Exception as e:
                            step.observation = f"Error: {e}"
                    else:
                        step.observation = f"Unknown tool: {step.action}"

                except Exception as e:
                    step.observation = f"Parse error: {e}"

            else:
                step.thought = response
                step.observation = "No action taken."

            trace.steps.append(step)

        return trace


# ── 3. Async Parallel Agent Calls ─────────────────────────────────────────────

async def parallel_research(
    llm_async_fn: Callable[[str], asyncio.coroutines],
    subtasks: list[str],
) -> list[str]:
    """
    Fan out multiple research subtasks to parallel LLM calls,
    then aggregate. Pattern: decompose → parallel-execute → synthesize.
    """
    tasks = [llm_async_fn(subtask) for subtask in subtasks]
    results = await asyncio.gather(*tasks)
    return list(results)


async def mock_llm_async(prompt: str) -> str:
    """Mock async LLM call with simulated latency."""
    await asyncio.sleep(random.uniform(0.1, 0.3))  # simulate network
    return f"Result for: {prompt[:40]}..."


async def demo_parallel():
    subtasks = [
        "Summarize the latest RLHF research",
        "What are the top open-source VLMs in 2026?",
        "What efficiency techniques are used in frontier models?",
    ]
    start = time.monotonic()
    results = await parallel_research(mock_llm_async, subtasks)
    elapsed = time.monotonic() - start
    print(f"\n=== Parallel Research ({len(subtasks)} tasks, {elapsed:.2f}s) ===")
    for task, result in zip(subtasks, results):
        print(f"  Task: {task[:50]}")
        print(f"  Result: {result}")


# ── 4. Continual Learning: Simple Catastrophic Forgetting Demo ────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F


def demonstrate_catastrophic_forgetting():
    """
    Show how sequential task learning without replay leads to forgetting.
    Solution: Elastic Weight Consolidation (EWC) or replay buffers.
    """
    torch.manual_seed(42)

    # Tiny network
    net = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
    opt = torch.optim.SGD(net.parameters(), lr=0.1)

    # Task A: classify random data into 2 classes
    X_a = torch.randn(200, 10)
    y_a = (X_a.sum(dim=1) > 0).long()

    # Train on Task A
    for _ in range(50):
        opt.zero_grad()
        loss = F.cross_entropy(net(X_a), y_a)
        loss.backward()
        opt.step()

    acc_a_before = (net(X_a).argmax(1) == y_a).float().mean().item()
    print(f"Task A accuracy after training on A: {acc_a_before:.3f}")

    # Task B: different distribution
    X_b = torch.randn(200, 10) + 2.0   # shifted distribution
    y_b = (X_b.mean(dim=1) > 2.0).long()

    # Train on Task B — this overwrites Task A knowledge
    for _ in range(50):
        opt.zero_grad()
        loss = F.cross_entropy(net(X_b), y_b)
        loss.backward()
        opt.step()

    acc_a_after = (net(X_a).argmax(1) == y_a).float().mean().item()
    acc_b_after = (net(X_b).argmax(1) == y_b).float().mean().item()
    print(f"Task A accuracy after training on B (FORGETTING): {acc_a_after:.3f}")
    print(f"Task B accuracy after training on B: {acc_b_after:.3f}")
    print(f"Forgetting magnitude: {acc_a_before - acc_a_after:.3f}")
    print("\nMitigation strategies:")
    print("  - Replay buffer: mix old task data into Task B training")
    print("  - EWC: penalize weight changes for parameters important to Task A")
    print("  - LoRA adapters per task: keep base model frozen, learn task-specific adapters")
    return acc_a_before, acc_a_after


# ── 5. MoE Routing Sketch ─────────────────────────────────────────────────────

class MoELayer(nn.Module):
    """
    Minimal Mixture-of-Experts layer (sparse routing).
    Each token routes to the top-k experts.
    """
    def __init__(self, d_model: int = 512, n_experts: int = 8, k: int = 2):
        super().__init__()
        self.n_experts = n_experts
        self.k = k
        # Router: maps token → expert scores
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Experts: each is a small FFN
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Linear(d_model * 4, d_model),
            )
            for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq, d_model)
        B, T, D = x.shape
        x_flat = x.view(B * T, D)

        # Router softmax
        router_logits = self.router(x_flat)                   # (B*T, n_experts)
        router_probs = F.softmax(router_logits, dim=-1)

        # Select top-k experts
        topk_probs, topk_ids = router_probs.topk(self.k, dim=-1)  # (B*T, k)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # normalize

        # Dispatch to experts and aggregate
        output = torch.zeros_like(x_flat)
        for i in range(self.k):
            for expert_idx in range(self.n_experts):
                # Tokens assigned to this expert in this slot
                mask = topk_ids[:, i] == expert_idx
                if mask.any():
                    tokens = x_flat[mask]
                    expert_out = self.experts[expert_idx](tokens)
                    output[mask] += topk_probs[mask, i].unsqueeze(-1) * expert_out

        # Load balancing loss: encourage uniform expert utilization
        # (in practice: auxiliary loss added to training objective)
        router_load = (topk_ids == torch.arange(self.n_experts).unsqueeze(0).unsqueeze(0)).float().mean(0)
        load_balance_loss = self.n_experts * (router_load.pow(2).sum())

        return output.view(B, T, D), load_balance_loss


# ── Main Demo ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Best-of-N Sampling ===")
    mock_llm = lambda p: f"```python\nprint('Hello')\n```"
    best, score, all_scores = best_of_n_sampling(mock_llm, code_verifier, "Write hello world", n=8)
    print(f"Best score: {score:.3f}, all scores: {[f'{s:.2f}' for s in all_scores]}")

    print("\n=== Catastrophic Forgetting Demo ===")
    demonstrate_catastrophic_forgetting()

    print("\n=== MoE Layer ===")
    moe = MoELayer(d_model=64, n_experts=4, k=2)
    x = torch.randn(2, 10, 64)
    out, lb_loss = moe(x)
    print(f"MoE output: {out.shape}, load balance loss: {lb_loss.item():.4f}")

    print("\n=== Parallel Async Research ===")
    asyncio.run(demo_parallel())
```

```python
"""
World Models: Dreamer-style latent planning (conceptual sketch)
==============================================================
Full Dreamer implementation requires significant infrastructure;
this shows the key components conceptually.
"""

import torch
import torch.nn as nn


class RecurrentStateSpaceModel(nn.Module):
    """
    RSSM: the core of the Dreamer world model.
    Maintains a latent state that captures environment dynamics.
    h_t: deterministic recurrent state (GRU)
    z_t: stochastic discrete/continuous state
    """
    def __init__(self, h_dim: int = 256, z_dim: int = 32, action_dim: int = 4, obs_dim: int = 64):
        super().__init__()
        # Recurrent model: h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
        self.gru = nn.GRUCell(z_dim + action_dim, h_dim)
        # Prior: p(z_t | h_t) — predicts next state before seeing observation
        self.prior = nn.Sequential(nn.Linear(h_dim, h_dim), nn.ELU(), nn.Linear(h_dim, z_dim * 2))
        # Posterior: q(z_t | h_t, o_t) — updates state given actual observation
        self.posterior = nn.Sequential(nn.Linear(h_dim + obs_dim, h_dim), nn.ELU(), nn.Linear(h_dim, z_dim * 2))
        # Decoder: reconstruct observation from (h, z)
        self.decoder = nn.Sequential(nn.Linear(h_dim + z_dim, h_dim), nn.ELU(), nn.Linear(h_dim, obs_dim))
        # Reward predictor: r_t = g(h_t, z_t)
        self.reward_head = nn.Sequential(nn.Linear(h_dim + z_dim, h_dim), nn.ELU(), nn.Linear(h_dim, 1))

    def reparameterize(self, mu_logvar: torch.Tensor) -> torch.Tensor:
        """Sample z from N(mu, exp(logvar)) using reparameterization."""
        mu, logvar = mu_logvar.chunk(2, dim=-1)
        std = (0.5 * logvar).exp()
        return mu + std * torch.randn_like(std)

    def imagine_trajectory(
        self,
        h0: torch.Tensor,   # (batch, h_dim) initial recurrent state
        z0: torch.Tensor,   # (batch, z_dim) initial stochastic state
        actions: torch.Tensor,  # (T, batch, action_dim) imagined action sequence
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Roll out the world model in imagination (no real environment needed).
        Returns (imagined_states, imagined_rewards).
        This is how Dreamer trains its actor-critic purely from imagined experience.
        """
        h, z = h0, z0
        rewards = []
        states = [(h, z)]

        for a in actions:
            # Recurrent update
            h = self.gru(torch.cat([z, a], dim=-1), h)
            # Prior: predict next z without observation
            z = self.reparameterize(self.prior(h))
            r = self.reward_head(torch.cat([h, z], dim=-1))
            states.append((h, z))
            rewards.append(r)

        return states, torch.stack(rewards)  # (T, batch, 1)


print("World model sketch loaded. Full Dreamer training requires dm_control / gymnasium.")
```

## Diagrams

![Frontier AI Directions 2026+](../../assets/part8-frontier-directions.svg)

The diagram above maps the seven major frontier directions as of mid-2026: Agentic Systems, Test-Time Compute, Multimodal & Embodied, Efficiency, Safety & Interpretability, Long Context & Memory, and Synthetic Data. Each branch captures the key sub-themes shaping the field.

## Best Practices & How to Improve

### Agentic System Engineering

**1. Design for reliability first, capability second.**
The #1 failure mode of deployed agents is not capability — it's reliability: taking the wrong action, getting stuck in loops, misinterpreting instructions, hallucinating tool calls. Invest heavily in evaluation harnesses (task success rate, loop detection, error recovery) before shipping.

**2. Build explicit evals for your agent, not just your model.**
An agent eval must cover: task success on representative examples, loop/stuck detection, graceful error handling, behavior on adversarial inputs (injected instructions in tool outputs), and latency/cost per task. Use frameworks like AgentBench, GAIA, or WebArena as a starting point.

**3. Implement structured tool call schemas.**
Define every tool with a strict JSON Schema. Use grammar-constrained decoding or structured output mode (OpenAI, Anthropic APIs) to force compliance. Validate tool call parameters before execution — never pass raw LLM strings to execution engines.

**4. Plan for agent cost budgets.**
Agentic tasks can spin up many LLM calls and tool uses. Implement: (a) a step budget (max N tool calls per task), (b) a cost budget (max $X per session), (c) a time budget (max N seconds per step). Surface these to users.

**5. Use A2A and MCP standards for interoperability.**
The Model Context Protocol (MCP, Anthropic) and Agent-to-Agent Protocol (A2A, Google) are becoming de-facto standards for tool interfaces and multi-agent communication. Building on these reduces integration work and allows composability.

### Test-Time Compute

**6. Use Best-of-N sampling for high-stakes single tasks.**
When correctness matters more than latency (batch code generation, document analysis), generate 4–16 completions and select the best. The verifier is the key — use unit tests, rubric-based LLM judges, or ground-truth checkers. Calibrate N to your quality target.

**7. Prefer PRM-guided search for multi-step reasoning.**
For math, science, and complex reasoning tasks, process reward models that score each step outperform final-answer verifiers. Train or use a pretrained PRM; integrate with a beam search or MCTS loop.

**8. Dynamic compute allocation: spend more on hard queries.**
Measure query difficulty (uncertainty, initial confidence score) and allocate more sampling/thinking budget to hard queries. This shifts cost to where it matters without paying for easy queries.

### Efficiency

**9. Use quantization aggressively for inference.**
FP8 is now stable for production inference (NVIDIA H100/H200, AMD MI300). GPTQ/AWQ INT4 is mature for smaller models. Use `bitsandbytes` or `AutoGPTQ` for quick wins. Measure task-specific quality loss — it is often minimal for inference tasks.

**10. Consider SSM or hybrid architectures for long sequences.**
For tasks requiring very long context (100K+ tokens) with linear complexity, Mamba-style SSMs or hybrid Attention+SSM architectures (Jamba, Zamba) offer better throughput at length than pure Transformer. Profile both on your workload.

**11. Distill reasoning models for production.**
Full chain-of-thought reasoning models (DeepSeek-R1, o3) are expensive. Distill their outputs into a smaller student model using the chain-of-thought traces as supervised data. This is now a standard technique for deploying reasoning capability at cost.

### Safety and Governance

**12. Implement tiered capability gates for agents.**
Before deploying an agent: (a) red-team for direct and indirect prompt injection, (b) verify the agent respects its tool permission model under adversarial tool outputs, (c) test irreversible action safeguards, (d) document under which safety framework the system is evaluated.

**13. Track regulatory requirements proactively.**
The EU AI Act (effective 2026) and NIST AI RMF are now active compliance frameworks. Maintain model cards, data sheets, and bias audits as living documents — not one-time artifacts.

### Continual Learning

**14. Use LoRA adapters for continual domain updates.**
Rather than full fine-tuning (which risks catastrophic forgetting), maintain a frozen base model and train new LoRA adapters for each domain update or new task. Compose multiple adapters (LoRA-Hub, MoE-LoRA) for multi-domain deployments.

**15. Include replay data from previous tasks in every fine-tuning run.**
Even a 10% mix of earlier-task data significantly reduces catastrophic forgetting. Use reservoir sampling to maintain a fixed-size replay buffer as training data accumulates.

## Common Pitfalls & Debugging

| Pitfall | Symptom | Fix |
|---|---|---|
| Agent stuck in tool call loops | Agent calls the same tool repeatedly, never terminates | Add loop detection (repeated {tool, args} hashes); implement step budget |
| Best-of-N without verifier quality | Selecting "best" by a bad heuristic adds cost with no quality gain | Evaluate verifier accuracy first on a labeled sample |
| MoE expert collapse | A few experts handle all tokens; others never activate | Add load balancing auxiliary loss; monitor expert utilization |
| Catastrophic forgetting in fine-tuning | Fine-tuned model loses general capability | Use LoRA; include replay data; test general benchmarks after every finetune |
| World model compounding errors | Planning over long horizons fails due to accumulated prediction error | Limit imagination horizon; re-anchor to real observations periodically |
| Quantization quality drop on reasoning | INT4 model makes more reasoning errors than FP16 | Test before deploying; use FP8 instead; keep attention layers in higher precision |
| Cost explosion in agentic tasks | A single task spins up hundreds of LLM calls | Implement step and cost budgets; add circuit breakers |
| Synthetic data loops | Model trained on its own outputs degrades (model collapse) | Always maintain a human-data anchor; use verifiable feedback to filter synthetic data |

## 2026 State of the Art

*Mid-2026 snapshot — verify with primary sources.*

### Frontier Closed Models
- **GPT-5 / GPT-o3** (OpenAI): top reasoning and coding, multimodal-native.
- **Claude Opus 4.5** (Anthropic): top instruction following, long context (1M+), ASL-3 safety framework.
- **Gemini Ultra 2.0** (Google DeepMind): native multimodal (text/image/audio/video), long context.

### Open-Weight Models
- **Llama 4 Scout / Maverick** (Meta, 2025): MoE, natively multimodal, 10M context (Scout), competitive with GPT-4-class.
- **DeepSeek-R2** (DeepSeek): competitive reasoning, open weights, MoE architecture.
- **Qwen 3** (Alibaba): strong multilingual, coding, multimodal variants.
- **Mistral Large 3** (Mistral AI): strong European open model.

### Agents and Infrastructure
- **MCP** (Model Context Protocol, Anthropic) is the dominant open standard for tool interfaces as of mid-2026.
- **A2A** (Agent-to-Agent Protocol, Google) for multi-agent communication.
- **E2B, Modal, Daytona**: leading sandboxed code execution platforms for agents.
- **LangGraph, AutoGen, CrewAI**: leading open-source agent frameworks.

### Reasoning
- **o3, o4-mini** (OpenAI), **DeepSeek-R1/R2** (DeepSeek), **Gemini Thinking** (Google): all use PRM + RL training for step-by-step reasoning.
- Chain-of-thought with verification (run-and-check for code, proof checkers for math) is standard practice.

### Efficiency
- FP8 training and inference is mainstream on H100/H200.
- MoE is the dominant architecture for frontier models.
- **PagedAttention** (vLLM), **FlashAttention 3**, **speculative decoding** are standard inference optimizations.

### Interpretability
- SAE tooling (`sae_lens`, `TransformerLens`) is mature for research use.
- Feature steering and circuit analysis beginning to appear in production audit workflows.
- Anthropic's Responsible Scaling Policy (RSP) and Preparedness Framework gate model releases on interpretability-informed dangerous-capability evals.

### Benchmarks (snapshot, subject to saturation)
- **MMLU** essentially saturated by frontier models (~90%+).
- **GPQA Diamond** (grad-level science): frontier models at ~65–75%.
- **SWE-bench Verified** (software engineering): frontier agents at ~55–70%.
- **MATH** and **AIME**: top reasoning models solve most competition problems.
- **GAIA** (real-world agent tasks): agents still below 60% on hardest tasks (mid-2026).

## Hands-On Exercise

**Exercise 1: Build a Best-of-N code generation pipeline.**
Using any LLM API, generate N=8 completions for 20 coding problems from HumanEval. Score each completion by running the provided unit tests. Measure: (a) pass@1 (probability of first sample passing), (b) best-of-8 pass rate. Plot the quality improvement curve as N varies from 1 to 16. Compute the oracle pass@N to understand the theoretical ceiling.

**Exercise 2: Implement a simple ReAct agent with tool use.**
Wire up the `ReActAgent` class above with 3 real tools: (a) a Wikipedia search API, (b) a calculator, (c) a web search. Test it on 10 multi-step questions from the GAIA benchmark. Measure task success rate and average steps per task. Add loop detection and observe what breaks.

**Exercise 3: Quantize and benchmark an open-weight model.**
Take Llama-3-8B (or equivalent). Quantize to INT4 using AutoGPTQ or bitsandbytes. Benchmark on: (a) MMLU 5-shot accuracy, (b) tokens/second throughput on a single A10G or equivalent. Compare FP16 vs INT4 on both metrics and compute the Pareto frontier (quality vs. speed). Document the accuracy drop by subject category.

## Further Reading

- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (arXiv:2210.03629, 2022)
- Lightman et al., *Let's Verify Step by Step* (PRM, arXiv:2305.20050, 2023)
- Rafailov et al., *Direct Preference Optimization* (arXiv:2305.18290, 2023)
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (arXiv:2501.12948, 2025)
- Shumailov et al., *The Curse of Recursion: Training on Generated Data Makes Models Forget* (Model Collapse, arXiv:2305.17493, 2023)
- Hafner et al., *Mastering Diverse Domains through World Models* (DreamerV3, arXiv:2301.04104, 2023)
- Fedus et al., *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* (arXiv:2101.03961, 2021)
- Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (arXiv:2312.00752, 2023)
- Anthropic Responsible Scaling Policy — [anthropic.com/responsible-scaling-policy](https://www.anthropic.com/responsible-scaling-policy)
- *State of AI Report* (Benaich et al., annual) — [stateof.ai](https://www.stateof.ai)
- Stanford HAI AI Index Report (annual) — [hai.stanford.edu/research/ai-index](https://hai.stanford.edu/research/ai-index)

## Related Topics

- [Safety, Alignment & Interpretability](01-safety-alignment-interpretability.md)
- [Responsible AI & Security](02-responsible-ai-security.md)
- [Multimodal Models](03-multimodal-models.md)
- [Training & Alignment (RLHF, DPO)](../part-5-training-alignment/README.md)
- [LLMOps & Production](../part-7-production-llmops/README.md) — deploying these systems
- [Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — agents and RAG
- [Transformers & Architecture](../part-4-transformers-llms/README.md) — MoE, SSM, long context
