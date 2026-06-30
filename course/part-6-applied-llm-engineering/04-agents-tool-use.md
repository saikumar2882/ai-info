# 6.4 AI Agents & Tool Use

> [← Part 6 index](README.md) · [Course home](../../README.md)

**TL;DR.** An AI agent is an LLM that reasons, selects actions, executes tools, observes results, and loops until a goal is met — rather than answering in a single forward pass. The dominant pattern is **ReAct** (Reason + Act): at each step the model emits a *Thought*, then an *Action* (a structured tool call), receives an *Observation*, and repeats. Frameworks like LangGraph, CrewAI, and the Anthropic Claude Agent SDK raise this loop to production quality by adding state management, checkpointing, multi-agent routing, and human-in-the-loop gates. Agents unlock tasks that no single prompt can solve — web research, multi-step code execution, autonomous data analysis — but they multiply failure modes: hallucinated tool calls, infinite loops, cascading errors, and ballooning cost. Mastering agents means knowing *when not to use them*, designing fault-tolerant tool schemas, and wiring in the right observability from day one.

---

## Definition

An **AI agent** is a software system in which a language model iteratively:

1. Receives a **goal** (system prompt + user task + accumulated context).
2. Produces a **thought** — natural-language reasoning about the current state and next step.
3. Issues an **action** — a structured call to an external tool (search engine, code interpreter, database, API, browser, file system, etc.).
4. Receives an **observation** — the tool's return value, appended to context.
5. Loops back to step 2 until a **stopping condition** fires (goal achieved, max steps exceeded, or explicit `FINAL_ANSWER` token detected).

This distinguishes agents from:

| Pattern | Description | Loop? |
|---|---|---|
| **Single-shot LLM** | One prompt → one response | No |
| **Chain** | Fixed sequence of prompts/transforms | No (deterministic) |
| **Workflow** | Branching but pre-defined graph | No (graph is static) |
| **Agent** | LLM decides next action dynamically | Yes |
| **Multi-agent** | Multiple specialized agents coordinated by a supervisor | Yes (nested) |

The key distinguishing property is **dynamic action selection**: the model — not the programmer — decides which tool to call and with what arguments at runtime.

### Tools vs. Functions vs. MCP

- **Tool** — any callable capability exposed to the LLM (web search, calculator, SQL query, send email).
- **Function calling** — the mechanism by which OpenAI-compatible and Anthropic models emit structured JSON to invoke tools rather than plain text.
- **MCP (Model Context Protocol)** — Anthropic's open standard for packaging tools as discoverable servers; see [Chapter 6.5](05-model-context-protocol.md).

---

## Intuition

Think of a human research analyst tackling the question *"What is the revenue growth rate of the top 5 SaaS companies in 2025?"*

They do **not** answer from memory alone. Instead they:

1. **Think**: "I need current revenue data. I'll search for each company."
2. **Act**: Open browser → search "Salesforce 2025 annual revenue."
3. **Observe**: Page loads → scrape numbers.
4. **Think**: "Got Salesforce. Now Workday. Also need 2024 numbers for growth rate."
5. **Act**: Search again.
6. **Repeat** until all five companies are done.
7. **Think**: "I have everything. Compute growth rates and format answer."
8. **Answer**.

An LLM agent does the exact same thing. The LLM is the analyst's brain; the tools are the browser, calculator, and clipboard. The **context window is the working memory** — every thought and observation accumulates there.

**Why can't a single prompt do this?**

- Tool calls require real-time external data that the model doesn't have at inference time.
- Multi-step tasks have intermediate results that must be computed before the next step.
- The task space is too large for exhaustive enumeration at design time.
- Adaptive error recovery — "the first search returned nothing useful; try a different query" — requires a feedback loop.

**Where intuition breaks down:**

Single-prompt reasoning is O(1) calls and O(n) tokens. Agentic loops are O(k) calls and O(k·n) tokens where k is the number of steps. Cost, latency, and failure probability scale with k. Keep k small.

---

## The Math

### Expected Utility of Actions

At step t the agent has state $s_t$ (accumulated context). It selects action $a_t$ from action space $\mathcal{A}$:

$$a_t^* = \arg\max_{a \in \mathcal{A}} \mathbb{E}[U(s_{t+1}) \mid s_t, a_t = a]$$

where $U(s)$ is a utility function (task completion score, reward, etc.) and $s_{t+1} = T(s_t, a_t, o_t)$ is the next state given the observation $o_t$ returned by the tool.

In practice the LLM *implicitly* estimates this expectation through its next-token probabilities. There is no explicit value function — the model's training instills a soft value signal via RLHF.

### Exploration vs. Exploitation

- **Exploitation**: Call the tool most likely to directly advance the goal (greedy).
- **Exploration**: Try a less certain action to gather information that may unlock better paths later.

In classical RL this is managed by policies like $\epsilon$-greedy or UCB. In LLM agents it emerges from temperature: high temperature produces more exploratory action selection; low temperature produces greedy exploitation. Best practice: use low temperature (0.0–0.3) for tool-calling to maximise reliability; reserve higher temperature for creative generation steps.

### Planning as Search

Treating the agent's trajectory as a **search tree**:

- **Nodes**: states $s_t$ (context snapshots).
- **Edges**: actions $a_t$ (tool calls or reasoning steps).
- **Depth**: number of steps k.
- **Branching factor**: $|\mathcal{A}|$ (number of candidate tools × argument space).

Naive DFS (greedy one-path) is what standard ReAct does. **Tree of Thoughts (ToT)** [Yao et al., 2023] runs BFS/DFS with explicit branching and scoring, evaluating multiple reasoning branches before committing. **Reflexion** [Shinn et al., 2023] adds a self-critique step after each trajectory to generate verbal reinforcement, analogous to TD-learning without gradient updates.

### Monte Carlo Tree Search (MCTS) in Agents

MCTS adapts naturally to agentic planning:

1. **Selection**: traverse the tree using UCT: $a = \arg\max_a \left[Q(s,a) + c\sqrt{\frac{\ln N(s)}{N(s,a)}}\right]$
2. **Expansion**: sample a new action from the LLM.
3. **Simulation**: roll out a full trajectory from the expanded node (using a faster/cheaper model).
4. **Backpropagation**: propagate the outcome score back up the tree.

AlphaCode 2 and several 2024-era coding agents use MCTS-flavored search over code edits. The critical insight: a *verifier* (compiler, test suite, reward model) dramatically improves MCTS quality by replacing noisy LLM self-evaluation.

### Formal Stopping Criterion

Let $R_t$ be a binary reward signal at step t. The agent terminates when:

$$\exists t \leq T_{\max} : R_t = 1 \quad \text{or} \quad t = T_{\max}$$

$T_{\max}$ is a hard cap on loop iterations — the single most important safety parameter for production agents (prevents runaway cost).

---

## Code

### (a) ReAct Loop from Scratch

A minimal Python implementation using only the Anthropic SDK — no frameworks. Demonstrates the core loop with real tool use.

```python
import anthropic
import json
import requests
from typing import Any

client = anthropic.Anthropic()

# ---- Tool definitions (Anthropic tool_use schema) ----
TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for current information. Returns a list of result snippets.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "calculator",
        "description": "Evaluate a mathematical expression. Returns a float.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A Python-evaluable math expression, e.g. '(12.5 * 1.08) / 100'"
                }
            },
            "required": ["expression"]
        }
    }
]

# ---- Tool implementations ----
def web_search(query: str) -> str:
    """Stub: replace with real search API (SerpAPI, Brave, Tavily, etc.)."""
    # In production: call your search API here
    return json.dumps([
        {"title": f"Result for: {query}", "snippet": "Placeholder result — wire in a real search API."}
    ])

def calculator(expression: str) -> str:
    try:
        # WARNING: never use eval() on untrusted input in production.
        # Use a safe math parser like `numexpr` or `asteval` instead.
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"

TOOL_IMPLEMENTATIONS = {
    "web_search": web_search,
    "calculator": calculator,
}

# ---- ReAct loop ----
def run_agent(task: str, max_steps: int = 10) -> str:
    """Run a ReAct agent until it emits a final text response or hits max_steps."""
    messages = [{"role": "user", "content": task}]
    system = (
        "You are a research agent. Use tools to gather information before answering. "
        "Think step by step. When you have a complete answer, respond in plain text "
        "without calling any tools."
    )

    for step in range(max_steps):
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=4096,
            system=system,
            tools=TOOLS,
            messages=messages,
        )

        # Add assistant turn to history
        messages.append({"role": "assistant", "content": response.content})

        # Check stop reason
        if response.stop_reason == "end_turn":
            # Extract final text
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return "[No text in final response]"

        # Process tool calls
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"  Step {step+1}: Calling {block.name}({block.input})")
                    impl = TOOL_IMPLEMENTATIONS.get(block.name)
                    if impl:
                        result = impl(**block.input)
                    else:
                        result = f"Unknown tool: {block.name}"
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
            messages.append({"role": "user", "content": tool_results})

    return f"[Agent hit max_steps={max_steps} without finishing]"


if __name__ == "__main__":
    answer = run_agent("What is 15% of 847, and what is 847 in binary?")
    print("\nFinal Answer:", answer)
```

**Key design points:**

- The `messages` list is the agent's entire working memory — every thought and observation accumulates here.
- `stop_reason == "tool_use"` signals the model wants to call a tool; `"end_turn"` signals it is done.
- `max_steps` is a hard safety cap — always set it.
- Tool results are appended as `role: user` with `type: tool_result` blocks referencing the tool call ID.

---

### (b) LangGraph Stateful Agent with Checkpointing

LangGraph models the agent as an explicit state machine, enabling persistence, resumption, and human-in-the-loop interrupts.

```python
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
import operator

# ---- State definition ----
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    step_count: int

# ---- Tools ----
@tool
def search(query: str) -> str:
    """Search the web for information."""
    return f"Search results for '{query}': [placeholder — wire in real search]"

@tool
def python_repl(code: str) -> str:
    """Execute Python code in a sandbox and return stdout."""
    # In production use E2B, Modal, or Docker sandbox
    import io, contextlib
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {})  # noqa: S102 — sandbox this properly in prod
        return buf.getvalue() or "(no output)"
    except Exception as e:
        return f"Error: {e}"

tools = [search, python_repl]
tool_node = ToolNode(tools)

# ---- Model ----
model = ChatAnthropic(model="claude-opus-4-5").bind_tools(tools)

# ---- Node functions ----
def call_model(state: AgentState) -> AgentState:
    response = model.invoke(state["messages"])
    return {
        "messages": [response],
        "step_count": state.get("step_count", 0) + 1
    }

def should_continue(state: AgentState) -> str:
    """Route: call tools or end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        # Safety: abort if step count exceeds limit
        if state.get("step_count", 0) >= 15:
            return "end"
        return "tools"
    return "end"

# ---- Build graph ----
workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
workflow.add_edge("tools", "agent")

# ---- Compile with checkpointing ----
checkpointer = MemorySaver()  # swap for SqliteSaver or PostgresSaver in prod
app = workflow.compile(checkpointer=checkpointer)

# ---- Run with thread persistence ----
config = {"configurable": {"thread_id": "research-session-001"}}

result = app.invoke(
    {"messages": [HumanMessage(content="Write and run Python code to compute the first 10 Fibonacci numbers.")],
     "step_count": 0},
    config=config
)

print(result["messages"][-1].content)

# Resume from checkpoint (same thread_id picks up where it left off)
# result2 = app.invoke({"messages": [HumanMessage("Now also compute their sum.")]}, config=config)
```

**What checkpointing gives you:**

- Resume long-running agents after process restarts.
- Fork an agent state to run A/B variants.
- Insert human approval steps (`interrupt_before=["tools"]` in `compile()`).
- Full audit trail of every state transition.

---

### (c) Multi-Agent Pattern with Supervisor

A supervisor LLM routes tasks to specialized sub-agents (researcher, coder, writer). Each sub-agent is itself a ReAct loop.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

llm = ChatAnthropic(model="claude-opus-4-5")

# ---- Specialized agent stubs ----
# In practice each of these is its own compiled LangGraph agent
def researcher_agent(task: str) -> str:
    """Search the web and return a research summary."""
    return f"[Research complete for: {task}]"

def coder_agent(task: str) -> str:
    """Write, execute, and return code output."""
    return f"[Code written and executed for: {task}]"

def writer_agent(task: str) -> str:
    """Draft a polished document."""
    return f"[Document drafted for: {task}]"

AGENTS = {
    "researcher": researcher_agent,
    "coder": coder_agent,
    "writer": writer_agent,
    "FINISH": None,
}

# ---- Supervisor state ----
class SupervisorState(TypedDict):
    task: str
    history: list[str]
    next_agent: str
    final_result: str

# ---- Supervisor LLM decides routing ----
SUPERVISOR_SYSTEM = """You are a task supervisor. Given the task and work history,
decide which specialist to call next:
- "researcher": when external information is needed
- "coder": when computation or code execution is needed  
- "writer": when a polished output document is needed
- "FINISH": when the task is complete

Respond with ONLY the agent name — nothing else."""

def supervisor_node(state: SupervisorState) -> SupervisorState:
    history_text = "\n".join(state["history"]) if state["history"] else "None"
    prompt = f"Task: {state['task']}\n\nWork done so far:\n{history_text}\n\nNext specialist:"
    response = llm.invoke([
        SystemMessage(content=SUPERVISOR_SYSTEM),
        HumanMessage(content=prompt)
    ])
    next_agent = response.content.strip()
    if next_agent not in AGENTS:
        next_agent = "FINISH"
    return {**state, "next_agent": next_agent}

def execute_agent(state: SupervisorState) -> SupervisorState:
    agent_name = state["next_agent"]
    agent_fn = AGENTS.get(agent_name)
    if agent_fn:
        result = agent_fn(state["task"])
        new_history = state["history"] + [f"{agent_name}: {result}"]
        return {**state, "history": new_history}
    return state

def route_after_supervisor(state: SupervisorState) -> Literal["execute", "end"]:
    return "end" if state["next_agent"] == "FINISH" else "execute"

# ---- Build supervisor graph ----
supervisor_graph = StateGraph(SupervisorState)
supervisor_graph.add_node("supervisor", supervisor_node)
supervisor_graph.add_node("execute", execute_agent)
supervisor_graph.set_entry_point("supervisor")
supervisor_graph.add_conditional_edges(
    "supervisor",
    route_after_supervisor,
    {"execute": "execute", "end": END}
)
supervisor_graph.add_edge("execute", "supervisor")

app = supervisor_graph.compile()

result = app.invoke({
    "task": "Research the top 3 vector databases in 2025 and write a comparison report",
    "history": [],
    "next_agent": "",
    "final_result": ""
})

print("History:")
for entry in result["history"]:
    print(" -", entry)
```

---

### (d) Tool Definition Schema Best Practices

A well-designed tool schema is as important as the tool implementation. The model reads the schema to decide when and how to call the tool.

```python
# GOOD: rich descriptions, constrained types, clear required vs optional
good_tool = {
    "name": "query_database",
    "description": (
        "Execute a read-only SQL SELECT query against the product database. "
        "Returns up to 100 rows as a JSON array of objects. "
        "Use this when you need structured product, order, or user data. "
        "Do NOT use for write operations — those will be rejected."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": (
                    "A valid PostgreSQL SELECT statement. "
                    "Example: SELECT product_id, name, price FROM products WHERE category='electronics' LIMIT 10"
                )
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Query timeout. Default 10. Max 30.",
                "default": 10,
                "minimum": 1,
                "maximum": 30
            }
        },
        "required": ["sql"]
    }
}

# BAD: vague description, over-broad, no constraints
bad_tool = {
    "name": "database",
    "description": "Does database stuff",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string"}
        },
        "required": ["query"]
    }
}

# PATTERN: always validate inputs before execution
def safe_tool_wrapper(tool_input: dict, validator, executor) -> dict:
    """Generic wrapper that validates, executes, and standardises tool output."""
    try:
        validated = validator(tool_input)
    except ValueError as e:
        return {"error": f"Invalid input: {e}", "success": False}
    
    try:
        result = executor(validated)
        return {"result": result, "success": True}
    except Exception as e:
        return {"error": f"Execution failed: {e}", "success": False}
```

**Schema principles:**

1. **Describe when to call the tool** — not just what it does. The LLM uses this to decide routing.
2. **Describe the return format** — reduces hallucinated assumptions about output shape.
3. **Use `enum` for categorical parameters** — prevents the model from inventing values.
4. **Mark exactly which fields are `required`** — do not leave ambiguous.
5. **Include a concrete example** in the description for complex inputs.

---

## Diagrams

### LangChain vs. LangGraph Architecture

![LangChain vs LangGraph](../../assets/langchain_vs_langgraph.svg)

*LangChain sequences chains; LangGraph models state machines with explicit nodes, edges, and checkpointing. Agents need LangGraph.*

---

### ReAct Loop

![ReAct Loop](../../assets/part6-react-loop.svg)

*The ReAct loop: the LLM emits a Thought (blue), the Action Selector picks a tool (green), the Tool Executor runs it, and the Observation (orange) feeds back into the LLM. Memory Store provides cross-turn recall. The FINAL branch (purple dashed) fires when the stopping condition is met.*

---

## Best Practices & How to Improve

### When to Use Agents vs. Workflows

The single most impactful architectural decision is whether you need a dynamic loop at all.

| Scenario | Use |
|---|---|
| Fixed pipeline (extract → transform → store) | Workflow / chain |
| One-shot Q&A with context | Single-prompt RAG |
| Decision tree with < 10 branches | Workflow with conditional routing |
| Unknown number of tool calls required | Agent |
| Requires self-correction / reflection | Agent |
| Long-horizon task with intermediate unknowns | Agent |
| Strict latency SLA (< 1s) | Single-prompt; agents are too slow |

**Rule of thumb**: start with a workflow. Add a loop only when you've proven the problem requires adaptive action selection.

---

### Tool Design Principles

1. **Make tools atomic and idempotent.** Each tool does one thing. Idempotent tools (re-calling produces same result) are safe to retry.
2. **Return structured, parseable output.** JSON > prose. Include a `success` boolean and an `error` field. The model struggles to parse failure modes from unstructured error messages.
3. **Include guardrails in the tool.** Validate inputs server-side. Never rely on the LLM to send valid SQL, valid file paths, or safe shell commands.
4. **Scope permissions minimally.** A tool that can only read is safer than one that can read and write. Separate them.
5. **Provide fast-failure signals.** A tool that immediately returns `{"error": "file not found", "success": false}` is far better than one that hangs for 30 seconds before timing out.
6. **Version your tool schemas.** Changing a tool schema without versioning breaks in-flight agents that have cached the old schema in context.

---

### Memory Architecture

Agents need multiple memory layers with different timescales:

```
┌─────────────────────────────────────────────────────────────┐
│  SHORT-TERM (in-context): messages[], tool results          │
│  Capacity: ~200K tokens  |  Lifetime: single session        │
│  Access: automatic (all content in context window)          │
├─────────────────────────────────────────────────────────────┤
│  EPISODIC (retrieval): past sessions, conversation logs     │
│  Capacity: unlimited     |  Lifetime: persistent            │
│  Access: vector search (RAG) — inject relevant chunks       │
├─────────────────────────────────────────────────────────────┤
│  LONG-TERM (structured): user profile, facts, preferences   │
│  Capacity: unlimited     |  Lifetime: persistent            │
│  Access: SQL/graph lookup — inject as system context        │
└─────────────────────────────────────────────────────────────┘
```

**Practical implementation:**

- Keep the full tool-call history in context for debugging and coherence.
- Use [RAG](03-rag.md) to inject relevant past episodes as retrieved context rather than stuffing the full history.
- Store user preferences and facts in a structured store; summarize them at session start.
- Use LangGraph's `MemorySaver` or `SqliteSaver` for episodic checkpointing.

**Context management strategies when approaching the window limit:**

- **Summarization**: replace middle-conversation turns with a compressed summary.
- **Sliding window**: keep only the last N turns in context.
- **Selective retention**: use a smaller LLM to score which tool results are still relevant; drop low-scoring ones.

---

### Multi-Agent Patterns

| Pattern | Structure | Best for |
|---|---|---|
| **Supervisor / Subagent** | One orchestrator routes to N specialists | Complex tasks with distinct skill domains |
| **Parallel fan-out** | Supervisor dispatches N independent tasks simultaneously | Embarrassingly parallel research |
| **Sequential pipeline** | Output of agent A is input to agent B | Staged workflows (research → draft → review) |
| **Debate / critique** | Two agents independently produce answers; third reconciles | High-stakes decisions, fact-checking |
| **Swarm** | Agents share a message bus; no fixed topology | Exploratory / open-ended environments |

For most production use cases, **supervisor + 2–4 specialists** is the right default. Avoid swarms unless you have strong reasons — emergent routing is hard to debug.

---

### Error Handling & Retries

```python
import time
from functools import wraps

def with_retries(max_retries: int = 3, backoff_base: float = 2.0):
    """Decorator for tool functions: retry on transient errors with exponential backoff."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_retries):
                try:
                    return fn(*args, **kwargs)
                except (TimeoutError, ConnectionError) as e:
                    last_error = e
                    wait = backoff_base ** attempt
                    time.sleep(wait)
                except ValueError as e:
                    # Input validation errors are not retryable
                    return {"error": str(e), "success": False, "retryable": False}
            return {"error": str(last_error), "success": False, "retried": max_retries}
        return wrapper
    return decorator
```

**Retry policy guidelines:**

- **Transient errors** (network timeout, rate limit 429): retry with exponential backoff + jitter.
- **Validation errors** (invalid SQL, missing required field): fail immediately; retrying won't help.
- **Rate limits**: parse `Retry-After` header if present; respect it exactly.
- **Max retries**: 3 is almost always sufficient. More than 5 indicates a broken tool, not a transient failure.
- **Circuit breaker**: after N consecutive failures of a tool, mark it unavailable and inform the LLM, which can then plan around it.

---

### Human-in-the-Loop (HITL)

Insert human checkpoints for irreversible or high-stakes actions:

```python
# LangGraph HITL pattern
app = workflow.compile(
    checkpointer=checkpointer,
    interrupt_before=["send_email", "execute_sql_write", "deploy_code"]
)

# The graph pauses before these nodes.
# Resume after human approval:
# app.invoke(None, config=config)  # None = resume with same state
```

**HITL trigger criteria:**

| Action type | Automated OK? | Require approval? |
|---|---|---|
| Read-only lookups | Yes | No |
| Reversible writes (draft, temp file) | Yes | No |
| Irreversible writes (send email, DB update) | No | Yes |
| Financial transactions | No | Yes |
| External API calls with side effects | Case-by-case | Prefer yes |
| Code execution in production | No | Yes |

---

### Sandboxing Tool Execution

**Never execute agent-generated code in your main process.** Use an isolated sandbox:

- **E2B** (e2b.dev): managed micro-VM per session; Python/JavaScript; 100ms cold start.
- **Modal** (modal.com): serverless containers; good for GPU workloads.
- **Docker with resource limits**: `docker run --memory=512m --cpus=0.5 --network=none`.
- **WebAssembly** (Pyodide, WASM runtime): in-process sandboxing for low-overhead evaluation.
- **Firejail / seccomp** on Linux: syscall filtering for lightweight sandboxing.

Minimum sandbox requirements: network isolation (unless the tool explicitly needs internet), filesystem isolation, CPU/memory limits, timeout enforcement.

---

### Cost Control for Agentic Loops

Agentic loops are expensive. A 10-step agent with 4K tokens per step uses 40K tokens minimum — more with tool results.

| Lever | How |
|---|---|
| **Step budget** | Hard `max_steps` cap; log when it fires |
| **Model tiering** | Use a fast/cheap model (Haiku, GPT-4o-mini) for tool parsing; use capable model for planning |
| **Tool result truncation** | Truncate search results to 500 chars per snippet; summarize long documents before injecting |
| **Prompt caching** | Cache the system prompt + tool schemas (Anthropic cache_control); saves 90% of input token cost on long runs |
| **Early exit** | Detect when the LLM repeats itself (same tool, same args) — this usually means it is stuck; terminate |
| **Async parallel tools** | When the LLM calls multiple independent tools, execute them in parallel — halves latency and does not increase cost |

---

### Observability

Treat agents like distributed systems: you need traces, not just logs.

- **LangSmith** — LangChain's native tracing; captures every node input/output, latency, token count.
- **Langfuse** — open-source alternative; self-hostable.
- **Arize Phoenix** — specialised for LLM evals + traces.
- **OpenTelemetry** — emit spans for each tool call; ingest into Datadog, Honeycomb, etc.

Minimum instrumentation checklist:

- [ ] Trace ID per agent run (propagate across async boundaries)
- [ ] Step count at termination
- [ ] Total token usage (input + output, by model)
- [ ] Tool call success/failure rate per tool name
- [ ] Wall-clock latency per step
- [ ] Stop reason (`end_turn` vs. `max_steps` vs. `error`)

---

## Common Pitfalls & Debugging

### Infinite Loops

**Symptom**: Agent calls the same tool with the same arguments repeatedly.

**Root causes:**
- Tool returns an error the model does not know how to handle.
- Goal is underspecified — the model cannot tell when it is done.
- No `max_steps` guard.

**Fixes:**
1. Always set `max_steps` (10–25 is typical for most tasks).
2. Return explicit success/failure signals from tools — don't return empty strings.
3. Add to system prompt: *"If a tool call fails twice with the same arguments, do not retry. Report the failure and move on."*
4. Detect repeated (tool, args) pairs in your loop controller and break early.

---

### Hallucinated Tool Calls

**Symptom**: Model generates a call to a tool that does not exist, or passes arguments it invented.

**Root causes:**
- Tool names in the schema are similar to common English words — the model confuses them.
- The model "knows" a tool from its training data but it is not in your current schema.
- Too many tools in the schema (> 20–30) overwhelms the model's ability to distinguish them.

**Fixes:**
1. Name tools unambiguously: `query_product_database` not `query`.
2. Validate tool names and argument schemas before execution — reject unknowns with an informative error message injected as an observation.
3. If you have > 15 tools, use a **tool retrieval** layer: embed tool descriptions; at each step, retrieve the top-k most relevant tools and inject only those into the schema.
4. Use `strict: true` in OpenAI-compatible schemas; use `input_schema` JSON Schema validation in Anthropic.

---

### Cascading Errors

**Symptom**: A failure in step 3 causes steps 4–10 to all fail, producing a meaningless final output.

**Root causes:**
- The agent continues reasoning with a corrupt or missing intermediate result.
- No error isolation between tool calls.

**Fixes:**
1. Return structured error objects (`{"success": false, "error": "...", "recoverable": true}`). The model can then decide whether to retry, take an alternative path, or abort.
2. Add to system prompt: *"If a critical piece of information cannot be retrieved, say so explicitly rather than assuming or guessing."*
3. Use a **reflection step**: after every N tool calls, prompt the model: *"Review your progress. Are you still on track to complete the original goal?"*
4. In multi-agent systems, use a supervisor that receives failure signals and can re-route.

---

### Context Overflow

**Symptom**: Agent fails or degrades mid-run because the context window fills up.

**Root causes:**
- Tool results are large (full web pages, large JSON responses).
- Long multi-step runs accumulate many tool calls.
- No summarization or windowing strategy.

**Fixes:**
1. **Truncate tool results at injection time** — never inject more than 2K tokens per tool result unless the task explicitly requires it.
2. **Summarize older turns** — use a separate LLM call to compress turns > N steps ago into a short summary.
3. **Track token count** in your loop controller and trigger summarization proactively before hitting the limit.
4. **Choose models with large context windows** for tasks known to be long (Claude's 200K context, Gemini's 1M context).

```python
def estimate_tokens(text: str) -> int:
    """Rough estimate: ~4 chars per token for English prose."""
    return len(text) // 4

def truncate_tool_result(result: str, max_tokens: int = 1500) -> str:
    max_chars = max_tokens * 4
    if len(result) <= max_chars:
        return result
    return result[:max_chars] + f"\n[... truncated {len(result) - max_chars} chars ...]"
```

---

### Debugging Checklist

When an agent produces wrong results:

- [ ] Print the full message history — find where reasoning first diverges.
- [ ] Check whether tool results are being injected correctly (right `tool_use_id`).
- [ ] Verify the tool returned what you expected — test the tool in isolation.
- [ ] Check if the model is ignoring a tool result (skipping an observation).
- [ ] Look for the model repeating earlier reasoning verbatim — sign of context confusion.
- [ ] Reduce temperature to 0 for deterministic reproduction.
- [ ] Try a more capable model — some failure modes are capability limitations, not bugs.

---

## 2026 State of the Art

### Computer-Use Agents

Agents that control a full desktop or browser via screenshots and keyboard/mouse actions represent the current frontier of agent capability.

- **Anthropic Computer Use** (Claude 3.5 Sonnet+ with computer-use tool): takes screenshots, moves cursor, types text, clicks elements. Powers Claude Code's terminal control.
- **OpenAI Operator**: GPT-4o agent that controls a browser; launched commercially in January 2025.
- **Google Project Mariner**: Chrome-based agent; deep integration with Google Workspace.

These agents work by treating the screen as a "tool result" — screenshot → model reasons → mouse/keyboard action → new screenshot. The loop is identical to ReAct; only the observation modality changes.

**Current limitations**: brittle to UI changes (a modal dialog breaks the agent), slow (screenshot round-trips add 1–3s per step), expensive (many steps × vision model tokens), and fail at CAPTCHA / bot detection.

---

### Coding Agents

The most commercially successful agent category in 2025–2026:

| Agent | Underlying Model | Key Capability | SWE-bench Score (Jun 2025) |
|---|---|---|---|
| **Claude Code** | Claude Opus 4 / Sonnet 4 | Terminal + file system + git; long context | ~72% |
| **Cursor** | GPT-4o + Claude (selectable) | IDE-native; multi-file edit; shadow workspace | ~65% |
| **Devin** (Cognition) | Proprietary | Full dev environment; browser + terminal | ~55% |
| **GitHub Copilot Workspace** | GPT-4o | PR-level planning; in-browser | ~48% |
| **Aider** | GPT-4o / Claude (selectable) | CLI; strong git integration; open-source | ~45% |

SWE-bench Verified (500 real GitHub issues from popular Python repos) has become the de facto benchmark for coding agents. Scores above 60% are considered strong; human expert baseline is ~85%.

---

### Agent Benchmarks

| Benchmark | Domain | Metric | Notes |
|---|---|---|---|
| **SWE-bench** | Software engineering | % issues resolved | Most widely cited; Verified subset is harder |
| **WebArena** | Web navigation | Task success rate | Multi-tab browser tasks; very hard (~30% SOTA) |
| **GAIA** | General assistant | % correct (3 difficulty levels) | Reasoning + tool use; Level 3 still < 50% SOTA |
| **AgentBench** | Multi-domain | Composite score | OS, DB, web, knowledge |
| **τ-bench** (Tau-bench) | Tool-augmented reasoning | Accuracy | Emphasises tool use fidelity |
| **OSWorld** | Computer-use (desktop) | Task success rate | 369 tasks across Win/Mac/Linux |

**Trend**: SOTA on all benchmarks has improved 15–25 percentage points per year since 2023. The gap between the best models and human baselines is closing fastest in structured domains (coding, web navigation) and slowest in open-ended general tasks.

---

### Framework Landscape (2026)

| Framework | Language | Key Feature | Multi-Agent | Persistence | Open-Source | Best For |
|---|---|---|---|---|---|---|
| **LangGraph** | Python, JS/TS | Explicit state machine; fine-grained control; HITL | Yes (supervisor + subgraph) | Yes (SqliteSaver, PostgresSaver) | Yes (MIT) | Production agents requiring reliability and auditability |
| **CrewAI** | Python | Role-based agents; natural-language orchestration | Yes (crew of agents) | Partial (experimental) | Yes (MIT) | Rapid prototyping; multi-agent pipelines |
| **Microsoft AutoGen / AG2** | Python | Conversational multi-agent; GroupChat; teachable agents | Yes (built-in GroupChat) | Yes (AssistantAgent memory) | Yes (MIT) | Research and enterprise multi-agent workflows |
| **OpenAI Agents SDK** | Python | Handoffs; guardrails; built-in tracing | Yes (handoffs) | No (stateless by default) | Yes (Apache 2.0) | OpenAI model deployments; Responses API |
| **Anthropic Claude Agent SDK** | Python | Native Claude tool use; Claude Code built on it; MCP-native | Yes (multi-agent via MCP) | Yes (via MCP servers) | Partial | Claude-native production agents; MCP ecosystem |
| **Google Agent Development Kit (ADK)** | Python, Java | Vertex AI integration; multi-modal; grounding | Yes (multi-agent) | Yes (Vertex AI sessions) | Yes (Apache 2.0) | Google Cloud deployments; Gemini models |

**Selection heuristics:**

- Need fine-grained control over state and transitions? → **LangGraph**.
- Fastest path to a working multi-agent prototype? → **CrewAI**.
- Heavy research / experimental multi-agent topology? → **AutoGen**.
- Deploying on OpenAI infrastructure? → **OpenAI Agents SDK**.
- Claude as primary model + MCP tool ecosystem? → **Anthropic Claude Agent SDK**.
- Google Cloud / Vertex AI? → **Google ADK**.

---

## Hands-On Exercise

**Exercise: Build a multi-tool research agent that produces a structured report.**

**Goal**: Given a company name, the agent should:
1. Search for recent news about the company.
2. Search for the company's latest financials.
3. Look up the company's main competitors.
4. Synthesize a 1-page competitive analysis in Markdown.

**Steps:**

1. **Define three tools** using the Anthropic tool schema format:
   - `web_search(query: str) -> str`
   - `get_financials(ticker: str) -> dict`
   - `get_competitors(company_name: str) -> list[str]`

   Wire them to stub implementations first (return hardcoded data), then replace with real APIs (Tavily for search, Yahoo Finance / Alpha Vantage for financials).

2. **Implement the ReAct loop** from Section (a) above. Start with `max_steps=8`.

3. **Test with edge cases:**
   - A company with no ticker (private company).
   - A company name that is ambiguous (e.g., "Apple" — fruit or tech?).
   - A company that returns no search results.

4. **Add observability**: print each step number, tool name, truncated arguments, and truncated result. Measure total token usage with `response.usage`.

5. **Upgrade to LangGraph** (Section b): add `SqliteSaver` checkpointing so you can resume a run after a keyboard interrupt.

6. **Add a HITL gate**: before the final synthesis step, print a prompt asking the user to confirm the gathered data looks correct. Resume if confirmed; abort if not.

**Stretch goal**: Upgrade to a supervisor + researcher + writer multi-agent pattern (Section c). The researcher agent does the searching; the writer agent produces the final Markdown.

**Evaluation criteria:**
- Does the agent avoid calling the same tool twice with identical arguments?
- Does it gracefully handle tool failures without crashing?
- Is the final report factually consistent with the injected tool results?
- Does it terminate cleanly (not via `max_steps`)?

---

## Further Reading

| Resource | Why Read It |
|---|---|
| **ReAct: Synergizing Reasoning and Acting in Language Models** — Yao et al., arXiv:2210.03629 (2022) | The foundational paper; defines the Thought/Action/Observation structure |
| **Reflexion: Language Agents with Verbal Reinforcement Learning** — Shinn et al., NeurIPS 2023 | Adds self-critique and verbal memory; significantly improves pass rates on HotpotQA and HumanEval |
| **Tree of Thoughts: Deliberate Problem Solving with Large Language Models** — Yao et al., NeurIPS 2023 | Generalises ReAct to tree-structured search with explicit evaluation |
| **LangGraph Documentation** — langchain-ai.github.io/langgraph | Official reference; especially the "Conceptual Guide" and checkpointing tutorials |
| **Anthropic: Building Effective Agents** — anthropic.com/engineering/building-effective-agents | Practical patterns from Anthropic's applied engineering team; highly recommended |
| **Voyager: An Open-Ended Embodied Agent with LLMs** — Wang et al., 2023 | Demonstrates lifelong learning via an agent that writes and stores its own skill library |
| **SWE-bench: Can Language Models Resolve Real-World GitHub Issues?** — Jimenez et al., ICLR 2024 | Defines the dominant coding agent benchmark; explains methodology and failure modes |
| **AgentBench: Evaluating LLMs as Agents** — Liu et al., ICLR 2024 | Multi-domain benchmark; useful for understanding where agents fail |

---

## Related Topics

- [Prompt Engineering](01-prompt-engineering.md) — crafting system prompts and thought-elicitation strategies that improve agent reasoning quality
- [RAG](03-rag.md) — agents frequently use retrieval to populate episodic memory and inject current information
- [MCP (Model Context Protocol)](05-model-context-protocol.md) — the standard for packaging and discovering tools; agents and MCP are deeply complementary
- [Structured Outputs & Function Calling](06-structured-outputs-function-calling.md) — the mechanism underlying all tool calls; understanding it makes tool schemas far more reliable
- [Evaluating LLM Apps](07-evaluating-llm-apps.md) — how to measure agent quality; evals for multi-step tasks and tool-use fidelity
- [Part 7: Production LLMOps](../part-7-production-llmops/README.md) — deploying agents to production; cost monitoring, rate limiting, incident response
