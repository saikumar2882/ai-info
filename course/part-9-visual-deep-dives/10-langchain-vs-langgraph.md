# 9.10 LangChain vs LangGraph (Detailed)

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** Both are from the LangChain team; they solve different shapes of problem. **LangChain** composes LLM steps into a mostly-linear pipeline; **LangGraph** models agents as a stateful graph with loops, branches, and memory. Linear task → LangChain; loops/decisions/long-running agents → LangGraph.

![langchain_vs_langgraph diagram](../../assets/langchain_vs_langgraph.svg)

*Figure 9.10 — LangChain composes steps into a one-directional pipeline; LangGraph models agents as a stateful graph with loops, branches, and memory.*

**LangChain** is a toolkit for **composing LLM steps into a pipeline** ("chain") and for the surrounding plumbing: document loaders, text splitters, vector-store wrappers, prompt templates, output parsers, tool wrappers, and memory. It shines for **straightforward, mostly-linear flows** — e.g., `prompt → model → parse`, or a basic RAG `retrieve → stuff → answer`.

**LangGraph** models an application as a **state machine**: you define **nodes** (functions/LLM calls) and **edges** (including **conditional** edges and **cycles**), all sharing a typed **state** object. It's built for **agents**, where you need:
- **Loops** — reason → act → observe → reason again (impossible in a plain chain).
- **Conditional routing** — "if the model asked for a tool, go to the tool node; else finish."
- **Durability** — checkpointing, resuming, and **human-in-the-loop** approvals.

**Rule of thumb:** linear task → **LangChain**; loops/decisions/long-running or stateful agents → **LangGraph** (which builds on LangChain components). Many production agents use both: LangChain for components, LangGraph for orchestration (see [§6.4 Agents & Tool Use](../part-6-applied-llm-engineering/04-agents-tool-use.md)).

**LangChain — a simple chain (LCEL):**
```python
# pip install langchain langchain-openai
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Summarize in one sentence: {text}")
chain = prompt | ChatOpenAI(model="gpt-4o-mini") | StrOutputParser()   # linear pipe
# print(chain.invoke({"text": "Long article here..."}))
```

**LangGraph — an agent loop (nodes + conditional edge + cycle):**
```python
# pip install langgraph langchain-openai
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

class State(TypedDict):          # shared state passed between nodes
    messages: List[str]
    done: bool

def agent(state):               # decide: call a tool or finish
    # ...call the LLM with state["messages"]...
    return {"messages": state["messages"] + ["(assistant step)"], "done": True}

def tool(state):                # run a tool, then loop back to the agent
    return {"messages": state["messages"] + ["(tool result)"], "done": False}

def route(state):               # conditional edge
    return END if state["done"] else "tool"

g = StateGraph(State)
g.add_node("agent", agent); g.add_node("tool", tool)
g.set_entry_point("agent")
g.add_conditional_edges("agent", route, {"tool": "tool", END: END})
g.add_edge("tool", "agent")     # <-- the cycle: tool result returns to the agent
app = g.compile()
# print(app.invoke({"messages": ["user: book me a flight"], "done": False}))
```

## Go deeper
- The full agent toolkit, ReAct, and multi-agent patterns: [§6.4 Agents & Tool Use](../part-6-applied-llm-engineering/04-agents-tool-use.md)
- Productionizing agent/chatbot pipelines: [Part 7 — Production & LLMOps](../part-7-production-llmops/README.md)

## Related Topics
[Agents & Tool Use](../part-6-applied-llm-engineering/04-agents-tool-use.md) · [Model Context Protocol](../part-6-applied-llm-engineering/05-model-context-protocol.md)

---

### 🧪 Part 9 Mini-Exercise — "See the mechanics yourself"
1. Run the [§9.2 decoding loop](02-next-token-prediction.md) and print the top-3 candidate tokens at each step — watch the distribution change as context grows.
2. Toggle `use_cache` on/off in the [§9.4](04-kv-cache.md) snippet and time 50 generated tokens — measure the KV-cache speedup.
3. Extend the [§9.9 hierarchical search](09-retrieval-strategies.md) with a second summary level (sub-headings) to build a 3-level retriever.
4. Convert a linear **LangChain** RAG chain into a **LangGraph** agent that can decide to re-retrieve when the first answer is low-confidence.

**You'll have internalized:** next-token prediction, the role of context, the KV cache, and the practical retrieval/agent patterns — the exact things interviewers probe.
