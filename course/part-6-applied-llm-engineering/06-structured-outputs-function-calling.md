# 6.6 Structured Outputs & Function Calling

> [← Part 6 index](README.md) · [Course home](../../README.md)

**TL;DR.** Left to their own devices, LLMs produce free-form text — useful for conversation but brittle in software pipelines. **Structured outputs** constrain the model so every response is a valid, typed data structure. **Function calling** extends this: you describe callable tools in a schema, and the model decides when to invoke them and with what arguments, returning a structured call specification your code executes. Together they are the primary interface between natural language reasoning and deterministic software systems.

---

## Definition

**Structured output** is any technique that forces an LLM to emit a response conforming to a predefined schema rather than arbitrary text. Variants include:

| Approach | How it works | Guarantees |
|---|---|---|
| **JSON mode** | Instructs the model to produce valid JSON; no schema | Syntactically valid JSON only |
| **Schema-constrained (strict mode)** | Model is given a JSON Schema; constrained decoding enforces it at the token level | Syntactically + structurally valid |
| **Function / tool calling** | Model receives tool definitions; outputs a `tool_use` message with name + typed args | Matches declared function signature |
| **Grammar-based (local)** | Outlines / llama.cpp enforce a CFG grammar during sampling | Arbitrary grammar (regex, EBNF) |

**Function calling** is a subset of structured outputs where the schema describes a callable interface. The model outputs a function name and argument object; your host code routes the call and optionally feeds the result back in a tool-result message, creating an action-observation loop (see [§6.4 Agents & Tool Use](04-agents-tool-use.md)).

---

## Intuition

Imagine asking a contractor to fill in a tax form rather than write you a letter about their taxes. The form enforces structure: certain fields are required, amounts must be numbers, dates in a specific format. Structured outputs do the same thing for LLM responses.

Without structure, an extraction task like *"give me the sender, date, and amount from this invoice"* might return:

```
The sender is Acme Corp, the invoice was issued on January 15 2024, and the total is $1,250.00.
```

Post-processing that with regex is fragile. With a schema:

```json
{"sender": "Acme Corp", "date": "2024-01-15", "amount_usd": 1250.00}
```

Your code can directly access `response.amount_usd` as a Python `float`.

**Function calling** adds agency: instead of you deciding when to call a tool, the model decides. Given access to a `search_database` and `calculate_tax` tool, it will call whichever one (or both in sequence) it needs to answer a question. The model reasons about *when* tools are needed and constructs the call arguments from context — this is the cognitive step that makes agentic pipelines possible.

**Why constrained decoding is different from prompting.** Prompting the model to "output valid JSON" reduces but does not eliminate invalid outputs. Constrained decoding makes invalid JSON literally unrepresentable during token sampling, giving a probabilistic zero for any token sequence that would violate the schema.

---

## The Math

### Token masking and constrained decoding

Standard autoregressive sampling draws each token $t_i$ from a distribution over the vocabulary $V$:

$$
P(t_i \mid t_{1..i-1}) = \text{softmax}(\mathbf{z}_i / T)[t_i]
$$

where $\mathbf{z}_i \in \mathbb{R}^{|V|}$ are the logits and $T$ is temperature.

Constrained decoding introduces a **validity mask** $m_i \in \{0, 1\}^{|V|}$ that is 1 only for tokens allowed at position $i$ given the partial output so far:

$$
P_{\text{constrained}}(t_i \mid t_{1..i-1}) = \text{softmax}\!\left(\frac{\mathbf{z}_i + \log m_i}{T}\right)
$$

Setting $\log 0 = -\infty$ forces masked tokens to probability zero. The model's distribution is renormalized over valid tokens only. This means:

- The model still produces *its most natural* output, just restricted to valid continuations.
- Grammar quality degrades if the valid set is tiny (the model is forced into awkward corners) — this is a real failure mode for very tight schemas.
- No re-sampling or rejection sampling is needed; generation runs at the same speed as unconstrained.

### Finite-State Automaton (FSA) for JSON schema enforcement

To compute $m_i$ efficiently the system maintains a **Finite-State Automaton** that tracks parser state. For JSON, the FSA has states such as:

```
START → OBJECT_OPEN → KEY → COLON → VALUE → [COMMA → KEY | OBJECT_CLOSE]
```

Each schema field adds transitions. At each generation step the FSA state determines which byte / token prefixes are valid next tokens. Because LLM tokenizers use subword units (BPE/SentencePiece), the mask operates on token prefixes: a token is valid if its string continues at least one live FSA path.

For **JSON Schema** specifically, the FSA must handle:

- `"type": "string"` — valid next tokens are `"` (opening quote)
- `"type": "number"` — valid tokens are digits, `-`, leading to numeric substate
- `"enum": [...]` — only the exact enum values' tokenizations are unmasked
- `"required": [...]` — once inside an object, keys not in `required` must still appear eventually (harder: tracked via a coverage bitmask, not pure FSA)
- `"$ref"` / `allOf` / `anyOf` — push/pop stack for nested schemas

The data structure that enables this efficiently is **token-level precomputation**: at model-load time, every token in the vocabulary is classified by which FSA states it can advance. This precomputation table is $O(|V| \times |Q|)$ and cached; per-step masking is then $O(|Q|)$ instead of $O(|V|)$.

### Grammar-based constraints (EBNF / CFG)

Libraries like **Outlines** generalize beyond JSON. You express the desired output as an **Extended Backus-Naur Form (EBNF)** grammar, which is compiled to a pushdown automaton (PDA). The key insight is that any regular grammar compiles directly to an FSA; context-free grammars require a stack. For the subset of JSON schemas commonly needed, a stack-annotated FSA is sufficient.

Example EBNF for a sentiment classification:

```
response ::= '{"sentiment": "' sentiment '", "confidence": ' float '}'
sentiment ::= 'positive' | 'negative' | 'neutral'
float     ::= ['-'] digit+ ('.' digit+)?
digit     ::= [0-9]
```

Compiling this to an FSA and intersecting it with the tokenizer vocabulary produces a mask table that can be indexed in microseconds per step — negligible compared to transformer forward pass time.

### Relationship to logit processors

In HuggingFace `transformers`, constrained decoding is implemented via **`LogitsProcessor`** objects inserted into the generation pipeline. Each processor receives the full logit vector and returns a modified vector. The JSON/grammar processor sets $-\infty$ for invalid tokens. Multiple processors compose: you can combine grammar constraints with repetition penalties, temperature, top-p, etc.

---

## Code

### (a) Instructor + Pydantic for typed extraction

[Instructor](https://github.com/jxnl/instructor) patches the OpenAI (and other) clients to validate responses against a Pydantic model, retrying on validation errors automatically.

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from datetime import date
from typing import Optional

client = instructor.from_openai(OpenAI())


class InvoiceData(BaseModel):
    sender: str = Field(description="Company or individual who issued the invoice")
    recipient: str = Field(description="Company or individual billed")
    invoice_date: date = Field(description="Issue date in ISO 8601 format")
    due_date: Optional[date] = Field(default=None, description="Payment due date")
    amount_usd: float = Field(description="Total amount in USD, numeric only")
    line_items: list[str] = Field(description="Short description of each line item")

    @field_validator("amount_usd")
    @classmethod
    def positive_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("amount_usd must be positive")
        return v


raw_invoice = """
INVOICE #1042
From: Acme Corp
To: Beta LLC
Date: January 15, 2024   Due: February 15, 2024
Items: Software license $800, Support $450
Total: $1,250.00
"""

invoice = client.chat.completions.create(
    model="gpt-4o",
    response_model=InvoiceData,
    messages=[
        {"role": "system", "content": "Extract invoice data exactly as structured."},
        {"role": "user", "content": raw_invoice},
    ],
    max_retries=3,  # instructor retries on ValidationError with error feedback
)

print(f"Sender: {invoice.sender}")
print(f"Amount: ${invoice.amount_usd:.2f}")
print(f"Due:    {invoice.due_date}")
# Sender: Acme Corp
# Amount: $1250.00
# Due:    2024-02-15
```

Key points:
- `response_model=InvoiceData` is the only change from a standard OpenAI call.
- Instructor injects the JSON schema into the system prompt and parses the response.
- `max_retries=3` causes instructor to append the Pydantic `ValidationError` message back to the model as a user turn on failure, giving the model a chance to self-correct.
- `date` fields are automatically coerced from ISO strings.

---

### (b) OpenAI function calling with multiple tools

```python
from openai import OpenAI
import json

client = OpenAI()

# --- Tool definitions (JSON Schema) ---
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search the product catalog by keyword and optional category.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "clothing", "books", "home"],
                        "description": "Optional product category filter",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_details",
            "description": "Retrieve full details for a specific product by its ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "Unique product identifier",
                    }
                },
                "required": ["product_id"],
            },
        },
    },
]


# --- Simulated tool implementations ---
def search_products(query: str, category: str | None = None, max_results: int = 5):
    # In production: call your database / search engine
    return [{"id": "P001", "name": "Wireless Headphones", "price": 79.99}]


def get_product_details(product_id: str):
    return {"id": product_id, "name": "Wireless Headphones", "stock": 42, "rating": 4.7}


TOOL_REGISTRY = {
    "search_products": search_products,
    "get_product_details": get_product_details,
}


def run_agent(user_message: str) -> str:
    """Single-turn agent that uses tools as needed."""
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = client.chat.completions.create(
            model="gpt-4o",
            tools=tools,
            tool_choice="auto",  # or "required" to force a call
            messages=messages,
        )
        msg = response.choices[0].message

        # No tool call → final answer
        if not msg.tool_calls:
            return msg.content

        # Execute each tool call
        messages.append(msg)  # append assistant message with tool_calls
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            result = TOOL_REGISTRY[fn_name](**fn_args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result),
            })
        # Loop: model sees tool results and decides to call more or answer


answer = run_agent("Find me wireless headphones and tell me if they're in stock.")
print(answer)
```

Parallel tool calls: GPT-4o can emit multiple `tool_calls` in one response (e.g., calling `search_products` and `get_product_details` simultaneously). The loop handles an arbitrary list of `tc in msg.tool_calls`.

---

### (c) Outlines for constrained local generation

[Outlines](https://github.com/dottxt-ai/outlines) implements grammar-based constrained decoding for local models via HuggingFace transformers.

```python
import outlines
from pydantic import BaseModel
from enum import Enum


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class SentimentResult(BaseModel):
    sentiment: Sentiment
    confidence: float  # 0.0 – 1.0
    reasoning: str


# Load a local model (runs on CPU/GPU locally — no API call)
model = outlines.models.transformers("mistralai/Mistral-7B-Instruct-v0.2")

# Schema-constrained generator — invalid JSON is token-level impossible
generator = outlines.generate.json(model, SentimentResult)

prompt = """<s>[INST] Analyze the sentiment of this review and output JSON.

Review: "This product is absolutely fantastic, exceeded all my expectations!"
[/INST]"""

result: SentimentResult = generator(prompt)
print(result.sentiment)    # Sentiment.POSITIVE
print(result.confidence)   # e.g. 0.97
print(type(result))        # <class '__main__.SentimentResult'>
```

For regex-constrained generation (e.g., extract a US phone number):

```python
phone_generator = outlines.generate.regex(
    model,
    pattern=r"\(\d{3}\) \d{3}-\d{4}",
)
phone = phone_generator("Customer support number from: Call us at (415) 555-0198")
print(phone)  # (415) 555-0198
```

---

### (d) JSON mode vs schema-constrained comparison

```python
from openai import OpenAI
import json

client = OpenAI()

prompt = "Return the top 3 programming languages and their year of creation as JSON."

# --- JSON mode: syntactically valid, no structure guarantee ---
resp_json_mode = client.chat.completions.create(
    model="gpt-4o-mini",
    response_format={"type": "json_object"},
    messages=[
        {"role": "system", "content": "Respond with valid JSON."},
        {"role": "user", "content": prompt},
    ],
)
data_free = json.loads(resp_json_mode.choices[0].message.content)
# Might return: {"languages": [...]} or {"result": [...]} — shape unpredictable

# --- Structured output (strict mode): schema enforced ---
from pydantic import BaseModel


class Language(BaseModel):
    name: str
    year: int


class LanguageList(BaseModel):
    languages: list[Language]


resp_strict = client.beta.chat.completions.parse(
    model="gpt-4o-2024-08-06",  # strict mode requires this model or later
    response_format=LanguageList,
    messages=[
        {"role": "system", "content": "Return structured data about programming languages."},
        {"role": "user", "content": prompt},
    ],
)
data_typed: LanguageList = resp_strict.choices[0].message.parsed

for lang in data_typed.languages:
    print(f"{lang.name} ({lang.year})")
    # Python (1991)
    # JavaScript (1995)
    # Rust (2010)
```

| Feature | JSON mode | Strict / schema-constrained |
|---|---|---|
| Always valid JSON | Yes | Yes |
| Matches your schema | No | Yes |
| Works on all models | Yes | Requires newer models |
| Local / open-source | Yes (prompt) | Yes (Outlines) |
| Speed overhead | None | Negligible (~1%) |

---

### (e) Complex nested schema example with validation

```python
from pydantic import BaseModel, Field, model_validator
from typing import Optional, Literal
from datetime import datetime
import instructor
from openai import OpenAI


class Address(BaseModel):
    street: str
    city: str
    state: str = Field(min_length=2, max_length=2, description="2-letter US state code")
    zip_code: str = Field(pattern=r"^\d{5}(-\d{4})?$")


class ContactInfo(BaseModel):
    email: Optional[str] = Field(default=None, pattern=r"^[^@]+@[^@]+\.[^@]+$")
    phone: Optional[str] = Field(default=None, pattern=r"^\+?[\d\s\-\(\)]{7,15}$")

    @model_validator(mode="after")
    def at_least_one_contact(self) -> "ContactInfo":
        if self.email is None and self.phone is None:
            raise ValueError("At least one of email or phone must be provided")
        return self


class OrderStatus(str):
    pass


class OrderItem(BaseModel):
    sku: str = Field(description="Stock Keeping Unit identifier")
    quantity: int = Field(ge=1, le=1000)
    unit_price_usd: float = Field(gt=0)

    @property
    def subtotal(self) -> float:
        return self.quantity * self.unit_price_usd


class Order(BaseModel):
    order_id: str
    customer_name: str
    contact: ContactInfo
    shipping_address: Address
    items: list[OrderItem] = Field(min_length=1)
    status: Literal["pending", "processing", "shipped", "delivered", "cancelled"]
    created_at: datetime
    notes: Optional[str] = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_total(self) -> "Order":
        total = sum(item.subtotal for item in self.items)
        if total > 100_000:
            raise ValueError(f"Order total ${total:.2f} exceeds $100,000 limit")
        return self

    @property
    def total_usd(self) -> float:
        return sum(item.subtotal for item in self.items)


client = instructor.from_openai(OpenAI())

raw_email = """
Hi, I'd like to place an order.
Customer: John Smith, john@example.com, (415) 555-0100
Ship to: 123 Main St, San Francisco, CA 94105
Items: 2x Widget Pro (SKU: WP-001) at $49.99 each,
       1x Gadget Plus (SKU: GP-042) at $129.00
Status: pending
Order created today.
"""

order = client.chat.completions.create(
    model="gpt-4o",
    response_model=Order,
    messages=[
        {
            "role": "system",
            "content": "Extract structured order data. Use ISO 8601 for dates.",
        },
        {"role": "user", "content": raw_email},
    ],
    max_retries=3,
)

print(f"Order {order.order_id}: ${order.total_usd:.2f}")
print(f"Ship to: {order.shipping_address.city}, {order.shipping_address.state}")
print(f"Status: {order.status}")
```

This demonstrates:
- **Nested models** (`Address`, `ContactInfo` inside `Order`)
- **Cross-field validators** (`at_least_one_contact`, `validate_total`)
- **Constrained string types** (`Literal` for status, `pattern` for zip/email)
- **Numeric bounds** (`ge=1`, `le=1000`, `gt=0`)

---

## Diagrams

The diagram below shows the complete pipeline from user message through constrained generation, validation, and the retry loop triggered by validation failures.

![Structured output pipeline with retry loop](../../assets/part6-structured-outputs-flow.svg)

*Figure 6.6 — The structured output pipeline. Constrained decoding (FSA / token masking) in the LLM ensures syntactically valid JSON. Pydantic handles semantic validation (types, ranges, cross-field rules). On failure, the validation error message is appended as a user turn and the model re-attempts.*

**Key observations from the diagram:**

1. **Two validation layers**: The LLM's constrained decoding handles syntax; Pydantic handles semantics. They are complementary — constrained decoding cannot know that `amount_usd` must be positive, but Pydantic can.
2. **Retry path closes the loop**: The error message from the validator becomes the model's next input. LLMs are surprisingly good at correcting their own structured output errors when shown the exact error.
3. **The retry count matters**: Set `max_retries=3` as a default. Infinite retry loops burn tokens and budget. After exhausting retries, raise and let your application handle graceful degradation.

---

## Best Practices & How to Improve

### Schema design principles

**Prefer flat over deeply nested schemas.**
Each nesting level multiplies the complexity the model must navigate. A two-level schema (top-level object with typed fields) is nearly always reliable. Three or more levels of nesting introduces meaningful failure rates with smaller models.

```python
# Prefer this: flat
class ExtractedEntity(BaseModel):
    name: str
    entity_type: Literal["person", "org", "location"]
    confidence: float

# Over this when possible: deeply nested
class Entity(BaseModel):
    metadata: EntityMetadata
    classification: EntityClassification
    references: list[EntityReference]
```

**Use `Literal` and `Enum` for controlled vocabularies.**
The model cannot invent values it hasn't been told about. An `enum` in the schema is the strongest signal you can give:

```python
from typing import Literal

class Ticket(BaseModel):
    priority: Literal["P0", "P1", "P2", "P3"]
    team: Literal["backend", "frontend", "data", "infra", "security"]
```

**Mark fields `required` by having no default.** Pydantic fields without `default` or `Optional` are required. Be explicit — don't accidentally mark important fields as optional.

**Use `description` on every field.** Descriptions are injected into the schema passed to the model as the primary source of field-level guidance:

```python
amount_usd: float = Field(
    description="Total amount in US dollars. Positive number only. Do not include currency symbol."
)
```

**Keep string fields open-ended when the content is freeform.** Don't constrain a `notes` field with an enum; do constrain `status` or `category` with one.

### Error recovery with error message feedback

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel, ValidationError

client = instructor.from_openai(OpenAI())

# instructor handles this automatically, but here is the manual version
def extract_with_retry(text: str, model_class: type[BaseModel], max_retries: int = 3):
    messages = [
        {"role": "system", "content": "Extract structured data as JSON."},
        {"role": "user", "content": text},
    ]
    for attempt in range(max_retries):
        raw = client.chat.completions.create(
            model="gpt-4o",
            response_model=None,  # raw JSON string
            messages=messages,
        )
        try:
            return model_class.model_validate_json(raw.choices[0].message.content)
        except ValidationError as e:
            if attempt == max_retries - 1:
                raise
            # Feed the error back to the model
            messages.append({"role": "assistant", "content": raw.choices[0].message.content})
            messages.append({
                "role": "user",
                "content": f"That response had validation errors. Fix them:\n{e}\nPlease try again.",
            })
    raise RuntimeError("Unreachable")
```

### Few-shot examples for schemas

For complex or unusual schemas, provide 1–2 worked examples in the system prompt:

```python
system_prompt = """Extract invoice data as JSON matching this schema.

Example input:
  "Invoice from TechCo, $500 for consulting on 2024-03-01"
Example output:
  {"sender": "TechCo", "amount_usd": 500.0, "invoice_date": "2024-03-01", "line_items": ["consulting"]}

Now extract from the provided text."""
```

Few-shot examples reduce the chance the model misinterprets field semantics, especially for domain-specific terminology.

### Testing structured outputs

```python
import pytest
from pydantic import ValidationError


def test_invoice_extraction_happy_path():
    result = extract_invoice("Invoice from Acme for $1,250 dated 2024-01-15")
    assert result.amount_usd == 1250.0
    assert result.invoice_date.year == 2024
    assert result.sender == "Acme"


def test_invoice_extraction_rejects_negative():
    with pytest.raises(ValidationError):
        InvoiceData(sender="X", amount_usd=-100, invoice_date="2024-01-01", ...)


def test_invoice_extraction_missing_required():
    # Ensure model doesn't omit required fields on ambiguous input
    result = extract_invoice("Please pay us something.")
    # Should either succeed with inferred values or raise after retries
    assert result.sender != ""
```

Best practice: maintain a **golden test set** — 20–50 real documents with manually verified extractions. Run this suite in CI whenever you change your schema or prompt.

### Streaming structured outputs

Streaming delivers tokens as they are generated, reducing time-to-first-byte. Instructor supports partial object streaming:

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel

client = instructor.from_openai(OpenAI())


class ResearchReport(BaseModel):
    topic: str
    summary: str
    key_findings: list[str]
    confidence: float


# Stream: yields partial objects as fields complete
for partial in client.chat.completions.create_partial(
    model="gpt-4o",
    response_model=ResearchReport,
    messages=[{"role": "user", "content": "Summarize quantum computing advances in 2024."}],
):
    # partial is a Pydantic model with None for fields not yet received
    if partial.topic:
        print(f"\rTopic: {partial.topic}", end="", flush=True)
    if partial.summary:
        print(f"\rSummary: {partial.summary[:60]}...", end="", flush=True)

print()  # newline after streaming completes
```

Streaming structured outputs is especially valuable for long generated fields (summaries, explanations) where you want to display content progressively.

### Pydantic validators — quick reference

```python
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Self


class RobustModel(BaseModel):
    score: float = Field(ge=0.0, le=1.0)          # numeric bounds
    tag: str = Field(min_length=1, max_length=50)  # string length
    email: str = Field(pattern=r".+@.+\..+")       # regex pattern

    @field_validator("tag")
    @classmethod
    def lowercase_tag(cls, v: str) -> str:
        return v.strip().lower()                    # normalize in validator

    @model_validator(mode="after")
    def cross_field_check(self) -> Self:
        if self.score < 0.5 and self.tag == "high-priority":
            raise ValueError("high-priority tag requires score >= 0.5")
        return self
```

### When to use strict mode vs JSON mode

| Use strict/schema-constrained when... | Use JSON mode when... |
|---|---|
| You will parse the response programmatically | You need valid JSON but shape varies |
| Field types matter (dates, enums, floats) | Exploring / prototyping |
| Cross-field validation is needed | Schema is not yet stable |
| Using newer models (GPT-4o-2024-08-06+) | Targeting older / smaller models |
| Response feeds into typed code directly | Response will be inspected by a human |

---

## Common Pitfalls & Debugging

### Schema too complex causing failures

**Symptom:** High validation error rate, model produces near-miss JSON that fails on one field.

**Causes:**
- More than 3–4 levels of nesting
- Unions with many variants (`Union[TypeA, TypeB, TypeC, TypeD]`)
- Very long enums (>20 values)
- Conflicting or ambiguous field descriptions

**Fixes:**
- Flatten the schema. Extract nested objects into separate extraction calls.
- Replace long enums with a free-form `str` + a post-validation mapping.
- Use a larger model (GPT-4o vs GPT-4o-mini) for complex schemas.
- Add few-shot examples targeted at the failing fields.

```python
# Debugging: inspect the schema being sent to the model
import json
from pydantic import BaseModel

class MyModel(BaseModel):
    field: str

print(json.dumps(MyModel.model_json_schema(), indent=2))
# Verify this matches your intent before blaming the model
```

### Enum values the LLM doesn't know

**Symptom:** The model returns an enum value not in your list, or instructor retries loop exhausts.

**Example:** `department: Literal["eng-platform", "eng-growth", "eng-data"]` — these are internal codes the model has never seen.

**Fix:** Add descriptions and examples in the field's `description`, or provide few-shot examples in the system prompt. If the codes are truly opaque, do a two-step: first extract a natural-language department name, then map it to your code in Python.

```python
# Two-step approach for internal codes
class ExtractedData(BaseModel):
    department_name: str  # Let the model use natural language

DEPARTMENT_MAP = {
    "platform": "eng-platform",
    "growth": "eng-growth",
    "data": "eng-data",
}

result = extract(text)
code = DEPARTMENT_MAP.get(result.department_name.lower().split()[0], "unknown")
```

### Validation errors from type coercion

**Symptom:** `amount_usd` receives `"$1,250.00"` (a string), failing `float` validation.

**Fix:** Use Pydantic's `@field_validator` with `mode="before"` for pre-processing:

```python
from pydantic import field_validator

class Invoice(BaseModel):
    amount_usd: float

    @field_validator("amount_usd", mode="before")
    @classmethod
    def parse_currency(cls, v):
        if isinstance(v, str):
            return float(v.replace("$", "").replace(",", ""))
        return v
```

Alternatively, tell the model explicitly in the field description: `"Numeric value only, no currency symbol or commas."` This reduces the problem at the source.

### Streaming partial JSON

**Symptom:** Consuming a streaming response and calling `json.loads()` on each chunk fails because partial JSON is not valid.

**Fix 1:** Buffer the entire stream, then parse. Simple but loses streaming UX.

**Fix 2:** Use a streaming-aware partial parser. `instructor.create_partial` handles this correctly. For raw streaming:

```python
from openai import OpenAI
import json

client = OpenAI()

buffer = ""
with client.chat.completions.stream(
    model="gpt-4o",
    response_format={"type": "json_object"},
    messages=[{"role": "user", "content": "Give me a JSON with name and age."}],
) as stream:
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        buffer += delta
        # Do NOT try to parse buffer here — it's partial

# Parse only after stream completes
data = json.loads(buffer)
```

**Fix 3:** For streaming + validation, use `instructor`'s `create_partial` which emits `Partial[Model]` objects with `None` for incomplete fields.

### Model refuses to output JSON for certain content

**Symptom:** Model outputs a refusal message (`"I can't help with that"`) instead of JSON.

**This is a content policy issue, not a structured output issue.** The model's safety layers run before schema enforcement. Fix: ensure your prompts and extracted content don't trigger safety filters. If you need structured extraction of sensitive topics (e.g., medical, legal), use system-prompt framing that establishes professional context.

---

## 2026 State of the Art

### Native strict mode is now standard

As of 2025–2026, all major frontier model APIs (OpenAI, Anthropic, Google Gemini, Mistral) offer native schema-constrained generation with near-100% schema adherence rates on well-formed schemas. The earlier era of "hope the model outputs valid JSON" is largely over for production use on frontier models.

OpenAI's **Structured Outputs** (strict mode, `gpt-4o-2024-08-06+`) enforces JSON Schema at the token level server-side. Anthropic's Claude offers tool use with strict schema matching. Google's Gemini API exposes `response_schema` for constrained generation.

### Constrained decoding for local models

**Outlines**, **llama.cpp grammar support** (`--grammar-file`), and **SGLang** with constrained generation have made grammar-constrained local inference routine. The throughput penalty is under 5% for typical JSON schemas on modern hardware.

**GBNF** (GGML BNF, used by llama.cpp) is an increasingly common grammar format for constrained local generation, with tool-ecosystem support growing rapidly.

### Tool calling evolution

The function-calling paradigm has evolved toward **multi-agent tool use**: models don't just call single tools but orchestrate sequences of tool calls, use the results of one call to parameterize the next, and spawn sub-agents. OpenAI's **Responses API** and **Agents SDK** codify these patterns. Anthropic's **Model Context Protocol (MCP)** standardizes tool interfaces across providers — see [§6.5 MCP](05-model-context-protocol.md).

**Parallel tool calling** is now standard: models issue multiple tool calls in one response when they can be executed concurrently, halving latency in multi-tool workflows.

### Structured output for reasoning models

Chain-of-thought / reasoning models (OpenAI o1/o3, DeepSeek-R1) produce an internal scratchpad before their final answer. With structured outputs, the scratchpad remains free-form text while only the final answer is schema-constrained. This gives the model room to reason before committing to structure — a significant improvement over CoT + JSON prompting.

### Instructor ecosystem maturity

The `instructor` library (Python, TypeScript) has become the de facto standard abstraction layer. Version 1.x supports OpenAI, Anthropic, Google, Mistral, Cohere, LiteLLM, and local models via the same `client.chat.completions.create(response_model=...)` interface. It handles schema injection, retry logic, partial streaming, and async natively.

### Emerging: structured output for agentic state

Rather than just extracting data, structured outputs are increasingly used to represent **agent state** — the model's internal belief about task progress, sub-goals, and tool plans. This makes agent behavior inspectable and serializable:

```python
class AgentState(BaseModel):
    current_goal: str
    completed_steps: list[str]
    next_action: Literal["search", "calculate", "respond", "delegate"]
    confidence: float
    reasoning: str  # free-form chain-of-thought
```

By constraining the action field to an enum while leaving `reasoning` free, you get both structured control flow and interpretable reasoning.

---

## Hands-On Exercise

### Exercise 1: Resume Extractor (Beginner)

Build a function that takes raw resume text and extracts structured data using Pydantic + Instructor.

**Schema to implement:**

```python
from pydantic import BaseModel
from typing import Optional
from datetime import date

class WorkExperience(BaseModel):
    company: str
    title: str
    start_date: str  # "YYYY-MM" format
    end_date: Optional[str] = None  # None if current
    responsibilities: list[str]

class Resume(BaseModel):
    full_name: str
    email: str
    years_experience: int
    skills: list[str]
    work_history: list[WorkExperience]
    highest_education: str
```

**Tasks:**
1. Implement `extract_resume(text: str) -> Resume` using instructor.
2. Add a `@field_validator` on `email` that enforces the `@` pattern.
3. Add a `@model_validator` that checks `years_experience` is consistent with the number of work history entries.
4. Write three pytest tests: happy path, missing email, impossible years_experience.

**Test it on:**

```
Jane Doe | jane@example.com
Senior Software Engineer at Google (2019-present)
  - Led migration of payment service to microservices (reduced latency 40%)
  - Managed team of 8 engineers
Software Engineer at Startup Inc (2016-2019)
  - Built real-time analytics dashboard
Skills: Python, Go, Kubernetes, PostgreSQL
Education: MS Computer Science, Stanford 2016
```

---

### Exercise 2: Multi-Tool Agent (Intermediate)

Build a product assistant agent with three tools:

```python
def search_catalog(query: str, max_results: int = 5) -> list[dict]: ...
def check_inventory(sku: str) -> dict: ...  # {"sku": str, "in_stock": bool, "quantity": int}
def calculate_shipping(zip_code: str, weight_lbs: float) -> dict: ...  # {"cost_usd": float, "days": int}
```

**Tasks:**
1. Define the JSON Schema for each tool in the `tools` list format.
2. Implement the multi-turn agent loop from section (b).
3. Handle the case where the model issues parallel tool calls (multiple entries in `msg.tool_calls`).
4. Add a token counter to log input + output tokens per turn.
5. Test with: "I need 3 units of the best wireless headphones under $100 shipped to 94105. What's the total cost?"

---

### Exercise 3: Constrained Local Generation (Advanced)

Using Outlines with a local model:

1. Define a grammar for a simple DSL: function calls of the form `func_name(arg1, arg2)` where args are strings or integers.
2. Write the EBNF grammar string.
3. Compile it with `outlines.generate.cfg` or `outlines.generate.regex`.
4. Test that the model cannot produce output outside the grammar.
5. Compare output quality with and without the grammar constraint on 10 diverse prompts.

**Bonus:** Measure the per-token latency overhead of the constrained generator vs unconstrained on a 50-token output.

---

## Further Reading

- **Outlines paper** — Willard & Louf, "Efficient Guided Generation for Large Language Models" (2023). The theoretical foundation for FSA-based constrained decoding. [arXiv:2307.09702](https://arxiv.org/abs/2307.09702)
- **Instructor documentation** — [https://python.useinstructor.com](https://python.useinstructor.com). Comprehensive guides on retry strategies, streaming, async, and multi-provider support.
- **OpenAI Structured Outputs guide** — [https://platform.openai.com/docs/guides/structured-outputs](https://platform.openai.com/docs/guides/structured-outputs). Official documentation on strict mode, supported schema features, and limitations.
- **JSON Schema specification** — [https://json-schema.org/specification](https://json-schema.org/specification). Understanding the full vocabulary available for schema design.
- **llama.cpp grammar sampling** — [https://github.com/ggerganov/llama.cpp/blob/master/grammars](https://github.com/ggerganov/llama.cpp/blob/master/grammars). GBNF grammar format and examples for local constrained generation.
- **SGLang** — "Efficient Execution of Structured Language Model Programs" (Zheng et al., 2023). Constrained generation + batching for production inference. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
- **Pydantic v2 documentation** — [https://docs.pydantic.dev/latest/](https://docs.pydantic.dev/latest/). Field types, validators, model serialization, and JSON Schema generation.
- **Anthropic tool use guide** — [https://docs.anthropic.com/en/docs/build-with-claude/tool-use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use). Claude-specific tool calling patterns, parallel tools, and tool result handling.
- **TypeChat** (Microsoft) — A TypeScript-first approach to schema-driven LLM output using TypeScript type annotations directly as schemas. [https://github.com/microsoft/TypeChat](https://github.com/microsoft/TypeChat)

---

## Related Topics

- [Prompt Engineering](01-prompt-engineering.md) — schema descriptions and few-shot examples for structured outputs are fundamentally prompt engineering problems
- [Agents & Tool Use](04-agents-tool-use.md) — function calling is the primary interface between LLM reasoning and external action; the action-observation loop built here is the agent loop
- [MCP](05-model-context-protocol.md) — Model Context Protocol standardizes tool definitions across providers, building on the same schema concepts introduced here
- [Evaluating LLM Apps](07-evaluating-llm-apps.md) — testing structured outputs, schema coverage metrics, and regression testing extraction pipelines
