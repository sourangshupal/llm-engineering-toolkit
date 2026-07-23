"""One-off builder for the webinar notebooks. Run once, then delete or keep for edits.

uv run python scripts/_build_webinar_notebooks.py
"""

import nbformat as nbf

KERNELSPEC = {
    "kernelspec": {
        "display_name": "LLM Libraries",
        "language": "python",
        "name": "llm-libraries",
    }
}


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def new_notebook(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = dict(KERNELSPEC)
    return nb


# ============================================================================
# DEMO 1 — Instructor + Outlines
# ============================================================================

demo1_cells = []

demo1_cells.append(
    md(
        """
# From Prompts to Programs — Demo 1: Instructor & Outlines

**Webinar notebook 1 of 2**

**What you'll learn:**
- Why raw LLM output is unreliable, and two different ways to fix it
- **Instructor**: patch your client, get validated Pydantic objects back, with
  automatic retry when validation fails
- **Outlines**: constrain generation at the token level so invalid output is
  *impossible*, not just checked-and-retried
- When to reach for which one (spoiler: they're complementary, not competing)

**Runtime:** ~30-40 minutes, live in the session or on your own afterwards.

Every example below runs **twice**: once "without" the library (so you can see
exactly what breaks and why), and once "with" it (so you can see exactly what
changed). Read the comments — they explain the *why*, not just the *what*.
"""
    )
)

demo1_cells.append(
    code(
        """
# COST ESTIMATE — this notebook makes real API calls.
# See src/cost_tracker.py for the full breakdown per section.
from src.cost_tracker import print_cost_warning

print_cost_warning("00_webinar/Demo_1_Instructor_and_Outlines.ipynb")
"""
    )
)

demo1_cells.append(
    code(
        """
# Setup — reads OPENAI_API_KEY (and USE_OLLAMA / USE_SMALL_MODEL toggles) from your .env
from src.config import USE_OLLAMA, USE_SMALL_MODEL, get_openai_model, print_config

print_config()

if USE_OLLAMA:
    print("\\nRunning against a local Ollama model — free, but slower and less reliable for structured output.")
"""
    )
)

# ---------------------------------------------------------------------------
# PART A — INSTRUCTOR
# ---------------------------------------------------------------------------

demo1_cells.append(md("---\n# Part A — Instructor: Typed, Validated LLM Outputs"))

demo1_cells.append(
    md(
        """
## A.0 — The core problem: raw LLM JSON is not reliable

Before touching Instructor, let's see the actual failure mode it fixes. We'll ask
the model for JSON the "old-fashioned" way — a prompt that *asks nicely* for JSON —
and try to parse whatever comes back with `json.loads`.

Run the cell below **more than once**. Sometimes it works. Sometimes the model adds
a stray sentence before the JSON, wraps it in a markdown code fence, or just gets a
field name slightly wrong. None of that is a *bug* in the model — it was never
guaranteed to return valid JSON in the first place, because nothing is enforcing it.
"""
    )
)

demo1_cells.append(
    code(
        """
import json

from src.config import get_openai_client, get_openai_model

client = get_openai_client()
model = get_openai_model()

prompt = "Give me a JSON object for a person named Alice, age 30, email alice@example.com."

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": prompt}],
)
raw_text = response.choices[0].message.content
print("Raw model output:\\n", raw_text)

# This is the naive approach every engineer starts with — and it's fragile.
try:
    data = json.loads(raw_text)
    print("\\nParsed OK:", data)
except json.JSONDecodeError as exc:
    # This branch WILL trigger sooner or later — markdown fences, extra prose,
    # trailing commas, all break json.loads. There is no schema enforcement here.
    print("\\n[FAILED] json.loads() could not parse the model's response:", exc)
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** even when this happens to work, nothing *guarantees* it will
work next time, on a different input, or on a different model. You'd need to add
your own retry loop, your own schema validation, your own error messages fed back to
the model — that's exactly what Instructor packages up for you.
"""
    )
)

demo1_cells.append(
    md(
        """
## A.1 — One-line client patching

`instructor.from_openai(...)` wraps your existing OpenAI client. After this, you can
pass `response_model=<a Pydantic class>` to `client.chat.completions.create()` (or
the newer unified `client.messages.create()`) and get back a **validated instance of
that class** — not a string you have to parse yourself.
"""
    )
)

demo1_cells.append(
    code(
        """
from src.config import get_instructor_client

# One-line patch. Everything else about the client stays the same.
instructor_client = get_instructor_client("openai")
print("Client patched. instructor_client is still an OpenAI-compatible client, just smarter.")
"""
    )
)

demo1_cells.append(
    md(
        """
## A.2 — Simple flat extraction: manual regex vs `response_model`

We'll extract a `Person` (name, age, email) from free text.

**Without Instructor:** you write a regex per field. Every new field is more regex.
Every slightly different phrasing breaks a pattern you didn't anticipate.

**With Instructor:** you write a Pydantic model *once*, and it works for any
phrasing the model can understand — because the model itself is doing the
extraction, guided by the schema.
"""
    )
)

demo1_cells.append(
    code(
        """
import re


def manual_person_extraction(text: str) -> dict:
    \"\"\"Naive manual extraction. Add a new field? Add a new regex. Every time.\"\"\"
    name_match = re.search(r"named?\\s+([A-Z][a-z]+)", text)
    age_match = re.search(r"\\bage[d]?\\s*[:,]?\\s*(\\d{1,3})\\b", text)
    email_match = re.search(r"[\\w.+-]+@[\\w-]+\\.[\\w.-]+", text)
    return {
        "name": name_match.group(1) if name_match else None,
        "age": int(age_match.group(1)) if age_match else None,
        "email": email_match.group(0) if email_match else None,
    }


sample_text = "This is Alice, she's 30 years old and her email is alice@example.com."
print("Without Instructor:", manual_person_extraction(sample_text))

# Try a slightly different phrasing — the regex breaks immediately:
different_phrasing = "Bob (age: 45) can be reached at bob@company.org."
print("Without Instructor (different phrasing):", manual_person_extraction(different_phrasing))
"""
    )
)

demo1_cells.append(
    code(
        """
from pydantic import BaseModel, EmailStr


class Person(BaseModel):
    name: str
    age: int
    email: EmailStr


def instructor_person_extraction(text: str) -> Person:
    # response_model does the validation for us: if the model's output doesn't
    # fit this schema, Instructor asks it again automatically (see section A.5).
    return instructor_client.messages.create(
        model=model,
        response_model=Person,
        messages=[{"role": "user", "content": f"Extract the person's details: {text}"}],
    )


print("With Instructor:", instructor_person_extraction(sample_text))
print("With Instructor (different phrasing):", instructor_person_extraction(different_phrasing))
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:**
- One schema, works across phrasings — you're not maintaining a regex library.
- `age: int` and `email: EmailStr` are *enforced* — a non-numeric age or invalid
  email format raises a validation error Instructor can retry on.
- The return value is a real `Person` object — `.name`, `.age`, `.email` with
  IDE autocomplete, not dictionary key lookups that can typo silently into `None`.
"""
    )
)

demo1_cells.append(
    md(
        """
## A.3 — Nested schemas: structure regex simply cannot express

Real-world data is nested: an order has a shipping address *and* a list of line
items. Regex has no concept of "structure" — it just grabs text near other text.
Pydantic models nest naturally, and Instructor validates the whole tree.
"""
    )
)

demo1_cells.append(
    code(
        """
def manual_order_extraction(text: str) -> dict:
    \"\"\"Regex-only best-effort at nested data. Watch how weak this gets.\"\"\"
    name_match = re.search(r"for\\s+([A-Z][a-z]+\\s[A-Z][a-z]+)", text)
    city_match = re.search(r"(?:to|in)\\s+([A-Z][a-z]+)(?:,|\\.|$)", text)
    item_matches = re.findall(r"(\\d+)\\s*x\\s*([A-Za-z ]+?)(?:,|\\.|$)", text)
    return {
        "customer_name": name_match.group(1) if name_match else None,
        # Notice: we only ever captured a city, never street/postal code —
        # there's no clean way to regex-extract "the rest of an address".
        "shipping_address": {"city": city_match.group(1) if city_match else None},
        "items": [{"quantity": int(q), "description": d.strip()} for q, d in item_matches],
    }


order_text = (
    "Order for Jane Smith, ship to 12 Baker Street, London, postal code NW1 6XE. "
    "Items: 2 x Wireless Mouse, 1 x USB-C Hub."
)
print("Without Instructor:")
print(json.dumps(manual_order_extraction(order_text), indent=2))
"""
    )
)

demo1_cells.append(
    code(
        """
class Address(BaseModel):
    street: str
    city: str
    postal_code: str


class LineItem(BaseModel):
    description: str
    quantity: int


class Order(BaseModel):
    customer_name: str
    shipping_address: Address  # nested model — validated recursively
    items: list[LineItem]  # a list of nested models


def instructor_order_extraction(text: str) -> Order:
    return instructor_client.messages.create(
        model=model,
        response_model=Order,
        messages=[{"role": "user", "content": f"Extract the order details as structured data:\\n\\n{text}"}],
    )


order = instructor_order_extraction(order_text)
print("With Instructor:")
print(order.model_dump_json(indent=2))
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** `Address` and `LineItem` are validated independently, and the
whole `Order` fails validation (triggering an automatic retry) if *any* nested field
is wrong. There's no equivalent "nested regex" — you'd be writing a hand-rolled
parser at that point.
"""
    )
)

demo1_cells.append(
    md(
        """
## A.4 — Classification with `Literal` fields

A very common task: route free text into a fixed set of categories. `Literal` types
turn this into a *guaranteed* closed set — the model cannot return a category you
didn't define.
"""
    )
)

demo1_cells.append(
    code(
        """
_CATEGORY_WORDS = {
    "billing": ["invoice", "charge", "refund", "payment", "billing"],
    "technical": ["bug", "error", "crash", "broken", "not working"],
    "account": ["password", "login", "account", "locked"],
}


def manual_classify_ticket(text: str) -> dict:
    \"\"\"Keyword match — no guarantee the result is one of your allowed categories.\"\"\"
    lower = text.lower()
    category = "other"
    for cat, words in _CATEGORY_WORDS.items():
        if any(w in lower for w in words):
            category = cat
            break
    priority = "high" if any(w in lower for w in ["urgent", "asap", "immediately"]) else "low"
    return {"category": category, "priority": priority}


ticket = "URGENT: I was charged twice on my last invoice, please refund immediately."
print("Without Instructor:", manual_classify_ticket(ticket))
"""
    )
)

demo1_cells.append(
    code(
        """
from typing import Literal


class TicketClassification(BaseModel):
    category: Literal["billing", "technical", "account", "other"]
    priority: Literal["low", "medium", "high"]


def instructor_classify_ticket(text: str) -> TicketClassification:
    return instructor_client.messages.create(
        model=model,
        response_model=TicketClassification,
        messages=[{"role": "user", "content": f"Classify this support ticket:\\n\\n{text}"}],
    )


print("With Instructor:", instructor_classify_ticket(ticket))
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** downstream code that does `if category == "billing": route_to_billing_team()`
never has to handle a surprise fifth category — `Literal` makes that structurally
impossible, not just unlikely.
"""
    )
)

demo1_cells.append(
    md(
        """
## A.5 — Field validators + automatic retry

This is the feature that most separates Instructor from "just call the API with a
schema": when a `@field_validator` raises, Instructor **automatically re-asks the
model, feeding back the validation error**, until the constraint passes (or retries
run out).

First, let's see what a plain Python check gives you: nothing but a dead end.
"""
    )
)

demo1_cells.append(
    code(
        """
def manual_validate_total(subtotal: float, tax_rate: float, total: float) -> str:
    expected = subtotal * (1 + tax_rate)
    if abs(total - expected) > 0.01:
        # This is the entire "recovery" story without Instructor: a raised error,
        # caught by... whatever calling code remembers to catch it. No retry.
        return f"REJECTED — expected {expected:.2f}, got {total:.2f}"
    return "OK"


print("Without Instructor:", manual_validate_total(subtotal=125.0, tax_rate=0.1, total=999.0))
"""
    )
)

demo1_cells.append(
    code(
        """
from pydantic import field_validator

subtotal, tax_rate = 125.0, 0.10
expected_total = subtotal * (1 + tax_rate)


class ValidatedTotal(BaseModel):
    total: float

    @field_validator("total")
    @classmethod
    def check_total(cls, v: float) -> float:
        if abs(v - expected_total) > 0.01:
            # Instructor catches this ValueError, sends it back to the model as
            # context, and asks again — up to max_retries times.
            raise ValueError(f"total must equal subtotal * (1 + tax_rate) = {expected_total:.2f}, got {v}")
        return v


result = instructor_client.messages.create(
    model=model,
    response_model=ValidatedTotal,
    max_retries=3,  # <-- this is what makes the retry loop automatic
    messages=[
        {
            "role": "user",
            "content": f"Subtotal is {subtotal} and tax rate is {tax_rate}. Give me the invoice total as a single number.",
        }
    ],
)
print("With Instructor (auto-retried until valid):", result)
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** the model doesn't need to be right on the first try. Instructor
turns "reject and give up" into "reject, explain why, and try again" — automatically,
with zero extra code from you beyond the validator itself.
"""
    )
)

demo1_cells.append(
    md(
        """
## A.6 — Streaming partial objects

`client.messages.create_partial()` streams progressively-filled Pydantic objects as
the model generates them — useful for responsive UIs where you don't want to wait
for the entire response before showing *anything*.

Watch the output below update in place as more fields arrive.
"""
    )
)

demo1_cells.append(
    code(
        """
from IPython.display import clear_output


class Invoice(BaseModel):
    invoice_number: str
    customer_name: str
    items: list[LineItem]
    subtotal: float
    total_amount: float


invoice_text = "Invoice #2024001 for Jane Smith. Item: 10 x Widget. Subtotal: $500. Total: $525."

stream = instructor_client.messages.create_partial(
    model=model,
    response_model=Invoice,
    messages=[{"role": "user", "content": f"Extract the invoice details:\\n\\n{invoice_text}"}],
)

for partial in stream:
    clear_output(wait=True)
    # warnings=False: mid-stream partials have incomplete nested items, which
    # Pydantic's strict serializer would otherwise warn about on every chunk.
    print(json.dumps(partial.model_dump(warnings=False), indent=2))
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** without this, a UI either blocks until the full response lands,
or you're hand-rolling your own incremental JSON parser on top of a raw text stream
— genuinely hard to get right. `create_partial()` does it for you, safely.
"""
    )
)

demo1_cells.append(
    md(
        """
## A.7 — Bonus: same code works across providers

This isn't a live example (to avoid requiring every provider's API key just for the
webinar), but it's worth knowing: the exact same `response_model` pattern above
works unchanged across OpenAI, Anthropic, Google, and 15+ other providers — including
local models via Ollama.

```python
# All three return the same validated Person object, from the same Person model:
instructor.from_openai(OpenAI())
instructor.from_anthropic(Anthropic())
instructor.from_provider("ollama/llama3.1")  # fully local, no API key needed
```

You write your Pydantic models once. Swapping providers is a one-line change, not a
rewrite of your extraction logic.
"""
    )
)

# ---------------------------------------------------------------------------
# PART B — OUTLINES
# ---------------------------------------------------------------------------

demo1_cells.append(md("---\n# Part B — Outlines: Guaranteed Structured Generation"))

demo1_cells.append(
    md(
        """
## B.0 — How is this different from Instructor?

**Instructor** asks the model for output, checks it against a schema, and **retries**
if it's wrong. The model *can* get it wrong — Instructor's job is to catch and fix
that after the fact.

**Outlines** works at the **token level**: it constrains *which tokens the model is
even allowed to generate next*, using a finite-state automaton derived from your
schema/regex/grammar. Invalid output isn't retried — it's **never generated in the
first place**, because the invalid tokens were never in the candidate set.

They're complementary: Outlines guarantees syntactic validity by construction;
Instructor's validators can still check semantic correctness (like our total-math
example above) that no amount of token constraints alone can express.
"""
    )
)

demo1_cells.append(
    md(
        """
## B.1 — JSON-schema-constrained generation

Same `Person` extraction task as Instructor's A.2, but this time enforced at the
token level via `outlines.from_openai`.
"""
    )
)

demo1_cells.append(
    code(
        """
import outlines

from src.config import get_openai_client, get_openai_model

outlines_model = outlines.from_openai(get_openai_client(), get_openai_model())


def outlines_person_extraction(text: str) -> Person:
    result = outlines_model(f"Extract the person's details: {text}", Person)
    return Person.model_validate_json(result)


# Run it a few times — unlike the raw json.loads() attempt in A.0, this is
# guaranteed valid on every single call, not just "usually works".
for _ in range(3):
    print(outlines_person_extraction(sample_text))
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** there is no `try/except json.JSONDecodeError` anywhere in this
cell, and there doesn't need to be. Malformed JSON from this call is not a rare edge
case to handle — it's mathematically impossible given the schema.
"""
    )
)

demo1_cells.append(
    md(
        """
## B.2 — Choice/enum-constrained generation

Force the output to be **exactly one of a fixed set of labels** — useful for
sentiment, moderation flags, routing decisions, anything with a closed label set.
"""
    )
)

demo1_cells.append(
    code(
        """
_POSITIVE_WORDS = {"good", "great", "love", "excellent", "happy", "amazing", "best"}
_NEGATIVE_WORDS = {"bad", "terrible", "hate", "awful", "worst", "poor", "broken"}


def manual_sentiment(text: str) -> str:
    \"\"\"Keyword counting — can return labels outside any allowed set, e.g. 'mixed'.\"\"\"
    words = set(re.findall(r"[a-z']+", text.lower()))
    pos, neg = len(words & _POSITIVE_WORDS), len(words & _NEGATIVE_WORDS)
    if pos == 0 and neg == 0:
        return "unsure"  # not a valid label if your allowed set is only 3 values
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "mixed"  # also not a valid label — exactly what Outlines prevents


review = "The battery life is amazing but the screen cracked after one week."
print("Without Outlines:", manual_sentiment(review))
"""
    )
)

demo1_cells.append(
    code(
        """
class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]


def outlines_sentiment(text: str) -> str:
    result = outlines_model(f"Classify the sentiment of this text: {text}", Sentiment)
    return Sentiment.model_validate_json(result).sentiment


print("With Outlines:", outlines_sentiment(review))
# This can NEVER print "mixed" or "unsure" — those tokens are not reachable
# given the Literal constraint, unlike the manual keyword heuristic above.
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** no `if label not in allowed_values: handle_unexpected_case()`
guard needed anywhere downstream — the guarantee is structural, not "very likely".
"""
    )
)

demo1_cells.append(
    md(
        """
## B.3 — Nested schemas with Outlines (the Instructor vs Outlines contrast)

Same `Order` model from Instructor's section A.3. Compare the two approaches:

- **Instructor**: generate freely, validate the result, retry on failure.
- **Outlines**: constrain generation so the output can't structurally fail in the
  first place.

Both get you a valid `Order` — the difference is *when* correctness is enforced.
"""
    )
)

demo1_cells.append(
    code(
        """
def outlines_order_extraction(text: str) -> Order:
    result = outlines_model(f"Extract the order details as structured data:\\n\\n{text}", Order)
    return Order.model_validate_json(result)


outlines_order = outlines_order_extraction(order_text)
print(outlines_order.model_dump_json(indent=2))
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** for pure structural correctness (right types, right shape,
right nesting), Outlines and Instructor converge on the same guarantee — but
Outlines gets there without ever needing a second API call. Instructor's edge is
validators like A.5's math check, which check *meaning*, not just *shape* — no
amount of token-level constraint alone can verify that a total equals
`subtotal * (1 + tax_rate)`.
"""
    )
)

demo1_cells.append(
    md(
        """
## B.4 — Regex- and CFG-constrained generation (concept + limitation)

Outlines can also constrain generation to match a **regex** (e.g. phone numbers,
IDs) or a full **context-free grammar** (e.g. valid SQL) at the token level.

**Important limitation for this webinar:** true logit-level regex/CFG constraints
require access to the model's raw token probabilities at each generation step. The
OpenAI API does **not** expose this — it only exposes JSON-schema-style structured
output (which is why B.1-B.3 above work fine over the API). Real regex/CFG
constraints only work with **local backends** that Outlines controls directly:
`outlines.from_transformers(...)`, `outlines.from_llamacpp(...)`, or
`outlines.from_vllm(...)`.

The cell below shows the *intended* pattern (commented out, since it needs a local
model download we're skipping for a live webinar), followed by a simple
non-token-level `re.findall` so you can still see the concept in action.
"""
    )
)

demo1_cells.append(
    code(
        """
# --- The real pattern, requires a local backend (not run here) ---
# from transformers import AutoModelForCausalLM, AutoTokenizer
# local_model = outlines.from_transformers(
#     AutoModelForCausalLM.from_pretrained("microsoft/Phi-3-mini-4k-instruct"),
#     AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct"),
# )
# phone_pattern = r"\\+\\d{1,3}-\\d{5}-\\d{5}"
# result = local_model("Call us at: ", outlines.types.Regex(phone_pattern))
# # `result` is now GUARANTEED to match phone_pattern, enforced token-by-token.

# --- What we can run live, over the OpenAI API (not token-level, illustrative only) ---
phone_pattern = r"\\+\\d{1,3}-\\d{5}-\\d{5}"
sample_text = "Call us at +91-98765-43210 for support."
matches = re.findall(phone_pattern, sample_text)
print("Post-hoc regex match (not a generation-time guarantee):", matches)
print(
    "\\nNote: this ran re.findall on text that ALREADY existed — it did not constrain "
    "generation. It illustrates the target pattern, not the real Outlines mechanism."
)
"""
    )
)

demo1_cells.append(
    md(
        """
**Why it matters:** know the boundary of what's live-demoable over a hosted API vs
what needs a local model. B.1-B.3 (JSON schema, choice/enum) work great over OpenAI
today. Full regex/CFG token constraints are real and powerful, but need a backend
Outlines has logit-level access to.
"""
    )
)

demo1_cells.append(
    md(
        """
## Recap — Demo 1

| | Instructor | Outlines |
|---|---|---|
| **Mechanism** | Generate → validate → retry | Constrain generation at the token level |
| **Guarantees** | Eventually valid (within retry budget) | Valid on the *first* token generated |
| **Can check meaning** (e.g. math) | Yes, via `@field_validator` | No — structural only |
| **Works over hosted APIs (OpenAI, etc.)** | Yes | Yes, for JSON schema / choice |
| **Full regex/CFG token constraints** | N/A | Needs a local backend |

Both replace "hope the model does the right thing and hand-parse the result" with a
real guarantee. Next up in **Demo 2**: DSPy, which goes a level further — instead of
hand-writing *one* good prompt, you declare what the program should do and let DSPy
search for the best prompt and few-shot examples automatically.
"""
    )
)

nb1 = new_notebook(demo1_cells)
with open("notebooks/00_webinar/Demo_1_Instructor_and_Outlines.ipynb", "w") as f:
    nbf.write(nb1, f)

print(f"Wrote Demo 1: {len(demo1_cells)} cells")


# ============================================================================
# DEMO 2 — DSPy
# ============================================================================

demo2_cells = []

demo2_cells.append(
    md(
        """
# From Prompts to Programs — Demo 2: DSPy

**Webinar notebook 2 of 2**

**What you'll learn:**
- Why a hand-written prompt is a dead end once your task gets non-trivial
- `dspy.Signature` + `dspy.Predict` — declare *what*, not *how to ask*
- `dspy.ChainOfThought` — reasoning as a first-class, inspectable field
- Composing multiple calls into a real multi-step **program** (`dspy.Module`)
- Grounded generation (RAG) and tool-using agents (`dspy.ReAct`)
- **The payoff**: automatic prompt/few-shot optimization (`BootstrapFewShot`) —
  DSPy searches for a better prompt than you'd hand-write, and proves it generalizes

**Runtime:** ~35-45 minutes.

This is the "programs" half of *From Prompts to Programs*. Demo 1 showed two ways to
make a single LLM call more reliable. DSPy asks a different question: what if you
stopped hand-writing prompts entirely, and instead wrote a *program* that an
optimizer can search, test, and improve — the same way a compiler optimizes code?
"""
    )
)

demo2_cells.append(
    code(
        """
from src.cost_tracker import print_cost_warning

print_cost_warning("00_webinar/Demo_2_DSPy.ipynb")
"""
    )
)

demo2_cells.append(
    code(
        """
import dspy

from src.config import get_dspy_lm, print_config

print_config()

lm = get_dspy_lm()
dspy.configure(lm=lm)
print(f"\\nDSPy configured with: {lm}")
"""
    )
)

demo2_cells.append(
    md(
        """
## 1 — Signatures replace hand-written prompts

**Without DSPy:** you write an f-string prompt. Every task is a new string to get
right, and there's no structure the code around it can rely on.

**With DSPy:** you declare a `Signature` — the input/output *shape* of the task, in
plain Python type-annotated fields. DSPy turns that into a prompt for you.
"""
    )
)

demo2_cells.append(
    code(
        """
def manual_prompt(question: str) -> str:
    \"\"\"Hand-written prompt. Works, but is just a string with no structure DSPy-side.\"\"\"
    return f\"\"\"Answer the following question concisely and factually.

Question: {question}
Answer:\"\"\"


question = "What is the capital of India?"
print("Without DSPy — the prompt we'd have to send ourselves:")
print(manual_prompt(question))
"""
    )
)

demo2_cells.append(
    code(
        """
# A Signature declares the task's input/output shape — DSPy handles the actual
# prompt text, and can later be optimized (see section 5) without touching this code.
predictor = dspy.Predict("question -> answer")
result = predictor(question=question)
print("With DSPy:", result.answer)

# Bonus: signatures are swappable per model, no prompt rewriting needed.
print("\\nUnderlying prompt DSPy actually sent (inspect_history shows the real call):")
dspy.inspect_history(n=1)
"""
    )
)

demo2_cells.append(
    md(
        """
**Why it matters:** the *task definition* (`"question -> answer"`) is decoupled from
*how to phrase it to the model*. That decoupling is what makes optimization (section
5) possible at all — DSPy can rewrite the prompt behind a signature without you
touching your application code.
"""
    )
)

demo2_cells.append(
    md(
        """
## 2 — ChainOfThought: reasoning as a first-class field

For anything requiring multi-step reasoning, `dspy.Predict` alone often just
guesses. `dspy.ChainOfThought` adds a `reasoning` field the model fills in *before*
`answer` — and you can inspect that reasoning directly, not just the final answer.
"""
    )
)

demo2_cells.append(
    code(
        """
import re


def manual_direct_answer(q: str) -> str:
    \"\"\"No reasoning at all — just grabs the first number in the question and guesses.\"\"\"
    numbers = [int(n) for n in re.findall(r"\\d+", q)]
    if len(numbers) >= 2:
        return f"probably {numbers[0]}"
    return "I don't know"


word_problem = (
    "A train travels 60 mph for 2.5 hours, then 40 mph for 1.5 hours. "
    "How far did it travel in total?"
)
print("Without reasoning:", manual_direct_answer(word_problem))
print("(Correct answer is 60*2.5 + 40*1.5 = 210 miles — the naive guess above is wrong.)")
"""
    )
)

demo2_cells.append(
    code(
        """
cot = dspy.ChainOfThought("question -> answer")
result = cot(question=word_problem)

print("Reasoning:", result.reasoning)
print("\\nAnswer:", result.answer)
"""
    )
)

demo2_cells.append(
    md(
        """
**Why it matters:** the `reasoning` field isn't just for show — you can log it, show
it to users for transparency, or use it to debug *why* an answer was wrong. Swapping
`Predict` for `ChainOfThought` was a one-line change; no prompt engineering required.
"""
    )
)

demo2_cells.append(
    md(
        """
## 3 — Multi-hop reasoning: composing modules into a real program

Some questions need **two separate facts chained together**. A single prompt can't
retrieve information it wasn't given — it can only work with what's in its context
window. DSPy lets you compose multiple `Predict` calls into a `dspy.Module`, where
each step's output feeds the next.
"""
    )
)

demo2_cells.append(
    code(
        """
FACTS = {
    "eiffel_tower": "The Eiffel Tower is located in Paris.",
    "paris": "Paris is the capital of France.",
    "statue_of_liberty": "The Statue of Liberty is located in New York City.",
    "new_york_city": "New York City is in the United States.",
}


def manual_single_shot(question: str) -> str:
    \"\"\"One direct lookup — stops at the FIRST matching fact, never chains to a second.\"\"\"
    for key, fact in FACTS.items():
        if key.replace("_", " ") in question.lower():
            return fact
    return "I don't know"


multihop_question = "What country is the city with the Eiffel Tower located in?"
print("Without multi-hop:", manual_single_shot(multihop_question))
print("(This stops at 'Paris' — it never takes the second hop to 'France'.)")
"""
    )
)

demo2_cells.append(
    code(
        """
facts_context = "\\n".join(FACTS.values())


class MultiHop(dspy.Module):
    def __init__(self):
        super().__init__()
        # Two separate Predict calls — this is the "program" part of DSPy.
        # Each is independently inspectable, testable, and optimizable.
        self.hop1 = dspy.Predict("question, facts -> intermediate_entity")
        self.hop2 = dspy.Predict("question, intermediate_entity, facts -> answer")

    def forward(self, question: str):
        # Hop 1: find the entity the question is really about (the city).
        hop1_result = self.hop1(question=question, facts=facts_context)
        # Hop 2: use that entity to find the actual answer (the country).
        hop2_result = self.hop2(
            question=question,
            intermediate_entity=hop1_result.intermediate_entity,
            facts=facts_context,
        )
        return dspy.Prediction(
            intermediate_entity=hop1_result.intermediate_entity,
            answer=hop2_result.answer,
        )


multihop_program = MultiHop()
result = multihop_program(question=multihop_question)
print(f"Hop 1 found: {result.intermediate_entity}")
print(f"Hop 2 (final) answer: {result.answer}")
"""
    )
)

demo2_cells.append(
    md(
        """
**Why it matters:** this is a genuine *program* — two composed steps, each with its
own signature — not one clever prompt. Every module here can be independently
swapped, tested, or optimized. A single prompt has no equivalent decomposition.
"""
    )
)

demo2_cells.append(
    md(
        """
## 4 — RAG with a grounding signature

A signature can take multiple typed inputs — here, both a `context` and a
`question` — so the model is explicitly told what it's allowed to ground its answer
in, instead of answering from unguided memory.
"""
    )
)

demo2_cells.append(
    code(
        """
def manual_rag(question: str, context: str) -> str:
    \"\"\"No real grounding — just slices the context and hopes for the best.\"\"\"
    return f"Based on the context: {context[:100]}... The answer is likely derived from the context."


context = "Our return policy allows items to be returned within 30 days with original receipt."
rag_question = "What is the return policy?"
print("Without DSPy:", manual_rag(rag_question, context))
"""
    )
)

demo2_cells.append(
    code(
        """
rag_predictor = dspy.Predict("context, question -> answer")
result = rag_predictor(context=context, question=rag_question)
print("With DSPy:", result.answer)
"""
    )
)

demo2_cells.append(
    md(
        """
**Why it matters:** `context` is a named, typed input — not string-concatenated into
one blob. This makes it trivial to later add e.g. an assertion that the answer must
be grounded in `context`, or swap in a real retriever without touching this signature.
"""
    )
)

demo2_cells.append(
    md(
        """
## 5 — The payoff: automatic prompt optimization

Everything so far still required *you* to write a decent signature. `BootstrapFewShot`
goes further: give it a training set and a metric, and it will **run your program
over the trainset, keep only the examples whose predicted answer passes the metric,
and use those as few-shot demonstrations** — automatically. No manual few-shot
curation.

We'll compare against a naive baseline that stuffs *every* trainset example into the
prompt, unvalidated — then check DSPy's compiled program on a question that was
**never in the trainset**, to prove it generalizes rather than memorizes.
"""
    )
)

demo2_cells.append(
    code(
        """
trainset_raw = [
    {"question": "What is the capital of France?", "answer": "Paris"},
    {"question": "What is the capital of Japan?", "answer": "Tokyo"},
    {"question": "What is the capital of Italy?", "answer": "Rome"},
    {"question": "What is the capital of Egypt?", "answer": "Cairo"},
    {"question": "What is the capital of Brazil?", "answer": "Brasilia"},
]


def manual_few_shot(examples: list[dict]) -> str:
    \"\"\"Stuff every example in, in order, with no validation that any of them are good.\"\"\"
    lines = ["Answer:"]
    for ex in examples:
        lines.append(f"Q: {ex['question']} A: {ex['answer']}")
    lines.append("Q: <new question> A:")
    return "\\n".join(lines)


print("Without DSPy — hand-built few-shot prompt:")
print(manual_few_shot(trainset_raw))
"""
    )
)

demo2_cells.append(
    code(
        """
from dspy.teleprompt import BootstrapFewShot

trainset = [
    dspy.Example(question=ex["question"], answer=ex["answer"]).with_inputs("question")
    for ex in trainset_raw
]


def exact_match(gold, pred, trace=None) -> bool:
    # The metric DSPy uses to decide which bootstrapped examples are "good enough"
    # to keep as few-shot demos. Any function of (gold, prediction) works here —
    # you could use an LLM-as-judge, an F1 score, anything.
    return gold.answer.strip().lower() in pred.answer.strip().lower()


program = dspy.Predict("question -> answer")
optimizer = BootstrapFewShot(metric=exact_match, max_bootstrapped_demos=len(trainset))

print("Compiling... this makes several LLM calls, one per trainset example.")
compiled = optimizer.compile(program, trainset=trainset)

# Show the ACTUAL few-shot examples DSPy chose to keep (not just a count):
kept_demos = compiled.predictors()[0].demos
print(f"\\nDSPy kept {len(kept_demos)} demo(s) out of {len(trainset)} trainset examples:")
for d in kept_demos:
    print(f"  Q: {d.get('question')}  ->  A: {d.get('answer')}")

# Prove it generalizes: test on a question that was NEVER in the trainset.
held_out_question = "What is the capital of Germany?"
test_result = compiled(question=held_out_question)
print(f"\\nHeld-out test — '{held_out_question}' -> {test_result.answer}")
"""
    )
)

demo2_cells.append(
    md(
        """
**Why it matters:**
- The naive baseline stuffs in every example, in order, with zero validation — if
  one of your hand-picked examples happens to be a bad demonstration, it's in there
  regardless.
- `BootstrapFewShot` only keeps demos where the program's *own prediction* passed
  the metric — bad examples get filtered out automatically.
- The held-out test question (`"capital of Germany?"`) was never shown to the
  optimizer during compilation — a correct answer there is real evidence of
  generalization, not memorization.
- The compiled program can be saved (`compiled.save("path.json")`) and reloaded
  later — you optimize once, reuse the result in production indefinitely.
"""
    )
)

demo2_cells.append(
    md(
        """
## 6 — ReAct agent with a tool

`dspy.ReAct` builds a tool-using agent from a signature and a list of Python
functions — no hand-written parsing loop for "which tool did the model call, and
with what arguments."
"""
    )
)

demo2_cells.append(
    code(
        """
def manual_react_loop(question: str, tools: list[str]) -> str:
    \"\"\"Sketch of what you'd have to write by hand: parse, dispatch, loop, repeat.\"\"\"
    return f\"\"\"Question: {question}
Thought: I need to use one of {tools}.
Action: <parse the model's chosen tool from raw text>
Observation: <execute it myself, append the result to the prompt>
Thought: <repeat until the model says it's done, watching for infinite loops>
Final Answer: ...\"\"\"


agent_question = (
    "India's GDP is approximately 3.7e12 USD and its population is approximately "
    "1.42e9. What is the GDP per capita? Use the calculator tool."
)
print("Without DSPy — the loop we'd have to hand-write:")
print(manual_react_loop(agent_question, ["calculator"]))
"""
    )
)

demo2_cells.append(
    code(
        """
def calculator(expression: str) -> str:
    \"\"\"Evaluate a basic arithmetic expression, e.g. '3.7e12 / 1.42e9'.\"\"\"
    if not re.fullmatch(r"[0-9eE+\\-*/().\\s]+", expression):
        return "error: expression must be numeric arithmetic only"
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - input pre-validated above


agent = dspy.ReAct("question -> answer", tools=[calculator], max_iters=4)
result = agent(question=agent_question)

print("Answer:", result.answer)
print("\\nFull trajectory (thought -> action -> observation, step by step):")
for key, value in getattr(result, "trajectory", {}).items():
    print(f"  {key}: {value}")
"""
    )
)

demo2_cells.append(
    md(
        """
**Why it matters:** `tools=[calculator]` — a plain Python function with a docstring
— is all DSPy needs. The docstring becomes the tool description the model sees.
`max_iters` caps the loop so a confused agent can't spin forever. No hand-written
"parse the tool call out of raw text" code anywhere.
"""
    )
)

demo2_cells.append(
    md(
        """
## 7 — Bonus: beyond BootstrapFewShot (not executed — reference only)

`BootstrapFewShot` is the simplest optimizer. DSPy ships several more powerful ones
for when you need them:

```python
# MIPROv2 — searches BOTH the instruction text AND the few-shot examples jointly,
# using Bayesian optimization. Typically stronger than BootstrapFewShot alone.
from dspy.teleprompt import MIPROv2
optimizer = MIPROv2(metric=exact_match, auto="medium")
compiled = optimizer.compile(program, trainset=trainset, valset=valset)

# GEPA — reflective prompt evolution: an LLM critiques failures and rewrites
# the prompt/instructions based on that critique, iteratively.
from dspy.teleprompt import GEPA
optimizer = GEPA(metric=exact_match, reflection_lm=lm)
compiled = optimizer.compile(program, trainset=trainset)

# Once compiled (by any optimizer), save and reuse — optimize once, deploy many times:
compiled.save("compiled_program.json")
loaded = dspy.Predict("question -> answer")
loaded.load("compiled_program.json")
```

The pattern is always the same: **signature (what) → optimizer (how to get good at
it) → compiled program (reusable artifact)**. That's the "programs" in *From Prompts
to Programs* — you're not hand-tuning a prompt anymore, you're compiling one.
"""
    )
)

demo2_cells.append(
    md(
        """
## Recap — Demo 2

| Section | Without DSPy | With DSPy |
|---|---|---|
| 1. Signatures | Hand-written f-string prompt | Declared input/output shape |
| 2. ChainOfThought | No visible reasoning, naive guess | Inspectable `.reasoning` field |
| 3. Multi-hop | Single lookup, can't chain facts | Composed `dspy.Module` with 2 steps |
| 4. RAG | Unstructured context slicing | Typed `context, question -> answer` |
| 5. Optimization | Every example stuffed in, unvalidated | Metric-filtered demos + held-out proof |
| 6. ReAct | Hand-written parse/dispatch loop | Declarative `tools=[...]` |

That's the full arc: **Instructor** (Demo 1) gets you validated output with retry.
**Outlines** (Demo 1) gets you structurally-guaranteed output at the token level.
**DSPy** (Demo 2) goes further still — it doesn't just make one call reliable, it
turns your entire prompting strategy into a program that can be tested, composed,
and automatically optimized. That's the move from *prompts* to *programs*.
"""
    )
)

nb2 = new_notebook(demo2_cells)
with open("notebooks/00_webinar/Demo_2_DSPy.ipynb", "w") as f:
    nbf.write(nb2, f)

print(f"Wrote Demo 2: {len(demo2_cells)} cells")
