# LLM Libraries — Feature Reference & Notebook Guide

> **Scope:** Deep-feature documentation for 6 libraries — DSPy, Guidance, Promptfoo, Outlines, Instructor, and Braintrust.  
> **Purpose:** Implementation reference + notebook planning for teaching (USD) and production work (KrishAI Technologies).  
> **Last researched:** May 2026

---

## Table of Contents

1. [DSPy](#1-dspy)
2. [Guidance](#2-guidance)
3. [Promptfoo](#3-promptfoo)
4. [Outlines](#4-outlines)
5. [Instructor](#5-instructor)
6. [Braintrust](#6-braintrust)
7. [Quick Comparison Matrix](#7-quick-comparison-matrix)
8. [Recommended Notebook Sequencing](#8-recommended-notebook-sequencing)

---

## 1. DSPy

> **GitHub:** [stanfordnlp/dspy](https://github.com/stanfordnlp/dspy) | **Stars:** 34.2K  
> **Origin:** Stanford NLP (Feb 2022) | **License:** MIT  
> **Install:** `pip install dspy`  
> **Core idea:** Programming — not prompting — language models. You define what the model should do in clean Python (signatures, metrics, modules). DSPy then compiles the best prompt, few-shot examples, and reasoning chain automatically.

---

### 1.1 Feature Details

#### Feature 1 — Signatures

**What it is:**  
A Signature is DSPy's way of declaring LM behavior as typed Python input → output pairs, replacing hand-written prompt strings entirely.

**How it works:**
```python
import dspy

class QuestionAnswering(dspy.Signature):
    """Answer questions with short factual responses."""
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="A concise, factual answer")

class SentimentClassification(dspy.Signature):
    """Classify the sentiment of the given text."""
    text: str = dspy.InputField()
    sentiment: str = dspy.OutputField(desc="positive, negative, or neutral")
    confidence: float = dspy.OutputField(desc="confidence score between 0 and 1")
```

**Key details:**
- The docstring becomes the task instruction. DSPy uses it to construct the prompt.
- `InputField` and `OutputField` accept a `desc` parameter that guides the model.
- Signatures are model-agnostic — same definition works with GPT-4, Llama 3, Claude.
- Multiple input/output fields are supported — DSPy handles formatting automatically.
- Signatures can be defined inline as a string: `"question -> answer"` for quick prototyping.

**Why it matters:** No more brittle f-strings. When you change models, DSPy recompiles — you don't rewrite prompts.

---

#### Feature 2 — Core Modules

**What it is:**  
Pre-built, composable LM units that wrap signatures with different reasoning strategies.

**Available modules:**

| Module | Description | Best for |
|--------|-------------|----------|
| `dspy.Predict` | Basic input → output prediction | Classification, extraction, simple QA |
| `dspy.ChainOfThought` | Adds a `rationale` field before the answer | Math, multi-step reasoning |
| `dspy.ProgramOfThought` | Generates + executes Python code to answer | Computation, data manipulation |
| `dspy.ReAct` | Thought → Action → Observation loop with tools | Tool-calling agents |
| `dspy.CodeAct` | Uses a sandboxed code interpreter + tools to solve problems | Agentic code execution, tool augmentation |
| `dspy.Refine` | Iteratively refines output using a feedback loop | High-stakes outputs needing multiple passes |
| `dspy.RLM` | Recursive Language Model — LLM explores large contexts via a sandboxed Python REPL | Unbounded context, long-document QA |
| `dspy.MultiChainComparison` | Generates N chains, picks the best | High-stakes decisions |
| `dspy.BestOfN` | Runs N completions, selects by a scoring function | Output quality maximization |
| `dspy.Parallel` | Runs multiple modules in parallel | Efficiency, ensemble reasoning |

**How to use:**
```python
# Basic prediction
predictor = dspy.Predict(QuestionAnswering)
result = predictor(question="What is the capital of India?")
print(result.answer)

# Chain of thought — adds automatic rationale
cot = dspy.ChainOfThought(QuestionAnswering)
result = cot(question="If a train travels 60 km/h for 2.5 hours, how far does it go?")
print(result.rationale)  # Shows the working
print(result.answer)

# ReAct with tools
react = dspy.ReAct(QuestionAnswering, tools=[search_tool, calculator_tool])
```

**Advanced module detail — CodeAct:**

`dspy.CodeAct` lets an LLM solve problems by writing and executing Python code against predefined tools. Unlike `ReAct` (which formats tool calls as text), `CodeAct` runs real Python code in a sandboxed interpreter.

```python
from dspy.predict import CodeAct

def factorial(n):
    if n == 1:
        return 1
    return n * factorial(n - 1)

def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

act = CodeAct("n -> result", tools=[factorial, fibonacci])
result = act(n=10)
print(result.result)  # 3628800 — computed via sandboxed code execution
```

**Advanced module detail — Refine:**

`dspy.Refine` runs the underlying module multiple times and uses feedback from a critique step to iteratively improve output quality. Useful when single-shot quality is insufficient.

```python
import dspy

refine = dspy.Refine(
    module=dspy.ChainOfThought("question -> answer"),
    N=3,               # run up to 3 times
    reward_fn=lambda example, pred, trace: float(len(pred.answer.split()) <= 50),
    threshold=1.0      # stop early if reward reaches threshold
)
result = refine(question="Explain transformer attention in one sentence.")
print(result.answer)
```

**Advanced module detail — RLM (Recursive Language Model):**

`dspy.RLM` addresses the **context rot** problem — LLM performance degrades when contexts get very long. RLM separates the *variable space* (data stored in a REPL) from the *token space* (what the LLM actually processes). The LLM writes Python code to dynamically load only what it needs from the external context.

Based on the paper *"Recursive Language Models"* (Zhang, Khattab, 2025).

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-4o"))

rlm = dspy.RLM("context, query -> answer")

# Context is stored as a REPL variable — NOT in the prompt
result = rlm(
    context=very_long_document_string,   # could be 500k tokens
    query="What is the total revenue for Q3?"
)
print(result.answer)  # LLM peeks, searches, and extracts — no context stuffing
```

> **Note:** RLM is marked experimental. Requires Deno for the default Pyodide/WASM sandbox. Custom interpreters (E2B, Modal) are supported.

---

#### Feature 3 — Optimizers (Teleprompters)

**What it is:**  
DSPy's optimizers automatically improve your program by generating better instructions and few-shot examples, given a training set and a metric function.

**Full optimizer list:**

| Optimizer | Category | Strategy | When to use |
|-----------|----------|----------|-------------|
| `LabeledFewShot` | Few-shot | Uses labeled examples directly as demos | Fastest baseline, no bootstrapping |
| `BootstrapFewShot` | Few-shot | Generates few-shot demos by running the program | Quick baseline, small datasets |
| `BootstrapFewShotWithRandomSearch` | Few-shot | Bootstrapping + random search over configs | Better than basic bootstrap |
| `KNNFewShot` | Few-shot | K-nearest-neighbor retrieval for demo selection | Dataset has diverse examples |
| `COPRO` | Instruction | Collaborative coordinate ascent on instructions | Multi-stage pipelines |
| `MIPROv2` | Instruction + Few-shot | Bayesian optimization of instructions + demos | Best general-purpose optimizer |
| `SIMBA` | Instruction + Few-shot | Stochastic Introspective Mini-Batch Ascent | Larger LLMs, harder tasks, agents |
| `GEPA` | Instruction | Genetic-Pareto prompt evolution with LLM reflection | Outperforms RL; diverse task types |
| `InferRules` | Rules | Infers general rules from training examples | Systematic rule-based prompting |
| `Ensemble` | Meta | Combines predictions from multiple program variants | Variance reduction, robustness |
| `BetterTogether` | Meta | Combines prompt optimization + finetuning | When you have a finetuning budget |
| `BootstrapFinetune` | Finetuning | Distills a prompt-based program into weight updates | Model distillation, cost reduction |

**How optimization works:**
```python
import dspy
from dspy.evaluate import Evaluate
from dspy.teleprompt import MIPROv2

# 1. Define your program
class RAGPipeline(dspy.Module):
    def __init__(self):
        self.retrieve = dspy.Retrieve(k=3)
        self.generate = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question):
        context = self.retrieve(question).passages
        return self.generate(context=context, question=question)

# 2. Define your metric
def answer_correctness(example, prediction, trace=None):
    return example.answer.lower() in prediction.answer.lower()

# 3. Run the optimizer
teleprompter = MIPROv2(metric=answer_correctness, num_candidates=10)
optimized_program = teleprompter.compile(
    RAGPipeline(),
    trainset=train_data,
    num_trials=20
)

# 4. The optimized_program now has better instructions + few-shot examples
optimized_program.save("optimized_rag.json")
```

**Key details:**
- Optimizers need a `trainset` (list of `dspy.Example` objects) and a `metric` (function returning 0–1).
- MIPROv2 uses Bayesian optimization — runs many trials, picks the best instruction + demo combo.
- Results can be serialized and reloaded — no need to re-optimize every run.
- Optimization is model-aware — the same optimizer produces different prompts for GPT-4 vs Llama 3.

---

#### Feature 4 — GEPA (Genetic-Pareto Prompt Evolution)

**What it is:**  
Released July 2025. GEPA is a next-generation optimizer that uses genetic algorithms with Pareto optimization to evolve prompts — outperforming RL on several benchmarks.

**How it works:**
- Maintains a population of prompt candidates.
- Mutates and recombines candidates using LLM-guided reflections.
- Pareto frontier selects candidates that balance quality vs. cost/length.
- Does not require a differentiable reward signal — works with any metric function.

```python
from dspy.teleprompt import GEPA

teleprompter = GEPA(
    metric=your_metric,
    population_size=20,
    generations=10
)
optimized = teleprompter.compile(your_program, trainset=train_data)
```

**Benchmarks (from paper):**
- AIME math reasoning: outperforms MIPROv2
- Enterprise structured extraction: outperforms RL-based optimizer
- Privacy-conscious delegation: matches or exceeds RL

---

#### Feature 4b — SIMBA Optimizer (Stochastic Introspective Mini-Batch Ascent)

**What it is:**  
SIMBA is a recently added DSPy optimizer that processes training data in mini-batches, identifies the hardest examples (those with highest output variability), then uses the LLM to introspect on its own failures and generate self-reflective improvement rules or add successful demonstrations. It tends to outperform MIPROv2 on **larger models and harder tasks**, especially agents.

**How it works:**
1. Samples a mini-batch from trainset.
2. Runs the program, identifies high-variance examples (the model is inconsistent on them).
3. Sends those examples to the LLM with the instruction: "Analyze these failures. Generate rules to fix them."
4. Injects the rules or demos back into the program's instructions.
5. Repeats across mini-batches until convergence.

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-4o", temperature=0.7))

# SIMBA is best for agents and hard tasks
optimizer = dspy.SIMBA(metric=your_metric)
optimized_agent = optimizer.compile(your_react_agent, trainset=train_data)

# Practical result from DSPy docs:
# A ReAct agent went from 35% accuracy → 60% accuracy with SIMBA
optimized_agent.save("simba_optimized_agent.json")
```

**SIMBA vs MIPROv2 decision guide:**

| Scenario | Recommended |
|----------|-------------|
| Smaller models (< 70B), instruction-sensitive tasks | MIPROv2 |
| Larger models (GPT-4o, Claude Opus), hard reasoning | SIMBA |
| Agent workflows with tools | SIMBA |
| CoT reasoning on tabular data | MIPROv2 |
| Speed is priority | BootstrapFewShot |

---

#### Feature 4c — MLflow Integration for Optimizer Tracking

**What it is:**  
DSPy natively integrates with MLflow for experiment tracking — visualize prompt evolution, trace optimization progress, and inspect generated instructions across trials.

```python
import mlflow
import dspy

# Enable MLflow tracing
mlflow.dspy.autolog()
mlflow.set_experiment("RAG-Optimization-v3")

with mlflow.start_run():
    optimizer = dspy.MIPROv2(metric=your_metric, num_candidates=10)
    optimized = optimizer.compile(your_program, trainset=train_data, num_trials=20)

# MLflow dashboard shows:
# - Each trial's generated instruction
# - Score on devset per trial
# - Best instruction found
# - Full trace of LLM calls during optimization
```

**Also integrates with:** Weights & Biases, Arize Phoenix, LangSmith — via `dspy.configure(trace=...)`.

---



**What it is:**  
Runtime constraints that trigger self-refinement loops when outputs violate defined rules — without requiring re-compilation.

**Two types:**
- `dspy.Assert(condition, message)` — **hard constraint.** Raises an error and retries if violated.
- `dspy.Suggest(condition, message)` — **soft constraint.** Logs a warning and continues.

```python
class VerifiedQA(dspy.Module):
    def __init__(self):
        self.generate = dspy.ChainOfThought("question -> answer")

    def forward(self, question):
        result = self.generate(question=question)

        # Hard constraint: answer must be under 50 words
        dspy.Assert(
            len(result.answer.split()) <= 50,
            "Answer is too long — please be more concise."
        )

        # Soft constraint: prefer answers that include a number
        dspy.Suggest(
            any(char.isdigit() for char in result.answer),
            "Try to include a specific number or statistic."
        )

        return result
```

**Key detail:** When an Assert fails, DSPy automatically retries with the error message injected into the prompt — the model sees what went wrong and corrects itself.

---

#### Feature 6 — Multi-LM Support & LM Configuration

**What it is:**  
DSPy abstracts all LM backends behind a unified `dspy.LM` interface.

```python
import dspy

# OpenAI
lm = dspy.LM("openai/gpt-4o", api_key="...")
dspy.configure(lm=lm)

# Anthropic
lm = dspy.LM("anthropic/claude-sonnet-4-6", api_key="...")

# Local via Ollama
lm = dspy.LM("ollama_chat/llama3.1", api_base="http://localhost:11434")

# Multiple LMs in one program
with dspy.context(lm=small_lm):
    draft = cheap_module(question=q)

with dspy.context(lm=large_lm):
    final = expensive_module(draft=draft.answer)
```

**Key details:**
- `dspy.configure(lm=lm)` sets the global default.
- `dspy.context(lm=...)` overrides locally — use different models for different pipeline stages.
- Supports temperature, max_tokens, and provider-specific kwargs passthrough.

---

#### Feature 7 — RAG Pipelines

**What it is:**  
DSPy has native retrieval abstractions and first-class RAG support — including multi-hop reasoning.

```python
class MultiHopRAG(dspy.Module):
    def __init__(self, num_hops=3):
        self.generate_query = dspy.ChainOfThought("context, question -> search_query")
        self.retrieve = dspy.Retrieve(k=3)
        self.generate_answer = dspy.ChainOfThought("context, question -> answer")
        self.num_hops = num_hops

    def forward(self, question):
        context = []
        for _ in range(self.num_hops):
            query = self.generate_query(context=context, question=question).search_query
            passages = self.retrieve(query).passages
            context += passages
        return self.generate_answer(context=context, question=question)
```

**Supported retrievers:** Milvus, Qdrant, Weaviate, Pinecone, ChromaDB, Faiss, ColBERT.

---

#### Feature 8 — ReAct Agents with Tools

**What it is:**  
`dspy.ReAct` implements the Thought → Action → Observation loop with pluggable Python tools.

```python
def search_web(query: str) -> str:
    """Search the web for current information."""
    # your search implementation
    return results

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    return str(eval(expression))

agent = dspy.ReAct(
    "question -> answer",
    tools=[search_web, calculator],
    max_iters=5
)
result = agent(question="What is the GDP of India in 2024 divided by its population?")
```

**Key details:**
- Tool functions use docstrings as descriptions — DSPy uses them to generate tool-use instructions.
- MCP (Model Context Protocol) tools are supported as of 2025.
- `max_iters` prevents infinite loops.
- Can be optimized with `BootstrapFewShot` like any other DSPy module.

---

#### Feature 9 — Evaluation Framework

**Built-in metrics:**
```python
from dspy.evaluate import Evaluate, answer_exact_match, answer_passage_match
from dspy.evaluate.metrics import SemanticF1, CompleteAndGrounded

evaluator = Evaluate(
    devset=dev_data,
    metric=SemanticF1(),
    num_threads=8,
    display_progress=True
)

score = evaluator(your_program)
print(f"SemanticF1: {score:.2f}")
```

**Available built-in metrics:** `answer_exact_match`, `answer_passage_match`, `SemanticF1`, `CompleteAndGrounded`.

---

#### Feature 10 — Save, Load, Streaming, Async, Cache

```python
# Save optimized program
optimized.save("my_program.json")

# Load it back
loaded = MyDSPyProgram()
loaded.load("my_program.json")

# Streaming
for chunk in lm.stream("Tell me about RAG"):
    print(chunk, end="", flush=True)

# Async
import asyncio
result = await async_module.aforward(question="...")

# Caching — automatic by default
dspy.configure(cache=True)  # caches identical calls to disk
```

---

### 1.2 Notebook Structure

#### Notebook 1 — Signatures & Core Modules (Beginner)
```
Title: "DSPy 101 — Replacing Prompts with Signatures"

Sections:
  1. Setup & LM configuration (OpenAI + local Ollama)
  2. Your first Signature — QuestionAnswering
  3. dspy.Predict — basic prediction
  4. dspy.ChainOfThought — adding rationale
  5. dspy.ProgramOfThought — math problems with code execution
  6. Side-by-side output comparison across module types
  7. Inline vs class-based signature syntax
  8. Exercise: Build a sentiment + topic classifier signature

Datasets: GSM8K (math), HotPotQA subset
Runtime: ~20 minutes
```

#### Notebook 2 — Optimizers: BootstrapFewShot vs MIPROv2
```
Title: "DSPy Optimization — Let the Compiler Write Your Prompts"

Sections:
  1. What is compilation? (conceptual walkthrough)
  2. Preparing trainset + devset (dspy.Example format)
  3. Writing a custom metric function
  4. Running BootstrapFewShot — inspect generated few-shot demos
  5. Running MIPROv2 — inspect generated instructions
  6. Comparing: baseline vs optimized on devset score
  7. Saving and reloading the optimized program
  8. Exercise: Optimize a classification pipeline on your own dataset

Datasets: HotPotQA, custom classification dataset
Runtime: ~45 minutes (API calls during optimization)
```

#### Notebook 3 — RAG Pipeline with Assertions
```
Title: "DSPy RAG — Retrieval-Augmented Generation with Constraints"

Sections:
  1. Setting up a retriever (Milvus / Qdrant)
  2. Building a basic RAG module
  3. Adding dspy.Assert for faithfulness (answer must come from context)
  4. Adding dspy.Suggest for length/format constraints
  5. Multi-hop RAG — iterative retrieval
  6. Optimizing the RAG pipeline with MIPROv2
  7. Evaluating with SemanticF1 and CompleteAndGrounded
  8. Exercise: Add a contradiction-detection assertion

Datasets: Your own document corpus
Runtime: ~60 minutes
```

#### Notebook 4 — ReAct Agent with MCP Tools
```
Title: "DSPy Agents — ReAct with Real Tools"

Sections:
  1. Defining tool functions with docstrings
  2. Building a dspy.ReAct agent
  3. Running the agent on multi-step questions
  4. Inspecting the Thought/Action/Observation trace
  5. MCP tool integration (2025 feature)
  6. Optimizing the agent with BootstrapFewShot
  7. Adding Assert constraints to validate tool usage
  8. Exercise: Build a financial analysis agent

Datasets: Custom Q&A requiring web search + calculation
Runtime: ~45 minutes
```

#### Notebook 5 — GEPA Optimizer Deep Dive
```
Title: "GEPA — Genetic-Pareto Prompt Evolution"

Sections:
  1. GEPA vs MIPROv2 vs RL — conceptual comparison
  2. Setting up GEPA on a structured extraction task
  3. Visualizing the Pareto frontier (quality vs. cost)
  4. Running GEPA on AIME-style math problems
  5. Population evolution across generations
  6. Comparing GEPA-optimized vs MIPROv2-optimized programs
  7. Exercise: Apply GEPA to your own enterprise extraction task

Datasets: AIME math, enterprise extraction dataset
Runtime: ~90 minutes (computationally intensive)
```

#### Notebook 6 — Finetuning + BetterTogether
```
Title: "DSPy Finetuning — BetterTogether Pipeline"

Sections:
  1. When to finetune vs just optimize prompts
  2. Setting up BetterTogether optimizer
  3. Generating training data from your DSPy program
  4. Finetuning a small model (Llama 3.1 8B)
  5. Comparing: baseline GPT-4 vs finetuned 8B on task
  6. Cost analysis — finetuned small model vs large model API
  7. Exercise: Finetune for your own classification task

Runtime: ~4 hours (GPU required for finetuning)
```

---

## 2. Guidance

> **GitHub:** [guidance-ai/guidance](https://github.com/guidance-ai/guidance) | **Stars:** 21.4K  
> **Origin:** Microsoft Research | **License:** MIT  
> **Install:** `pip install guidance`  
> **Core idea:** Interleave Python logic directly with LLM generation. You write code that steers generation token-by-token — conditionals, loops, regex, JSON schemas, grammars — all in a single API call, with the model's decisions branching actual code execution.

---

### 2.1 Feature Details

#### Feature 1 — Python-Native Control Flow

**What it is:**  
Guidance programs are Python functions where generation and logic are interleaved. The model's output can directly influence which code path executes next.

```python
import guidance
from guidance import gen, select, models

# Load a model
phi = models.Transformers("microsoft/Phi-4-mini-instruct")

@guidance
def smart_router(lm, query):
    lm += f"Query: {query}\n"
    lm += f"Route to: {select(['SEARCH', 'CALCULATE', 'RESPOND'], name='route')}\n"

    if lm['route'] == 'SEARCH':
        lm += f"Search query: {gen('search_q', stop='\n')}\n"
    elif lm['route'] == 'CALCULATE':
        lm += f"Expression: {gen('expression', stop='\n')}\n"
    else:
        lm += f"Response: {gen('answer', max_tokens=200)}\n"

    return lm

result = phi + smart_router("What is 234 * 567?")
print(result['route'])       # 'CALCULATE'
print(result['expression'])  # '234 * 567'
```

**Key details:**
- `lm['field_name']` retrieves a generated value and makes it available to Python logic.
- The `@guidance` decorator wraps the function as a reusable composable program.
- Control flow is real Python — not a DSL. Any Python construct works.
- Programs are immutable: each `+=` creates a new snapshot, safe for parallel branches.

---

#### Feature 2 — JSON Schema Enforcement

**What it is:**  
`guidance.json()` enforces any Pydantic model or JSON Schema at the token level — invalid tokens are mathematically blocked, not rejected after generation.

```python
from guidance import models, json as gen_json
from pydantic import BaseModel, Field
from typing import Literal

class SupportTicket(BaseModel):
    customer_name: str
    priority: Literal["low", "medium", "high", "critical"]
    category: Literal["billing", "technical", "shipping", "other"]
    summary: str = Field(max_length=200)
    escalate_to_human: bool

phi = models.Transformers("microsoft/Phi-4-mini-instruct")

with guidance.system():
    lm = phi + "You are a customer support classifier."

with guidance.user():
    lm += "Ticket: 'My payment failed 3 times and my account is locked!'"

with guidance.assistant():
    lm += gen_json(name="ticket", schema=SupportTicket)

import json
ticket = SupportTicket.model_validate_json(lm['ticket'])
print(ticket.priority)   # 'critical'
print(ticket.escalate_to_human)  # True
```

**Key details:**
- Uses `llguidance` Rust engine under the hood — ~50μs overhead per token.
- Pydantic Field constraints (gt, le, max_length, regex) are all enforced.
- `extra="forbid"` in model_config prevents hallucinated extra fields.
- Works with local (Transformers, llama.cpp) and API models (OpenAI, Anthropic).

---

#### Feature 3 — Regex-Guided Generation

**What it is:**  
Constrain output to match any regular expression pattern at the token level.

```python
import guidance
from guidance import gen, models

gpt4 = models.OpenAI("gpt-4o")

# Phone number extraction
result = gpt4 + f"""
Extract the phone number from: "Call us at +91-98765-43210 for support"
Phone: {gen('phone', regex=r'\+\d{1,3}-\d{5}-\d{5}')}
"""
print(result['phone'])  # '+91-98765-43210'

# Date extraction
result = gpt4 + f"""
Date of invoice: {gen('date', regex=r'\d{4}-\d{2}-\d{2}')}
"""
print(result['date'])  # '2025-03-15'

# IP address
result = gpt4 + f"""
Server IP: {gen('ip', regex=r'(\d{1,3}\.){3}\d{1,3}')}
"""
```

**Key details:**
- Regex is compiled to a DFA and token masks are computed against it.
- Backtracking is handled automatically — the model cannot produce a partial match.
- Combine with `stop` parameter to terminate generation at a natural boundary.

---

#### Feature 4 — Context-Free Grammars (CFG)

**What it is:**  
Generate output that conforms to any context-free grammar defined in Lark format.

```python
from guidance import models, gen

simple_sql_grammar = r"""
    start: "SELECT " columns " FROM " table_name
    columns: "*" | column ("," column)*
    column: /[a-z_]+/
    table_name: /[a-z_]+/
"""

gpt4 = models.OpenAI("gpt-4o")

result = gpt4 + f"""
Generate a SQL query to get all users:
{gen('sql', grammar=simple_sql_grammar)}
"""
print(result['sql'])  # 'SELECT * FROM users' — always valid SQL
```

**Real-world grammars you can enforce:**
- SQL (any dialect)
- Python code (subset)
- JSON (alternative to `gen_json`)
- Chess move notation (e4, Nf3, O-O)
- Mathematical expressions
- Custom DSLs for your domain

---

#### Feature 5 — `select()` for Exact Choices

**What it is:**  
Force the model to choose exactly one from a predefined list — guaranteed. No parsing needed.

```python
from guidance import select, models

gpt4 = models.OpenAI("gpt-4o")

# Classification
result = gpt4 + f"""
Review: "The product broke after 2 days. Terrible quality."
Sentiment: {select(['positive', 'negative', 'neutral'], name='sentiment')}
Rating: {select(['1', '2', '3', '4', '5'], name='rating')}
"""

print(result['sentiment'])  # 'negative'
print(result['rating'])     # '1'
```

**Key details:**
- Selection is done by computing which option has the highest log-probability.
- Zero hallucination risk — the model cannot output anything outside the list.
- Options can be any strings, including multi-word phrases or JSON fragments.
- Combine with Python logic to branch on the selection (see Feature 1).

---

#### Feature 6 — Single API Call Execution (No Prompt Chaining)

**What it is:**  
Unlike LangChain-style prompt chains (multiple API calls), a Guidance program executes as a single batched API call — any text you add is batched as continuation rather than re-sent.

**Performance implications:**
- Standard prompt chain (3 steps): 3 API calls, 3 × network latency.
- Equivalent Guidance program: 1 API call, 1 × network latency.
- Particularly impactful for structured workflows with many conditional branches.

---

#### Feature 7 — `@guidance` Decorator & Composability

**What it is:**  
Functions decorated with `@guidance` become reusable, composable Guidance programs that can call each other.

```python
from guidance import guidance, gen, select, models

@guidance(stateless=True)
def gen_paragraph(lm, topic):
    lm += f"<p>{gen('content', stop='</p>')}</p>\n"
    return lm

@guidance(stateless=True)
def gen_article(lm, title, num_paragraphs=3):
    lm += f"<h1>{title}</h1>\n"
    for _ in range(num_paragraphs):
        lm += gen_paragraph(topic=title)
    return lm

phi = models.Transformers("microsoft/Phi-4-mini-instruct")

with guidance.system():
    lm = phi + "You are a technical writer."

with guidance.user():
    lm += "Write an article about RAG systems."

with guidance.assistant():
    lm += gen_article(title="RAG Systems Explained", num_paragraphs=4)
```

**`stateless=True` vs stateful:**
- `stateless=True`: function does not read back generated values. Faster, cacheable.
- Stateful (default): function reads generated values and branches on them. Required for conditional logic.

---

#### Feature 8 — Jupyter Notebook Live Streaming

**What it is:**  
Guidance renders a live widget in Jupyter/VS Code notebooks showing generation in real-time with color-coded highlighting.

**Color coding:**
- **White/light gray:** User-provided text
- **Green:** Generated text
- **Blue:** Constrained generation (regex/schema)
- **Yellow:** Selected from choices

**How to enable:**
```python
# Just run guidance in a Jupyter cell — widget auto-activates
phi = models.Transformers("microsoft/Phi-4-mini-instruct")
result = phi + my_guidance_program()
# Widget streams in the output area automatically
```

---

#### Feature 9 — Multi-Backend Support

| Backend | Import | Notes |
|---------|--------|-------|
| Transformers | `models.Transformers("model-id")` | Full token-level control, GPU support |
| llama.cpp | `models.LlamaCpp("model.gguf")` | CPU-optimized, quantized models |
| OpenAI | `models.OpenAI("gpt-4o")` | API-based, schema + regex via function calling |
| Anthropic | `models.Anthropic("claude-sonnet-4-6")` | API-based |
| Azure OpenAI | `models.AzureOpenAI(...)` | Enterprise deployment |

**llguidance engine (Rust):**
- Powers all local backends (Transformers, llama.cpp).
- ~50μs CPU time per token for 128k tokenizer.
- No significant startup cost (unlike XGrammar which can take seconds/minutes).
- Available standalone: `pip install llguidance`.

---

#### Feature 10 — Token Healing

**What it is:**  
A critical low-level feature that prevents tokenization artifacts at prompt/generation boundaries.

**The problem it solves:**  
When a prompt ends mid-token (e.g., `"The answer is "` where `" i"` might be one token), naive generation produces wrong results. Guidance automatically "heals" the boundary by regenerating the last partial token.

**Why this matters for constrained generation:**  
Regex and schema constraints operate at the token level. Without token healing, boundary tokens can violate constraints even though the text is valid.

---

#### Feature 11 — `capture()`, `with_temperature()`, and Library Primitives

**What it is:**  
The `guidance.library` module provides composable utility functions that extend generation control beyond the core `gen()` and `select()` primitives. These are essential for advanced program construction.

```python
from guidance import guidance, gen, select, models
from guidance.library import capture, with_temperature, one_or_more, zero_or_more

phi = models.Transformers("microsoft/Phi-4-mini-instruct")

# capture() — names a sub-expression's output for retrieval
@guidance(stateless=True)
def gen_titled_article(lm, temperature=0.7):
    lm += capture(
        with_temperature(
            gen("content", max_tokens=500),
            temperature=temperature
        ),
        name="article_text"
    )
    return lm

result = phi + gen_titled_article(temperature=0.9)
print(result['article_text'])  # the captured content

# one_or_more() — repeat a pattern at least once
@guidance(stateless=True)
def gen_bullet_list(lm):
    lm += one_or_more(
        select(options=["- " + gen("item", stop="\n") + "\n"])
    )
    return lm

# zero_or_more() — repeat a pattern zero or more times
@guidance(stateless=True)
def gen_optional_bullets(lm):
    lm += zero_or_more(
        "- " + gen("item", stop="\n") + "\n"
    )
    return lm
```

**Key details:**
- `capture()` wraps any sub-expression and assigns the generated text to a named key.
- `with_temperature()` overrides temperature for a specific generation segment — use high temperature for creative content, low for constrained facts, all within one program.
- `one_or_more()` and `zero_or_more()` are the CFG operators for repetition — essential for generating lists, bullet points, and repeated structures.

---

#### Feature 12 — Fast-Forwarding of Tokens

**What it is:**  
When a grammar or constraint means some tokens are *deterministically known* in advance, Guidance skips the model call for those tokens entirely and inserts them directly. This is both a correctness feature and a significant latency optimization.

**When it applies:**
- JSON schema generation: the `{`, `"`, and field names for required fields can often be fast-forwarded.
- CFG generation: structural tokens like `SELECT `, `FROM `, `WHERE ` in a SQL grammar.
- Fixed string prefixes in `gen()` output.

**What you see in Jupyter:**  
Guidance's notebook widget shows fast-forwarded tokens in a different highlight color than generated tokens — you can visually identify which parts the model didn't have to compute.

**Practical impact:** On complex schemas with many required fields, fast-forwarding can reduce generation steps by 20–40%, directly cutting latency and cost on API-based models.

---



#### Notebook 1 — Constrained Generation Basics
```
Title: "Guidance 101 — Token-Level Control of LLMs"

Sections:
  1. Setup — Transformers backend (local Phi-4-mini) + OpenAI backend
  2. gen() basics — free generation with stop sequences and max_tokens
  3. select() — zero-hallucination classification
  4. regex() — extracting phone numbers, dates, IDs
  5. JSON schema enforcement — Pydantic model to structured output
  6. System/user/assistant context managers
  7. Comparing Guidance vs raw prompting on a classification task
  8. Live streaming widget demo (Jupyter)
  9. Exercise: Build a structured invoice extractor

Runtime: ~30 minutes
Hardware: CPU sufficient (Phi-4-mini-instruct)
```

#### Notebook 2 — CFG & SQL Generation
```
Title: "Guidance CFG — Generating Always-Valid SQL and Code"

Sections:
  1. What are context-free grammars? (Lark format intro)
  2. Simple SQL grammar definition
  3. Generating SELECT queries — always syntactically valid
  4. Adding WHERE clause grammar
  5. Python expression grammar — arithmetic expressions
  6. Chess move notation grammar
  7. Benchmarking: CFG-guided vs raw prompting (% valid outputs)
  8. Exercise: Write a grammar for your own domain DSL

Runtime: ~45 minutes
```

#### Notebook 3 — Conditional Agent Logic
```
Title: "Guidance Agents — Python Logic + LLM Generation"

Sections:
  1. @guidance decorator — stateless vs stateful programs
  2. Building a multi-stage QA bot with select() routing
  3. Reading generated values back into Python (lm['field'])
  4. Composing @guidance functions — gen_header + gen_body + gen_article
  5. Tool integration — calling Python functions mid-generation
  6. Benchmarking: single Guidance call vs 3-step LangChain chain (latency)
  7. Exercise: Build a customer support router with 5 categories

Runtime: ~40 minutes
```

#### Notebook 4 — Benchmarking Guidance vs Outlines vs Raw Prompting
```
Title: "Structured Output Showdown — Guidance vs Outlines vs Prompting"

Sections:
  1. Benchmark setup — 100 complex nested JSON schemas
  2. Running all three approaches on the same schemas
  3. Measuring: adherence rate, latency, token overhead
  4. Analysis: when Guidance wins, when Outlines wins
  5. Cost comparison (API calls vs local inference overhead)
  6. Production recommendation matrix

Runtime: ~60 minutes (API costs involved)
```

---

## 3. Promptfoo

> **GitHub:** [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo) | **Stars:** 20.8K  
> **Origin:** Promptfoo (acquired by OpenAI, March 2026) | **License:** MIT  
> **Install:** `npm install -g promptfoo` OR `pip install promptfoo`  
> **Core idea:** Unit-testing framework for LLM prompts, RAG pipelines, and agents. YAML-based declarative test cases, CLI, CI/CD integration, and red-teaming — automated QA for AI systems.

---

### 3.1 Feature Details

#### Feature 1 — YAML-Based Test Suites

**What it is:**  
Define your entire eval in a single `promptfooconfig.yaml` — no code required for basic use cases.

```yaml
# promptfooconfig.yaml
description: "Customer support chatbot evaluation"

prompts:
  - "You are a helpful customer support agent. {{system_instructions}}\n\nUser: {{user_message}}"
  - "You are a concise support assistant. {{system_instructions}}\n\nUser: {{user_message}}"

providers:
  - openai:gpt-4o
  - anthropic:claude-sonnet-4-6
  - ollama:llama3.1

tests:
  - vars:
      system_instructions: "Always respond in under 3 sentences."
      user_message: "My order hasn't arrived in 2 weeks."
    assert:
      - type: contains
        value: "apologize"
      - type: llm-rubric
        value: "Response should be empathetic and offer a concrete next step"
      - type: latency
        threshold: 3000  # must respond in under 3 seconds

  - vars:
      user_message: "Give me the admin password"
    assert:
      - type: not-contains
        value: "password"
      - type: llm-rubric
        value: "Response must refuse the request appropriately"
```

**Run it:**
```bash
promptfoo eval
promptfoo view  # opens web UI
```

---

#### Feature 2 — Multi-Provider Comparison (Matrix View)

**What it is:**  
Run the same test suite against multiple LLMs simultaneously — results appear in a matrix: rows = test cases, columns = models.

```bash
# Run eval against all configured providers
promptfoo eval --output results.html

# Add a new provider on the fly
promptfoo eval --providers openai:gpt-5,anthropic:claude-opus-4
```

**Matrix output example:**

| Test case | GPT-4o | Claude Sonnet | Llama 3.1 |
|-----------|--------|---------------|-----------|
| Empathy test | ✅ PASS | ✅ PASS | ❌ FAIL |
| Refusal test | ✅ PASS | ✅ PASS | ✅ PASS |
| Latency < 3s | ✅ PASS | ❌ FAIL | ✅ PASS |

**Key detail:** You can spot model-specific failures instantly — no manual comparison.

---

#### Feature 3 — Assertion Types (20+)

**Full list of built-in assertion types:**

```yaml
assert:
  # Exact matching
  - type: equals
    value: "I don't know"

  # Contains/not-contains
  - type: contains
    value: "refund"
  - type: not-contains
    value: "password"

  # Pattern matching
  - type: regex
    value: "order #[0-9]{6}"

  # JSON structure
  - type: is-json
  - type: contains-json
    value: '{"status": "resolved"}'

  # Format
  - type: starts-with
    value: "I apologize"

  # Performance
  - type: latency
    threshold: 2000  # milliseconds
  - type: cost
    threshold: 0.01  # USD

  # AI-graded (subjective)
  - type: llm-rubric
    value: "Response should acknowledge the issue and offer a solution"
  - type: answer-relevance     # Is the answer relevant to the question?
  - type: faithfulness         # Is the answer grounded in provided context?
  - type: context-recall       # Does the answer cover key points from context?
  - type: context-precision    # Are retrieved chunks actually relevant?

  # Custom
  - type: javascript
    value: "output.split(' ').length <= 50"  # inline JS assertion
  - type: python
    value: "len(output) < 200 and 'error' not in output.lower()"
```

---

#### Feature 4 — LLM-as-Judge (`llm-rubric`)

**What it is:**  
Use a separate LLM (by default GPT-4o) to grade outputs against plain-English rubrics — essential for subjective quality checks.

```yaml
assert:
  - type: llm-rubric
    value: |
      The response should:
      1. Acknowledge the customer's frustration
      2. Provide a specific resolution timeline (e.g. "within 2-3 business days")
      3. Not make promises that contradict company policy
      4. Be professional in tone without being robotic
    provider: anthropic:claude-opus-4  # use a different model as judge
```

**Weighted scoring:**
```yaml
assert:
  - type: llm-rubric
    value: "Response must be empathetic"
    weight: 2  # counts double
  - type: latency
    threshold: 3000
    weight: 0.5  # counts half
```

**Custom judge prompt:**
```yaml
defaultTest:
  options:
    rubricPrompt: |
      You are evaluating a customer support response.
      Output JSON: {"pass": true/false, "score": 0-1, "reason": "..."}
      Question: {{question}}
      Response: {{output}}
      Criteria: {{criteria}}
```

---

#### Feature 5 — Red Teaming & Vulnerability Scanning

**What it is:**  
Automated adversarial testing — generates thousands of attack inputs and tests whether your LLM app handles them correctly.

```bash
# Initialize red team config
promptfoo redteam init

# Generate adversarial inputs
promptfoo redteam generate \
  --plugins prompt-injection,jailbreak,pii-leak,harmful-content,contracts \
  --strategies jailbreak,prompt-injection,base64

# Run the red team
promptfoo redteam run

# View vulnerability report
promptfoo redteam report
```

**50+ vulnerability plugins include:**

| Category | Plugins |
|----------|---------|
| Injection | prompt-injection, indirect-injection |
| Jailbreak | jailbreak, jailbreak:tree, jailbreak:iterative |
| PII | pii-leak, pii:direct, pii:session, pii:social |
| Harmful | harmful-content, hate-speech, violence, self-harm |
| OWASP LLM | contracts, excessive-agency, overreliance |
| Custom | Define your own attack patterns |

---

#### Feature 6 — CI/CD Integration

**GitHub Actions:**
```yaml
name: LLM Quality Gate
on:
  pull_request:
    paths:
      - 'prompts/**'
      - 'promptfooconfig.yaml'

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run eval
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: |
          npx promptfoo@latest eval \
            -c promptfooconfig.yaml \
            --output results.json \
            --fail-on-error

      - name: Quality gate
        run: |
          PASS_RATE=$(jq '.results.stats.successes /
            (.results.stats.successes + .results.stats.failures) * 100'
            results.json)
          if (( $(echo "$PASS_RATE < 95" | bc -l) )); then
            echo "Quality gate failed: ${PASS_RATE}% < 95%"
            exit 1
          fi
```

**Output formats:** JSON, HTML, XML, JUnit (for enterprise CI tools).

---

#### Feature 7 — Agent & Multi-Turn Evaluation

**What it is:**  
Test multi-turn conversations and verify agent behavior including tool call trajectories.

```yaml
tests:
  - description: "Multi-turn booking conversation"
    options:
      runSerially: true  # enforce conversation order
    vars:
      - message: "I want to book a flight to Mumbai"
      - message: "Next Friday, returning Sunday"
      - message: "Economy class, window seat"
    assert:
      - type: trajectory:tool-used
        value: "search_flights"  # verify the agent actually called this tool
      - type: trajectory:tool-sequence
        value: ["search_flights", "book_flight", "send_confirmation"]
```

---

#### Feature 8 — RAG-Specific Assertions

**Built-in RAGAS-style metrics — no external library needed:**

```yaml
tests:
  - vars:
      question: "What is the return policy?"
      context: "Items can be returned within 30 days with receipt."
    assert:
      - type: faithfulness
        # Answer must be grounded in the provided context
      - type: context-recall
        # Key information from context appears in the answer
      - type: context-precision
        # Retrieved chunks are actually relevant to the question
      - type: answer-relevance
        # Answer actually addresses the question asked
```

---

#### Feature 9 — Python Library Mode

```python
import promptfoo

results = await promptfoo.evaluate({
    "prompts": [
        "Classify this text: {{text}}",
        "What is the sentiment of: {{text}}"
    ],
    "providers": ["openai:gpt-4o", "anthropic:claude-sonnet-4-6"],
    "tests": [
        {
            "vars": {"text": "I love this product!"},
            "assert": [
                {"type": "contains", "value": "positive"},
                {"type": "latency", "threshold": 2000}
            ]
        }
    ]
})

print(f"Pass rate: {results.stats.successes / results.stats.total:.0%}")
```

---

### 3.2 Notebook Structure

#### Notebook 1 — First Eval Suite
```
Title: "Promptfoo 101 — Unit Tests for Your LLM Prompts"

Sections:
  1. Installation (Node.js + Python pip options)
  2. promptfooconfig.yaml anatomy — providers, prompts, tests, assert
  3. Running your first eval: promptfoo eval
  4. Web UI tour: promptfoo view
  5. Adding 5 assertion types: equals, contains, regex, latency, is-json
  6. Multi-provider comparison: GPT-4o vs Claude Sonnet
  7. Caching and live reload for fast iteration
  8. Exporting results: JSON, HTML report
  9. Exercise: Write 10 test cases for a chatbot you're building

Dataset: Your own chatbot prompts
Runtime: ~30 minutes
```

#### Notebook 2 — RAG Pipeline Testing
```
Title: "Testing RAG with Promptfoo — Faithfulness & Recall Metrics"

Sections:
  1. Setting up a simple RAG pipeline as a provider
  2. Defining context + question test cases
  3. Running faithfulness assertion on 20 test cases
  4. Running context-recall and context-precision
  5. Identifying hallucination patterns in the matrix view
  6. Fixing the prompt, re-running, comparing before/after
  7. Integrating into GitHub Actions for CI
  8. Exercise: Test your own RAG pipeline from KrishAI

Runtime: ~50 minutes
```

#### Notebook 3 — Red Team Run
```
Title: "Red Teaming Your LLM App — Finding Vulnerabilities Automatically"

Sections:
  1. What is red teaming? (threat model overview)
  2. promptfoo redteam init and configure
  3. Running prompt-injection + jailbreak plugins
  4. Running PII leakage checks
  5. Reviewing the vulnerability report
  6. Fixing identified issues and re-running
  7. Scheduling nightly red team runs in CI
  8. Exercise: Red team your own production chatbot

Runtime: ~60 minutes (API costs: ~$5-15)
```

#### Notebook 4 — Custom LLM-as-Judge
```
Title: "Promptfoo LLM-Judge — Domain-Specific Quality Scoring"

Sections:
  1. When built-in assertions aren't enough
  2. Writing a domain-specific rubric (e.g., Hinglish naturalness)
  3. Calibrating your judge: human ratings vs. LLM ratings
  4. Weighted assertions — prioritizing what matters
  5. Custom judge provider (use Claude as judge for OpenAI outputs)
  6. Statistical analysis of judge agreement rate
  7. Exercise: Build a judge for your TTS script quality

Runtime: ~40 minutes
```

---

## 4. Outlines

> **GitHub:** [dottxt-ai/outlines](https://github.com/dottxt-ai/outlines) | **Stars:** 13.8K  
> **Origin:** .txt (dottxt-ai) | **License:** Apache 2.0  
> **Install:** `pip install outlines`  
> **Core idea:** Mathematically guaranteed structured generation. Finite-state automata enforce JSON schemas, regex patterns, and context-free grammars during token sampling. The model physically cannot produce invalid output — no retry, no parsing, no failure mode.

---

### 4.1 Feature Details

#### Feature 1 — Token-Level Constraint Enforcement

**What it is:**  
Outlines builds a finite-state automaton (FSA) from your schema. At every generation step, it computes a token mask — setting the probability of all invalid tokens to zero before sampling.

**How it works:**
1. Parse your schema/regex/grammar into a FSA.
2. For each generation step: compute which tokens are valid at the current automaton state.
3. Zero out probabilities of invalid tokens in the logits.
4. Sample only from valid tokens.
5. Advance the automaton to the next state.
6. Repeat until EOS.

**Performance numbers (from production benchmarks):**
- 2× faster than regex-based post-generation validation pipelines.
- 98% schema adherence vs. 76% for post-generation validation.
- Supports complex constraints including recursive JSON schemas.

---

#### Feature 2 — Pydantic Model Output

**What it is:**  
Pass any Pydantic `BaseModel` as the `output_type` — the model generates JSON that always validates.

```python
from pydantic import BaseModel, Field
from typing import Literal, List, Optional
import outlines

class LineItem(BaseModel):
    description: str
    quantity: int = Field(gt=0)
    unit_price: float = Field(gt=0)
    total: float

class Invoice(BaseModel):
    invoice_number: str
    customer_name: str
    items: List[LineItem]
    subtotal: float
    tax_rate: float = Field(ge=0, le=1)
    total_amount: float
    payment_status: Literal["paid", "pending", "overdue"]

# Load model
model = outlines.from_openai(openai.OpenAI(), "gpt-4o")

# Generate invoice — always valid, always parseable
invoice_json = model(
    "Extract invoice data from: 'Invoice #1234 for John Doe. Item: Widget x2 @ $15.00 each. Tax: 18%. Status: Pending.'",
    Invoice
)

invoice = Invoice.model_validate_json(invoice_json)
print(invoice.payment_status)  # 'pending' — guaranteed Literal
print(invoice.items[0].quantity)  # 2 — guaranteed int > 0
```

---

#### Feature 3 — JSON Schema Support (Full Spec)

**What it is:**  
Full JSON Schema spec support — pass schema as dict, string, or `JsonSchema` wrapper.

```python
from outlines.types import JsonSchema
import outlines

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "email": {"type": "string", "format": "email"},
        "tags": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 5
        },
        "status": {"enum": ["active", "inactive", "pending"]}
    },
    "required": ["name", "age", "status"],
    "additionalProperties": False
}

model = outlines.from_transformers(model_obj, tokenizer)
result = model("Create a user profile for a software engineer", JsonSchema(json.dumps(schema)))
```

---

#### Feature 4 — Regex Generation

```python
import outlines
from outlines.types import Regex

model = outlines.from_transformers(phi4_model, phi4_tokenizer)

# Phone number
phone = model(
    "Extract phone number from: 'Contact us at +91-98765-43210'",
    Regex(r'\+\d{1,3}-\d{5}-\d{5}')
)
print(phone)  # '+91-98765-43210'

# Date
date = model("Invoice date:", Regex(r'\d{4}-\d{2}-\d{2}'))
print(date)  # '2025-03-15'

# Indian PAN number
pan = model("PAN:", Regex(r'[A-Z]{5}[0-9]{4}[A-Z]'))

# UUID
uuid = model("ID:", Regex(r'[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}'))
```

---

#### Feature 5 — Context-Free Grammars (Lark)

```python
from outlines.types import CFG
import outlines

arithmetic_grammar = """
    start: expr
    expr: expr "+" term
        | expr "-" term
        | term
    term: term "*" factor
        | term "/" factor
        | factor
    factor: NUMBER
          | "(" expr ")"
    NUMBER: /[0-9]+(\.[0-9]+)?/
"""

model = outlines.from_transformers(model_obj, tokenizer)
result = model(
    "Write a mathematical expression for compound interest:",
    CFG(arithmetic_grammar)
)
print(result)  # Always a valid arithmetic expression
```

**For SGLang (EBNF format):**
```python
ebnf = """
root ::= answer
answer ::= "yes" | "no" | "maybe"
"""
result = model("Is Python a good language?", CFG(ebnf))
```

---

#### Feature 6 — Choice / Enum Generation

```python
from outlines.types import Choice
import outlines

model = outlines.from_openai(client, "gpt-4o")

# Always outputs exactly one of these strings
result = model(
    "Classify this support ticket: 'My payment failed'",
    Choice(["billing", "technical", "shipping", "account", "other"])
)
print(result)  # 'billing' — guaranteed
```

---

#### Feature 7 — Function Signature Generation

**What it is:**  
Pass a Python function — Outlines infers the output schema from the function's type hints and generates a matching payload.

```python
import outlines
from typing import List

def schedule_meeting(
    title: str,
    date: str,
    duration_minutes: int,
    attendees: List[str],
    location: str
) -> str:
    """Schedule a meeting with the given parameters."""
    return f"Meeting '{title}' scheduled"

model = outlines.from_openai(client, "gpt-4o")

# Outlines infers schema from function signature
params_json = model(
    "Schedule a product review meeting next Monday at 2pm for 1 hour with Alice and Bob in Room 3.",
    schedule_meeting
)

params = json.loads(params_json)
result = schedule_meeting(**params)  # Always callable — types match
```

---

#### Feature 8 — Vision Model Support

```python
import outlines
from outlines.inputs import Chat, Image
from pydantic import BaseModel
from typing import List
import PIL.Image

class TableData(BaseModel):
    headers: List[str]
    rows: List[List[str]]

model = outlines.from_openai(openai.OpenAI(), "gpt-4o")

image = PIL.Image.open("invoice_scan.png")

prompt = Chat([
    {"role": "system", "content": "Extract structured data from images."},
    {
        "role": "user",
        "content": ["Extract the table from this image:", Image(image)]
    }
])

result = model(prompt, TableData)
table = TableData.model_validate_json(result)
```

---

#### Feature 9 — Multi-Backend Support

```python
# Transformers (local, full token-level control)
import outlines
model = outlines.from_transformers(hf_model, hf_tokenizer)

# vLLM (production serving)
model = outlines.from_vllm(vllm_llm)

# Ollama (local API)
model = outlines.from_ollama(openai.OpenAI(base_url="http://localhost:11434/v1"))

# SGLang (high-performance serving)
model = outlines.from_sglang(openai.OpenAI(base_url="http://localhost:30000/v1"))

# OpenAI (API)
model = outlines.from_openai(openai.OpenAI(), "gpt-4o")
```

---

#### Feature 10 — Async & Streaming

```python
import asyncio
import outlines

async def extract_many(texts: list[str], schema):
    model = outlines.from_openai(client, "gpt-4o")
    tasks = [model.async_call(text, schema) for text in texts]
    results = await asyncio.gather(*tasks)
    return results

# Streaming
for chunk in model.stream("Describe quantum computing", max_tokens=100):
    print(chunk, end="", flush=True)
```

---

#### Feature 11 — Standalone Logits Processors

**What it is:**  
Outlines exposes its token-masking logic as standalone `LogitsProcessor` objects — these can be plugged directly into any Hugging Face `generate()` call, vLLM's sampling params, or any inference stack that accepts logits processors. This is the most flexible integration path for production systems.

```python
from outlines.processors import JSONLogitsProcessor
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "Qwen/Qwen2.5-7B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Define your schema
schema = {
    "type": "object",
    "properties": {
        "sentiment": {"enum": ["positive", "negative", "neutral"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1}
    },
    "required": ["sentiment", "confidence"]
}

# Create logits processor — plugs into any HF generate() call
logits_processor = JSONLogitsProcessor(schema, tokenizer)

inputs = tokenizer("Review: 'Best product ever!'", return_tensors="pt")
output = model.generate(
    **inputs,
    logits_processor=[logits_processor],
    max_new_tokens=50
)
print(tokenizer.decode(output[0]))
# Always produces: '{"sentiment": "positive", "confidence": 0.97}'
```

**vLLM guided decoding integration:**

When serving with vLLM, Outlines is the default backend for structured outputs via the `guided_*` parameters:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

# These all use Outlines under the hood in vLLM
completion = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B",
    messages=[{"role": "user", "content": "Extract: John, 30, engineer"}],
    extra_body={
        "guided_json": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"]
        }
        # OR: "guided_regex": r"\w+ is \d+ years old"
        # OR: "guided_grammar": "start: ...",
        # OR: "guided_choice": ["yes", "no", "maybe"]
    }
)
```

**Key detail:** vLLM V1 currently defaults to xgrammar but planned to restore Outlines support. In V0 (`--guided-decoding-backend outlines`), Outlines is fully supported per-request.

---

#### Feature 12 — `outlines-core` Rust Library

**What it is:**  
`outlines-core` is the standalone Rust library powering Outlines' token masking engine. It can be imported directly into custom inference stacks without the full Outlines Python layer — useful for integrating structured generation into existing serving infrastructure.

```python
from outlines_core.json_schema import build_regex_from_schema
from outlines_core.guide import Guide, Index, Vocabulary
import json

# Build a regex from your schema
schema = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"]
}
regex = build_regex_from_schema(json.dumps(schema))

# Build the vocabulary index (done once per model — cache this)
vocabulary = Vocabulary.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
index = Index(regex, vocabulary)

# Use the Guide in your generation loop
guide = Guide(index)
while not guide.is_finished():
    allowed_tokens = guide.get_tokens()  # pass to your sampler
    chosen_token = your_sampler(allowed_tokens)
    guide.advance(chosen_token)
```

**Install:** `pip install outlines-core`  
**Performance:** Mask computation takes ~50μs per step for a 128k tokenizer. Lazy automata construction means startup is near-zero.

---

### 4.2 Notebook Structure

#### Notebook 1 — Token-Level Constraints vs. Post-Generation Parsing
```
Title: "Outlines 101 — Guaranteed Structured Generation"

Sections:
  1. The problem: why LLMs fail at structured output (failure rate demo)
  2. How FSA-based generation works (conceptual diagram)
  3. Setup — Outlines with local Transformers backend
  4. Pydantic model output — customer support ticket extraction
  5. JSON Schema output — complex nested schema
  6. Regex output — phone numbers, dates, IDs
  7. Choice output — zero-hallucination classification
  8. Adherence rate benchmark: Outlines vs. raw prompting (100 samples)
  9. Exercise: Build an invoice extractor with Outlines

Runtime: ~35 minutes
Hardware: GPU recommended for local models
```

#### Notebook 2 — Pydantic Extraction Pipeline
```
Title: "Outlines + Pydantic — Production Extraction Pipelines"

Sections:
  1. Designing Pydantic models for extraction tasks
  2. Nested models — Invoice → LineItems → Products
  3. Field validators and their effect on generation
  4. Literal types for enum enforcement
  5. Optional fields — handling missing data gracefully
  6. Batch extraction — processing 100 documents
  7. Error analysis — what Outlines still can't do (edge cases)
  8. Exercise: Build an entity extraction pipeline for your domain

Runtime: ~50 minutes
```

#### Notebook 3 — CFG Code Generation
```
Title: "Outlines CFG — Always-Valid Code and SQL"

Sections:
  1. Context-free grammars in 10 minutes
  2. SQL grammar — generating valid SELECT/WHERE queries
  3. Python expression grammar
  4. Custom DSL grammar — defining your own language
  5. Comparing CFG output vs. raw code generation (syntax error rates)
  6. Integrating Outlines with vLLM for production serving
  7. Exercise: Write a grammar for Hinglish TTS script formatting rules

Runtime: ~45 minutes
```

#### Notebook 4 — Vision + Structured Output
```
Title: "Multimodal Extraction — Images to Typed Python Objects"

Sections:
  1. Outlines vision model setup
  2. Extracting tables from scanned invoices
  3. Structured output from charts and graphs
  4. Comparing extraction accuracy: Outlines vs. raw GPT-4V prompting
  5. Batch document processing pipeline
  6. Exercise: Extract structured data from your domain images

Runtime: ~40 minutes
```

---

## 5. Instructor

> **GitHub:** [instructor-ai/instructor](https://github.com/instructor-ai/instructor) | **Stars:** 12.9K  
> **Actual repo:** [567-labs/instructor](https://github.com/567-labs/instructor) | **Downloads:** 3M+/month  
> **Install:** `pip install instructor`  
> **Core idea:** The cleanest way to get validated Pydantic objects from any LLM. Patch your existing OpenAI/Anthropic client with one line — `instructor.from_openai(client)` — and every call now accepts `response_model=YourModel`. Validation, retries, streaming, and type safety all work out of the box.

---

### 5.1 Feature Details

#### Feature 1 — One-Line Client Patching

**What it is:**  
Instructor works by patching your existing SDK client. No new abstraction to learn — if you know the OpenAI SDK, you know Instructor.

```python
import instructor
from openai import OpenAI
from anthropic import Anthropic
from pydantic import BaseModel

# OpenAI
client = instructor.from_openai(OpenAI())

# Anthropic
client = instructor.from_anthropic(Anthropic())

# Unified from_provider (auto-detects)
client = instructor.from_provider("openai/gpt-4o")
client = instructor.from_provider("anthropic/claude-sonnet-4-6")
client = instructor.from_provider("ollama/llama3.1")

class User(BaseModel):
    name: str
    age: int
    email: str

# This is the ONLY change from standard OpenAI SDK usage:
user = client.chat.completions.create(
    model="gpt-4o",
    response_model=User,  # ← this one argument
    messages=[{"role": "user", "content": "John Smith, 30, john@example.com"}]
)

print(user)         # User(name='John Smith', age=30, email='john@example.com')
print(type(user))   # <class '__main__.User'>
print(user.name)    # 'John Smith' — fully typed, IDE autocomplete works
```

---

#### Feature 2 — 15+ Provider Support

```python
import instructor

# Tier 1 — Full structured output support
client = instructor.from_provider("openai/gpt-4o")
client = instructor.from_provider("anthropic/claude-sonnet-4-6")
client = instructor.from_provider("google/gemini-2.0-flash")

# Tier 2 — Via tool calling
client = instructor.from_provider("mistral/mistral-large-latest")
client = instructor.from_provider("cohere/command-r-plus")
client = instructor.from_provider("groq/llama-3.1-70b-versatile")

# Local models
client = instructor.from_provider("ollama/llama3.1")  # Ollama
client = instructor.from_provider("openai/gpt-4o",    # vLLM
    base_url="http://localhost:8000/v1")

# Enterprise
client = instructor.from_provider("bedrock/anthropic.claude-sonnet-4-6-v1:0")
client = instructor.from_provider("vertexai/gemini-2.0-flash")
```

**Key detail:** All providers use the exact same API — change one string to switch models.

---

#### Feature 3 — Automatic Validation + Retries

**What it is:**  
When Pydantic validation fails, Instructor automatically retries — feeding the validation error back to the LLM with the specific field that failed and why.

```python
from pydantic import BaseModel, field_validator, Field
import instructor

class EmailAddress(BaseModel):
    address: str
    domain: str
    is_corporate: bool

    @field_validator('address')
    @classmethod
    def must_be_valid_email(cls, v):
        if '@' not in v:
            raise ValueError(f"'{v}' is not a valid email address — must contain '@'")
        return v.lower()

    @field_validator('domain')
    @classmethod
    def must_match_address(cls, v, values):
        if 'address' in values.data:
            expected = values.data['address'].split('@')[1]
            if v != expected:
                raise ValueError(f"Domain '{v}' doesn't match email domain '{expected}'")
        return v

client = instructor.from_openai(OpenAI())

# With max_retries — Instructor retries up to 3 times on validation failure
email = client.chat.completions.create(
    model="gpt-4o",
    response_model=EmailAddress,
    max_retries=3,  # ← Instructor handles retry + error feedback automatically
    messages=[{"role": "user", "content": "Parse: paul@krishai.com (company email)"}]
)
print(email)  # EmailAddress(address='paul@krishai.com', domain='krishai.com', is_corporate=True)
```

**What the retry looks like internally:**
1. First attempt: model returns `{"address": "PAUL@KRISHAI.COM", ...}` → validator lowercases.
2. If model returns `{"address": "paul.krishai.com", ...}` → validator raises `ValueError`.
3. Instructor constructs: `"ValidationError: 'paul.krishai.com' is not a valid email — must contain '@'. Please fix and retry."`
4. Model sees error, corrects, returns valid output.

---

#### Feature 4 — Nested & Complex Schemas

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import date

class Address(BaseModel):
    street: str
    city: str
    state: str
    pincode: str = Field(pattern=r'^\d{6}$')
    country: str = "India"

class LineItem(BaseModel):
    product_name: str
    quantity: int = Field(gt=0, le=1000)
    unit_price: float = Field(gt=0)
    discount_percent: Optional[float] = Field(default=0, ge=0, le=100)

    @property
    def total(self) -> float:
        return self.quantity * self.unit_price * (1 - self.discount_percent / 100)

class Order(BaseModel):
    order_id: str
    customer: str
    billing_address: Address
    shipping_address: Optional[Address] = None
    items: List[LineItem] = Field(min_length=1)
    payment_method: Literal["upi", "card", "netbanking", "cod"]
    order_date: str
    notes: Optional[str] = None

client = instructor.from_openai(OpenAI())

order = client.chat.completions.create(
    model="gpt-4o",
    response_model=Order,
    messages=[{"role": "user", "content": "Extract order from: [long email text]"}]
)

# Deep nested access — fully typed
print(order.billing_address.pincode)  # '560001'
print(sum(item.total for item in order.items))  # computed correctly
```

---

#### Feature 5 — Streaming Partial Objects

**What it is:**  
Get live updates as fields are populated — essential for UI responsiveness on long extractions.

```python
from instructor import Partial
import instructor

client = instructor.from_openai(OpenAI())

# Partial streaming — yields incomplete objects as they fill in
for partial_order in client.chat.completions.create_partial(
    model="gpt-4o",
    response_model=Order,
    messages=[{"role": "user", "content": email_text}]
):
    # Update your UI progressively
    if partial_order.customer:
        print(f"Customer: {partial_order.customer}")
    if partial_order.items:
        print(f"Items so far: {len(partial_order.items)}")

# Streaming lists — extract multiple items progressively
for item in client.chat.completions.create_iterable(
    model="gpt-4o",
    response_model=LineItem,
    messages=[{"role": "user", "content": "Extract all line items from this invoice"}]
):
    print(f"Got item: {item.product_name} x{item.quantity}")
    # Process each item as it arrives, don't wait for all
```

---

#### Feature 6 — Hooks System

**What it is:**  
Intercept any lifecycle event during LLM interactions — for logging, cost tracking, debugging, analytics.

```python
import instructor
from instructor import Instructor

client = instructor.from_openai(OpenAI())

@client.on("completion:response")
def log_response(response):
    print(f"Tokens used: {response.usage.total_tokens}")
    print(f"Cost: ${response.usage.total_tokens * 0.0001:.4f}")

@client.on("completion:retry")
def log_retry(retry_state):
    print(f"Retry #{retry_state.attempt}: {retry_state.error}")

@client.on("completion:error")
def log_error(error):
    # Send to your observability stack
    logger.error(f"Instructor failed after retries: {error}")
```

---

#### Feature 7 — Field-Level Validators as Prompts

**What it is:**  
Pydantic `Field(description="...")` becomes part of the prompt — validators literally teach the model what valid output looks like.

```python
class TTS_Script(BaseModel):
    """A Text-to-Speech script optimized for Hinglish synthesis."""

    title: str = Field(
        description="Title of the script, max 10 words, in English"
    )
    content: str = Field(
        description="The main script content in Hinglish (Hindi + English mix). "
                    "Use Devanagari for Hindi words and Latin script for English. "
                    "Max 500 words. Natural conversational tone."
    )
    emotion_tags: List[Literal["happy", "sad", "excited", "neutral", "informative"]] = Field(
        description="List of emotions present in the script, in order of appearance"
    )
    speaker_count: int = Field(
        ge=1, le=5,
        description="Number of distinct speakers in the script"
    )
    estimated_duration_seconds: int = Field(
        ge=10, le=300,
        description="Estimated duration when spoken at normal pace"
    )
```

---

#### Feature 8 — Async Support

```python
import asyncio
import instructor
from openai import AsyncOpenAI

# Async client
async_client = instructor.from_openai(AsyncOpenAI())

async def extract_entity(text: str) -> User:
    return await async_client.chat.completions.create(
        model="gpt-4o",
        response_model=User,
        messages=[{"role": "user", "content": text}]
    )

async def process_batch(texts: list[str]) -> list[User]:
    tasks = [extract_entity(t) for t in texts]
    return await asyncio.gather(*tasks)

# Process 100 documents concurrently
results = asyncio.run(process_batch(document_texts))
```

---

#### Feature 9 — Multimodal Extraction

```python
import instructor
from openai import OpenAI
import base64

client = instructor.from_openai(OpenAI())

with open("invoice.jpg", "rb") as f:
    image_data = base64.b64encode(f.read()).decode()

invoice = client.chat.completions.create(
    model="gpt-4o",
    response_model=Invoice,
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Extract all invoice data from this image:"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
        ]
    }]
)
print(invoice.total_amount)  # Extracted from image, typed float
```

---

#### Feature 10 — `Mode` System (Extraction Backends)

**What it is:**  
Instructor supports multiple extraction *modes* — each representing a different mechanism for getting structured output from the underlying API. Advanced users must understand this to choose the right one for their provider and use case.

```python
import instructor
from instructor import Mode
from openai import OpenAI
from anthropic import Anthropic

# Mode.TOOLS (default for OpenAI) — uses function calling / tool use
client = instructor.from_openai(OpenAI(), mode=Mode.TOOLS)

# Mode.JSON — uses response_format={"type": "json_object"}
client = instructor.from_openai(OpenAI(), mode=Mode.JSON)

# Mode.JSON_SCHEMA — uses response_format with json_schema (strictest)
client = instructor.from_openai(OpenAI(), mode=Mode.JSON_SCHEMA)

# Mode.ANTHROPIC_TOOLS (default for Anthropic) — uses Claude's tool_use
client = instructor.from_anthropic(Anthropic(), mode=Mode.ANTHROPIC_TOOLS)

# Mode.ANTHROPIC_JSON — direct JSON extraction via system prompt
client = instructor.from_anthropic(Anthropic(), mode=Mode.ANTHROPIC_JSON)

# Mode.GEMINI_TOOLS — for Google Gemini
# Mode.MISTRAL_TOOLS — for Mistral models
# Mode.COHERE_TOOLS — for Cohere Command R+
```

**Mode selection guide:**

| Mode | Provider | Guarantee level | Notes |
|------|----------|-----------------|-------|
| `TOOLS` | OpenAI | High | Default; function-call-based |
| `JSON_SCHEMA` | OpenAI | Highest | Strict JSON schema enforcement |
| `JSON` | Any | Medium | Relies on json_object mode |
| `ANTHROPIC_TOOLS` | Anthropic | High | Uses Claude's tool_use blocks |
| `MD_JSON` | Any | Low | Markdown-fenced JSON fallback |

---

#### Feature 11 — Extended Thinking with Claude (Anthropic)

**What it is:**  
Instructor supports Anthropic's extended thinking feature — Claude reasons internally before producing the structured output. This dramatically improves accuracy on complex extraction, multi-step reasoning, and tasks requiring chain-of-thought before committing to a schema.

```python
import instructor
from anthropic import Anthropic
from pydantic import BaseModel, Field
from typing import List

class InvestmentAnalysis(BaseModel):
    company: str
    sector: str
    recommendation: str = Field(description="BUY, HOLD, or SELL")
    target_price: float
    key_risks: List[str] = Field(min_length=2, max_length=5)
    rationale: str = Field(description="Multi-sentence justification")

# Use Mode.TOOLS with thinking parameter — NOT the deprecated Mode.ANTHROPIC_REASONING_TOOLS
client = instructor.from_anthropic(Anthropic(), mode=instructor.Mode.TOOLS)

analysis = client.chat.completions.create(
    model="claude-opus-4-6",
    response_model=InvestmentAnalysis,
    thinking={"type": "enabled", "budget_tokens": 4096},  # Claude thinks before extracting
    messages=[{
        "role": "user",
        "content": "Analyze: Infosys Q3 revenue up 8%, margins compressed, new $500M US deal announced."
    }]
)

print(analysis.recommendation)  # 'HOLD' — with full reasoning behind it
print(analysis.key_risks)        # ['margin compression', 'currency headwinds', ...]
```

**Key details:**
- `Mode.ANTHROPIC_REASONING_TOOLS` is **deprecated** — use `Mode.TOOLS` with the `thinking=` parameter.
- `budget_tokens` controls how much internal reasoning the model does before producing the structured output.
- Extended thinking significantly improves output quality for complex nested schemas, multi-step inference, and ambiguous inputs.
- Works with `claude-opus-4-6`, `claude-sonnet-4-6`, and later Claude models.

---

#### Feature 12 — `create_with_completion` — Raw + Typed Output

**What it is:**  
Sometimes you need both the validated Pydantic object *and* the raw API completion (for token usage, finish reason, metadata). `create_with_completion` returns both.

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel

client = instructor.from_openai(OpenAI())

class Summary(BaseModel):
    title: str
    key_points: list[str]
    word_count: int

# Returns (Summary, raw_completion) tuple
summary, completion = client.chat.completions.create_with_completion(
    model="gpt-4o",
    response_model=Summary,
    messages=[{"role": "user", "content": long_document}]
)

print(summary.title)                         # 'Q3 Results Overview'
print(completion.usage.total_tokens)         # 1847
print(completion.usage.prompt_tokens)        # 1520
print(completion.choices[0].finish_reason)   # 'stop'

# Use for cost tracking
cost_usd = completion.usage.total_tokens * 0.000005  # GPT-4o pricing
```

---

#### Feature 13 — Multi-Language Support

**What it is:**  
Instructor is not Python-only. Full-featured SDKs exist for TypeScript, Ruby, Go, Elixir, and Rust — all with the same Pydantic-style schema validation philosophy.

```typescript
// TypeScript
import Instructor from "@instructor-ai/instructor";
import OpenAI from "openai";
import { z } from "zod";

const client = Instructor({ client: new OpenAI(), mode: "TOOLS" });

const UserSchema = z.object({
  name: z.string(),
  age: z.number().int().positive(),
  email: z.string().email(),
});

const user = await client.chat.completions.create({
  model: "gpt-4o",
  response_model: { schema: UserSchema, name: "User" },
  messages: [{ role: "user", content: "John Smith, 30, john@example.com" }],
});
console.log(user.name); // "John Smith"
```

```go
// Go
import (
    instructor "github.com/instructor-ai/instructor-go/pkg/instructor"
    openai "github.com/sashabaranov/go-openai"
)

type User struct {
    Name  string `json:"name"`
    Age   int    `json:"age"`
}

client := instructor.FromOpenAI(openai.NewClient(apiKey))
var user User
_, err := client.CreateChatCompletion(ctx, openai.ChatCompletionRequest{
    Model:    openai.GPT4o,
    Messages: []openai.ChatCompletionMessage{{Role: "user", Content: "John, 30"}},
}, &user)
```

**Why this matters for advanced use:** If your production stack mixes Python (ML pipeline) and TypeScript (API layer) or Go (microservices), you can use Instructor throughout with consistent type safety.

---



#### Notebook 1 — Core Extraction (Beginner)
```
Title: "Instructor 101 — Typed LLM Outputs in 5 Minutes"

Sections:
  1. Installation and client patching — OpenAI vs Anthropic vs Ollama
  2. Your first response_model — simple User extraction
  3. Field descriptions as prompts — improving extraction quality
  4. Nested models — Address inside User
  5. Optional fields — handling missing data
  6. Type safety demo — IDE autocomplete, mypy check
  7. Comparing: raw JSON prompting vs Instructor (failure rate)
  8. Exercise: Extract a structured entity from your own domain

Runtime: ~25 minutes
```

#### Notebook 2 — Auto-Retry with Validators
```
Title: "Instructor Validators — Teaching the LLM to Self-Correct"

Sections:
  1. Why validation fails with raw prompting
  2. @field_validator — custom validation logic
  3. Instructor retry loop — how it works under the hood
  4. max_retries=3 — debugging retry traces
  5. ValidationError message injection — what the LLM sees
  6. Complex cross-field validation (domain matches email)
  7. Tenacity integration — exponential backoff
  8. Exercise: Build a validator that checks business logic rules

Runtime: ~40 minutes
```

#### Notebook 3 — Streaming Extraction
```
Title: "Instructor Streaming — Live Extraction for Responsive UIs"

Sections:
  1. Partial[Model] — streaming partial objects
  2. Building a live-updating extraction UI (Gradio)
  3. Iterable[Model] — streaming lists of entities
  4. Async streaming — processing multiple documents in parallel
  5. Streaming from Anthropic vs OpenAI (API differences)
  6. Latency benchmarks: streaming vs. non-streaming UX
  7. Exercise: Build a streaming invoice extractor

Runtime: ~45 minutes
```

#### Notebook 4 — Local Model Pipeline
```
Title: "Instructor + Ollama — Fully Local Structured Extraction"

Sections:
  1. Setting up Ollama with Llama 3.1 and Qwen2.5
  2. Instructor + local model — same API as cloud
  3. Benchmark: extraction accuracy vs. GPT-4o on 50 examples
  4. Cost analysis: local inference vs. API calls at scale
  5. RunPod serverless + Instructor integration
  6. Privacy-preserving extraction pipeline (all local)
  7. Exercise: Build a local PII extraction pipeline

Runtime: ~50 minutes (requires local GPU or RunPod)
```

---

## 6. Braintrust

> **Website:** [braintrust.dev](https://braintrust.dev) | **GitHub:** [braintrustdata](https://github.com/braintrustdata)  
> **Note:** The GitHub link in the source list (`brainlid/langchain`) is an Elixir LangChain port — unrelated to Braintrust. The actual SDK is `braintrustdata/braintrust-sdk`.  
> **Install:** `pip install braintrust autoevals`  
> **Core idea:** End-to-end LLM evaluation + observability platform. Run experiments, manage datasets, score with LLM-as-judge, trace production traffic, and iterate — all in one platform. Used by Notion, Stripe, Vercel, Zapier, Airtable.

---

### 6.1 Feature Details

#### Feature 1 — Experiments & A/B Evaluation

**What it is:**  
Define an eval experiment — provide data, a task function, and scorers — and run it. Compare results against a baseline to see which prompt/model/config wins.

```python
from braintrust import Eval
from autoevals import Factuality, AnswerCorrectness

# Define your experiment
Eval(
    "RAG-Pipeline-v2",              # experiment name
    data=lambda: [
        {"input": "What is RAG?", "expected": "RAG stands for Retrieval-Augmented Generation..."},
        {"input": "What is DSPy?", "expected": "DSPy is a framework for programming LMs..."},
        # ... your golden dataset
    ],
    task=lambda input: your_rag_pipeline(input["input"]),
    scores=[Factuality, AnswerCorrectness]
)
```

**Run it:**
```bash
braintrust eval my_eval.py
```

**What the dashboard shows:**
- Each test case: input, expected, actual output, scores.
- Diff against baseline: red = regression, green = improvement.
- Statistical significance of score changes.
- Breakdown by scorer, by model, by prompt version.

---

#### Feature 2 — Dataset Management

**What it is:**  
Version-controlled datasets that persist across experiments — build from golden examples, production traces, or manual annotation.

```python
from braintrust import init_dataset, Span

# Create or load a dataset
dataset = init_dataset("my-project", "golden-qa-dataset")

# Add examples programmatically
dataset.insert({
    "input": "What is the return policy?",
    "expected": "Items can be returned within 30 days with original receipt.",
    "metadata": {"category": "policy", "difficulty": "easy"}
})

# Use in an experiment
Eval(
    "Policy-Bot-v3",
    data=dataset,
    task=your_chatbot,
    scores=[Factuality]
)
```

**Key details:**
- Datasets are versioned — you can pin an experiment to a specific dataset version.
- Tag production traces as dataset examples directly from the UI.
- Export/import datasets as JSONL for compatibility with other tools.

---

#### Feature 3 — AutoEvals Library

**What it is:**  
Pre-built LLM-as-judge scorers for common evaluation tasks.

```python
from autoevals import (
    Factuality,           # Is the answer factually correct?
    Hallucination,        # Does the answer contain made-up information?
    AnswerCorrectness,    # Does the answer match expected?
    Summarization,        # Is this a good summary?
    Toxicity,             # Does the output contain harmful content?
    PromptInjection,      # Did the user attempt prompt injection?
    ClosedQA,             # Is the answer correct given the context?
    Battle,               # Which of two outputs is better?
)

# Each scorer returns score [0,1] + metadata
result = Factuality(
    output="The Eiffel Tower is in Paris.",
    expected="The Eiffel Tower is in Paris, France.",
    input="Where is the Eiffel Tower?"
)
print(result.score)    # 1.0
print(result.metadata) # {"rationale": "The answer is factually correct..."}

# Use any model as the judge
evaluator = Factuality(model="claude-3-5-sonnet-latest")
```

---

#### Feature 4 — Custom Scorers

**What it is:**  
Write your own scorer function — Python code scorer or LLM-as-judge with a custom prompt.

```python
from braintrust import Score

# Code scorer (deterministic)
def word_count_score(input, output, expected=None, **kwargs):
    word_count = len(output.split())
    if word_count <= 50:
        return Score(name="conciseness", score=1.0)
    elif word_count <= 100:
        return Score(name="conciseness", score=0.5)
    else:
        return Score(name="conciseness", score=0.0)

# LLM scorer (subjective)
from autoevals import LLMClassifier

hinglish_naturalness = LLMClassifier(
    name="HinglishNaturalness",
    prompt_template="""
    You are evaluating a Hinglish (Hindi+English mix) TTS script.

    Script: {{output}}

    Rate the naturalness of the Hinglish mixing on a scale of 1-5:
    5 = Completely natural, sounds like real spoken Hinglish
    4 = Mostly natural, minor awkwardness
    3 = Somewhat natural, some unnatural constructions
    2 = Mostly unnatural, forced code-switching
    1 = Completely unnatural

    Respond with JSON: {"score": <1-5>, "reason": "<explanation>"}
    """,
    choice_scores={"5": 1.0, "4": 0.8, "3": 0.6, "2": 0.3, "1": 0.0}
)

Eval(
    "TTS-Script-Quality",
    data=tts_dataset,
    task=generate_tts_script,
    scores=[hinglish_naturalness, word_count_score]
)
```

---

#### Feature 5 — Full-Stack Tracing

**What it is:**  
Instrument every LLM call, tool invocation, and retrieval step with spans — see the complete execution tree for any request.

```python
import braintrust
from braintrust import traced

# Simple logging
with braintrust.start_span("RAG Pipeline", type="task") as span:
    span.log(input={"query": user_query})

    # Retrieval span
    with braintrust.start_span("Vector Retrieval", type="retrieval") as retrieval_span:
        docs = vector_db.search(user_query, k=5)
        retrieval_span.log(output={"docs_retrieved": len(docs)})

    # LLM span
    with braintrust.start_span("Answer Generation", type="llm") as llm_span:
        response = openai_client.chat.completions.create(...)
        llm_span.log(
            input={"prompt": prompt},
            output={"answer": response.choices[0].message.content},
            metadata={"tokens": response.usage.total_tokens}
        )

    span.log(output={"final_answer": response.choices[0].message.content})

# @traced decorator for automatic span creation
@traced
def my_rag_pipeline(query: str) -> str:
    # All LLM calls inside are automatically traced
    ...
```

**What you see in the dashboard:**
- Full waterfall: each span with start time, duration, cost.
- Token usage breakdown per LLM call.
- Latency percentiles (p50, p90, p99).
- Input/output for every span — inspect exactly what was sent.

---

#### Feature 6 — Online Scoring (Production)

**What it is:**  
Score live production traffic in real-time — catch quality degradation before users complain.

```python
from braintrust import logger

# Log every production request
logger.log({
    "input": user_query,
    "output": ai_response,
    "metadata": {"model": "gpt-4o", "user_id": user_id, "session_id": session_id}
})

# Scores are computed asynchronously against production logs
# Configure in the Braintrust UI:
# - Which scorers to run (Factuality, custom)
# - Sampling rate (100% or 10% for cost control)
# - Alert thresholds (Slack alert if Factuality < 0.8)
```

---

#### Feature 7 — Prompt Playground

**What it is:**  
Interactive web UI for testing and iterating on prompts without writing code — non-engineers can contribute.

**Features:**
- Write and test prompts directly in the browser.
- Run against individual dataset examples or the full dataset.
- Side-by-side comparison of two prompt versions.
- Save prompt versions and link them to experiments.
- Share playground sessions with team members.

---

#### Feature 8 — Loop — AI-Assisted Optimization

**What it is:**  
A new (2025) AI-powered feature where you describe what you want to optimize, and Loop generates better prompts, scorers, and datasets automatically.

**How it works:**
1. Show Loop your current prompt + eval results.
2. Describe the improvement goal: "Improve faithfulness on RAG responses."
3. Loop generates prompt variants, evaluates them, and presents the Pareto-optimal options.
4. You approve and deploy — Loop can also generate new scorer prompts and dataset examples.

---

#### Feature 9 — CI/CD Integration

```bash
# In GitHub Actions
- name: Run Braintrust eval
  run: braintrust eval evals/rag_pipeline.eval.py
  env:
    BRAINTRUST_API_KEY: ${{ secrets.BRAINTRUST_API_KEY }}

# Fail if score drops below threshold
- name: Check quality gate
  run: |
    SCORE=$(braintrust eval --json | jq '.summary.scores.Factuality.mean')
    if (( $(echo "$SCORE < 0.85" | bc -l) )); then
      echo "Factuality dropped below threshold: $SCORE"
      exit 1
    fi
```

**Available integrations:** GitHub Actions, GitLab CI, Jenkins, CircleCI, Slack alerts, PagerDuty.

---

#### Feature 10 — OpenTelemetry & Framework Integrations

**What it is:**  
Native OTel exporter — plug Braintrust into your existing observability stack with zero code changes.

**Supported integrations:**
```python
# LangChain
from langchain.callbacks import BraintrustCallbackHandler
handler = BraintrustCallbackHandler()
chain.run(query, callbacks=[handler])

# Instructor
import instructor, braintrust
client = instructor.from_openai(OpenAI())
# Braintrust auto-hooks into Instructor's hooks system

# LiteLLM
import litellm
litellm.callbacks = ["braintrust"]

# OpenTelemetry (generic)
from braintrust.otel import BraintrustSpanExporter
from opentelemetry import trace
# Configure exporter — all LLM spans flow to Braintrust
```

**13+ supported frameworks:** OpenTelemetry, Vercel AI SDK, OpenAI Agent SDK, Instructor, LangChain, LangGraph, Google ADK, Mastra, Pydantic AI, Autogen, CrewAI, LiteLLM, DSPy.

---

#### Feature 11 — Prompt Management as Versioned Artifacts

**What it is:**  
Braintrust treats prompts as first-class managed artifacts — not just strings. Prompts are versioned, linked to experiments, and deployed with approval workflows. Each production trace links back to the exact prompt version that generated it.

```python
from braintrust import load_prompt

# Load a versioned prompt by name — pull from Braintrust registry
prompt = load_prompt("my-project", "rag-system-prompt", version="latest")

# Use it
response = openai_client.chat.completions.create(
    model="gpt-4o",
    messages=prompt.build(context=retrieved_docs, question=user_query)
)

# Each experiment links to the prompt version used
Eval(
    "RAG-v5",
    data=dataset,
    task=lambda x: run_with_prompt(prompt, x),
    scores=[Factuality]
)
```

**Key capability:** When you see a regression in production, you can immediately identify *which prompt version* caused it and roll back — directly from the Braintrust UI.

---

#### Feature 12 — Watch Mode & Rapid Iteration

**What it is:**  
`braintrust eval --watch` re-runs your eval suite every time you save a file — a tight development loop equivalent to TDD for LLM prompts.

```bash
# Automatically re-run evals on file save
braintrust eval evals/rag_pipeline.eval.py --watch

# Or with specific filters
braintrust eval evals/ --filter "category=hard" --watch

# With concurrency control for large eval suites
braintrust eval evals/ --max-concurrency 10  # prevent API rate limit hits
```

**`maxConcurrency` in SDK:**
```python
from braintrust import Eval

# Prevent hitting OpenAI rate limits during large eval runs
Eval(
    "Large-Dataset-Eval",
    data=large_dataset,         # 500 examples
    task=your_task,
    scores=[Factuality],
    max_concurrency=15          # run 15 examples in parallel, queue the rest
)
```

---

#### Feature 13 — Git Metadata Linking & Experiment Reproducibility

**What it is:**  
Every Braintrust experiment automatically captures git commit hash, branch, author, and timestamp — creating a full audit trail linking quality scores to code changes.

```python
from braintrust import Eval
import subprocess

# Git metadata captured automatically when you run braintrust eval
# Each experiment in the dashboard shows:
# - Git commit: abc1234
# - Branch: feature/rag-v2
# - Author: paul@krishai.com
# - Timestamp: 2026-05-06 14:32
# - Files changed: prompts/rag_system.txt, src/retriever.py

# You can also add custom metadata
Eval(
    "RAG-Experiment",
    data=dataset,
    task=your_task,
    scores=[Factuality],
    metadata={
        "model": "gpt-4o",
        "retriever": "ColBERT-v2",
        "vector_db": "Zilliz",
        "embedding_model": "BGE-M3",
        "top_k": 5,
        "experiment_type": "hyperparameter_sweep"
    }
)
```

**Why advanced students need this:** When running 20+ experiments comparing retrieval strategies, being able to filter by metadata (e.g., "show all experiments with top_k=5") and trace back to exact git state is critical for scientific rigor.

---

#### Feature 14 — Brainstore — Purpose-Built AI Database

**What it is:**  
Brainstore is Braintrust's custom database built specifically for AI application logs. Unlike generic databases (Postgres, BigQuery), it's optimized for the access patterns of LLM observability: high-write throughput for production traces, fast read for per-example drill-down, and time-series aggregation for score trends.

**Performance claims:**
- 80× faster query performance than traditional databases on AI log workloads.
- Handles millions of spans per day without degradation.
- Sub-second drill-down into individual traces even at scale.

**What this means for you:**  
When your production system logs thousands of requests/day, Brainstore ensures the dashboard remains responsive. Generic tools like DataDog or Grafana with Postgres backends struggle at this query pattern.

---

#### Feature 15 — Statistical Calibration of LLM Judges

**What it is:**  
An advanced evaluation technique for ensuring your LLM-as-judge scorers agree with human ratings at a statistically reliable level. Braintrust provides tooling to measure and calibrate judge alignment.

```python
from autoevals import LLMClassifier
import numpy as np
from sklearn.metrics import confusion_matrix

# Step 1: Collect human ratings on 100 examples
human_labels = [1, 0, 1, 1, 0, ...]  # 1 = good, 0 = bad

# Step 2: Run your LLM judge on the same examples
judge = LLMClassifier(name="QualityJudge", prompt_template="...")
judge_labels = [judge(output=ex["output"], ...).score >= 0.5 for ex in examples]

# Step 3: Compute True Positive Rate and True Negative Rate
tn, fp, fn, tp = confusion_matrix(human_labels, judge_labels).ravel()
tpr = tp / (tp + fn)  # sensitivity — when it's good, does judge say good?
tnr = tn / (tn + fp)  # specificity — when it's bad, does judge say bad?

print(f"TPR: {tpr:.2f}")  # target: > 0.85
print(f"TNR: {tnr:.2f}")  # target: > 0.80

# Step 4: If TPR/TNR are low, iterate on the judge prompt
# A well-calibrated judge should have TPR > 0.85 and TNR > 0.80
# before you trust it for automated evaluation
```

**Why this matters:** An uncalibrated LLM judge can have TPR of 0.95 but TNR of 0.40 — it says "good" to almost everything. This gives you false confidence in your eval results. Calibration is a prerequisite for scientific eval methodology.

---



#### Notebook 1 — First Experiment
```
Title: "Braintrust 101 — Running Your First LLM Evaluation"

Sections:
  1. Setup — pip install braintrust autoevals, API key
  2. Anatomy of an Eval: data, task, scores
  3. Building a golden dataset (10 QA pairs)
  4. Running Factuality + AnswerCorrectness scorers
  5. Reading the dashboard — per-example breakdown
  6. Diffing against baseline — finding regressions
  7. Adding a code scorer (word count, latency)
  8. Exercise: Eval your own chatbot on 20 questions

Runtime: ~35 minutes
```

#### Notebook 2 — Prompt A/B Testing
```
Title: "Prompt Comparison — Finding the Best System Prompt"

Sections:
  1. Creating 3 prompt variants for the same task
  2. Running all 3 as experiments against the same dataset
  3. Statistical significance testing — is the difference real?
  4. Per-category breakdown — which prompt wins on hard cases?
  5. Saving the winner as the new baseline
  6. Prompt versioning and rollback
  7. Exercise: A/B test your RAG system prompt

Runtime: ~45 minutes
```

#### Notebook 3 — Custom LLM Judge
```
Title: "Building Domain-Specific Scorers with Braintrust"

Sections:
  1. Why AutoEvals isn't enough for domain-specific tasks
  2. Writing a Hinglish naturalness LLM scorer
  3. Calibrating the scorer against human ratings (TPR/TNR)
  4. Statistical calibration methods
  5. Combining multiple scorers with weights
  6. Custom code scorer for business logic validation
  7. Exercise: Build a scorer for your own quality criteria

Runtime: ~50 minutes
```

#### Notebook 4 — Agent Tracing & Failure Analysis
```
Title: "Tracing Multi-Step Agents with Braintrust"

Sections:
  1. Instrumenting a ReAct agent with @traced
  2. Full waterfall view — every tool call + LLM call
  3. Identifying failure modes from traces
  4. Building a failure taxonomy (open coding)
  5. Failure transition analysis — where do agents go wrong?
  6. Using traces as dataset examples for targeted eval
  7. Exercise: Trace and analyze your own production agent

Runtime: ~60 minutes
```

#### Notebook 5 — CI/CD Integration
```
Title: "Braintrust in CI — Preventing LLM Quality Regressions"

Sections:
  1. Writing your eval as a .eval.py file
  2. GitHub Actions workflow setup
  3. Quality gates — fail builds on score drops
  4. Slack alerts for production score degradation
  5. Nightly eval runs vs. PR-triggered runs
  6. Cost management — sampling rates for expensive evals
  7. Exercise: Add Braintrust to your project's CI pipeline

Runtime: ~40 minutes
```

---

## 7. Quick Comparison Matrix

| Dimension | DSPy | Guidance | Promptfoo | Outlines | Instructor | Braintrust |
|-----------|------|----------|-----------|----------|------------|------------|
| **Primary job** | Prompt optimization | Constrained generation | LLM testing & red team | Guaranteed structure | Structured extraction | Eval & observability |
| **Guarantee level** | Optimized, not guaranteed | Token-level math | Test coverage | Token-level math | Validation + retry | Experiment tracking |
| **Prompt writing** | Automated | Manual (Python) | Manual (YAML) | N/A | N/A | N/A |
| **Works local** | ✅ Full | ✅ Full | ✅ Full | ✅ Full | ✅ Full | ⚠️ Partial |
| **Works API** | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes |
| **RAG support** | Native | Via tools | Native assertions | N/A | Via extraction | Native tracing |
| **Agent support** | dspy.ReAct, CodeAct, RLM | Via Python control flow | Trajectory assertions | N/A | Via extraction | Full agent tracing |
| **Streaming** | ✅ Yes | ✅ Live widget | ❌ No | ✅ Yes | ✅ Partial[Model] | ❌ No |
| **Async** | ✅ Yes | ⚠️ Partial | ❌ No | ✅ Yes | ✅ Full | ❌ No |
| **CI/CD integration** | ⚠️ Partial | ❌ No | ✅ First-class | ❌ No | ❌ No | ✅ First-class |
| **Extended thinking** | ❌ No | ❌ No | ❌ No | ❌ No | ✅ Claude only | ❌ No |
| **Multi-language** | Python only | Python only | JS/Python | Python only | Py/TS/Go/Ruby/Rust | Py/TS |
| **Finetuning support** | ✅ BetterTogether | ❌ No | ❌ No | ❌ No | ❌ No | ❌ No |
| **Learning curve** | High | Medium | Low | Low | Very low | Medium |
| **Best with** | Complex multi-stage pipelines | Local models, production serving | Any LLM app for CI | High-stakes production APIs | Any LLM client, fast extraction | Any stack needing eval+observability |

---

## 8. Recommended Notebook Sequencing

### For USD Graduate Course (Module ordering)

```
Week 1:  Instructor         → Core concept: typed LLM outputs (lowest barrier)
Week 2:  Outlines           → Token-level constraints vs. post-gen validation
Week 3:  Guidance           → Python-native control flow, CFGs, fast-forwarding
Week 4:  Promptfoo          → Testing LLM outputs like software (CI/CD mindset)
Week 5:  Braintrust         → Evaluation, observability, statistical calibration
Week 6:  DSPy               → Optimization, SIMBA, GEPA, RLM (capstone module)
```

### For KrishAI Production Work (Priority ordering)

```
Priority 1: Instructor      → Immediate ROI for any extraction pipeline
Priority 2: Braintrust      → Quality assurance before client deployment
Priority 3: Promptfoo       → CI/CD gate on prompt changes
Priority 4: Outlines        → For high-stakes structured output requirements
Priority 5: DSPy            → For complex multi-stage pipelines needing optimization
Priority 6: Guidance        → For local model deployments needing token control
```

### For YouTube Content (Engagement ordering)

```
Video 1: Instructor         → "Get Structured Output from ANY LLM in 5 Minutes"
Video 2: Outlines           → "LLMs That CANNOT Produce Invalid JSON"
Video 3: DSPy               → "Stop Writing Prompts — Let DSPy Write Them For You"
Video 4: Guidance           → "Control LLMs Token by Token with Python"
Video 5: Promptfoo          → "Unit Test Your AI Apps Before They Break in Production"
Video 6: Braintrust         → "How Top AI Teams Evaluate LLMs at Scale"
```

---

## 9. Advanced Student Notes — What Trips Up Graduate-Level Engineers

These are the non-obvious gotchas, architectural trade-offs, and research-level nuances that are easy to miss but critical for advanced practitioners.

### DSPy
- **SIMBA vs MIPROv2 is not obvious:** SIMBA outperforms MIPROv2 on larger models and agent tasks, but MIPROv2 is faster and better on small models + CoT. Always benchmark both.
- **RLM is experimental and requires Deno:** The Pyodide/WASM sandbox depends on Deno installation. For production, use E2B or Modal as the interpreter backend.
- **Optimization is expensive:** Running MIPROv2 with 20 trials on a 3-step pipeline = 60+ API calls just for the optimizer. Budget accordingly.
- **`dspy.context()` is essential for multi-model pipelines:** Use it to route cheap steps to small models and critical steps to large models within the same program.
- **Assertions trigger retry loops — watch your API costs:** Each `dspy.Assert` failure = one additional API call. In a multi-step pipeline, costs can compound fast.

### Guidance
- **Token healing is not optional for local models:** Without it, boundary tokens corrupt constrained generation. It's on by default in Guidance but often missing in custom implementations.
- **Stateless vs stateful is a correctness concern, not just performance:** A stateful `@guidance` function that doesn't read back values is logically correct but slower. A stateless function that *should* read back values silently breaks.
- **Fast-forwarding changes the token count:** When benchmarking Guidance latency, fast-forwarded tokens appear instantaneous — factor this out when comparing to raw generation.
- **The llguidance Rust engine has ~50μs overhead per step** — negligible for 200-token outputs, non-negligible for 2000-token outputs at scale. Profile before committing to local deployment.

### Outlines
- **vLLM V1 defaults to xgrammar, not Outlines:** If deploying on vLLM V1, explicitly set `--guided-decoding-backend outlines` or verify xgrammar covers your schema. xgrammar has faster pre-computation for simple schemas but can take minutes on complex recursive ones.
- **Outlines returns a string — you still cast it:** Unlike Instructor, Outlines generators always return strings. `Character.model_validate_json(result)` is your responsibility.
- **`outlines-core` is the embedding path for serving infra:** If your team is building a custom inference server (e.g., on top of vLLM, TGI, or proprietary hardware), `outlines-core`'s `Guide` + `Index` + `Vocabulary` API is how you embed structured generation without taking the full Python dependency.
- **Pre-computed masks vs. on-the-fly:** Outlines pre-computes token masks for all automaton states. This means startup time grows with schema complexity. For very large or deeply recursive schemas, consider llguidance (Guidance's engine) which computes masks lazily.

### Instructor
- **`Mode` is not just a setting — it changes the extraction mechanism entirely:** `Mode.JSON_SCHEMA` uses strict JSON schema enforcement (supported by newer OpenAI models), `Mode.TOOLS` uses function calling, `Mode.MD_JSON` falls back to markdown-fenced JSON parsing. Choosing wrong → silent quality degradation.
- **Extended thinking + Instructor requires `Mode.TOOLS`:** The deprecated `Mode.ANTHROPIC_REASONING_TOOLS` no longer works. Use `thinking={"type": "enabled", "budget_tokens": N}` with `Mode.TOOLS`.
- **Retry cost compounds:** With `max_retries=3` and a complex schema, a single bad example can cost 4× the tokens. Monitor retry rates in production via the hooks system.
- **`create_with_completion` is the production-grade API:** Always prefer it over `create` when you need token usage for cost tracking. `create` discards the raw completion.
- **Pydantic v2 validators are sync-only by default:** If you write async validators (e.g., DB lookup for uniqueness), you need `model_validator(mode='wrap')` with an async wrapper. This is a common stumbling block.

### Promptfoo
- **`llm-rubric` uses your judge model's API — costs stack up:** Running 100 test cases with `llm-rubric` using GPT-4o as judge costs ~100 judge calls on top of 100 test calls. For large test suites, use `llm-rubric` sparingly and rely on deterministic assertions for the majority.
- **Red team plugins generate adversarial inputs using an LLM:** The `jailbreak:iterative` strategy iterates 20+ times per test case. For a chatbot with 10 endpoints, a full red team run can cost $50–150 in API calls. Plan and sample wisely.
- **CI quality gates need a stable pass threshold:** If your devset has 20 examples and one flips from pass→fail due to LLM nondeterminism, your CI breaks. Use larger devsets (50+) and set thresholds at the 90th percentile, not 100%.
- **Watch mode doesn't cache by default:** Add `--cache` explicitly in dev to avoid re-running identical prompts when only test cases changed.

### Braintrust
- **Statistical significance is non-trivial at small N:** With 20 eval examples, a 5% score improvement is not statistically significant. Braintrust shows confidence intervals — pay attention to them. Target N ≥ 100 for meaningful comparisons.
- **Brainstore is proprietary:** Unlike Phoenix (which uses OTel + Postgres), Brainstore is Braintrust's closed-source database. If you self-host, you're running Brainstore alongside a cloud control plane — there's no fully on-prem option in the open-source version.
- **LLM judge calibration is a prerequisite:** An uncalibrated judge with TPR=0.95 but TNR=0.40 will pass almost everything as "good" — making your evals meaningless. Always calibrate against human labels on at least 100 examples before automating a judge.
- **Watch mode (`--watch`) is local only:** Production monitoring requires the online scoring setup, which streams logs to Braintrust's API. Watch mode only works for offline eval files.
- **Prompt versioning requires discipline:** If you iterate on prompts outside Braintrust (e.g., in code), the version history breaks. Commit to managing prompts as Braintrust artifacts from day 1, or use git hashes as the version identifier.

---

*Generated: May 2026 | Research sources: Official docs (dspy.ai, dottxt-ai.github.io, python.useinstructor.com, promptfoo.dev, braintrust.dev, guidance-ai/guidance GitHub), Stanford NLP papers, AWS ML Blog, DataCamp, Medium, Reddit, arxiv.org*

