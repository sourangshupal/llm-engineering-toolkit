<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/uv-package%20manager-8A2BE2?logo=rocket&logoColor=white" alt="uv package manager">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter Notebooks">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT">
</p>

<h1 align="center">
  🧠 LLM Libraries — Deep-Feature Implementation
</h1>

<p align="center">
  <b>6 Libraries · 27 Notebooks · 71+ Features · Production-Ready</b>
</p>

<p align="center">
  <a href="#-libraries-covered">Libraries</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-cost-control">Cost Control</a> •
  <a href="#-notebook-guide">Notebooks</a> •
  <a href="#-comparison-matrix">Comparison</a>
</p>

---

## 🎯 What Is This?

This repository contains **deep-feature implementations** of the 6 most important LLM engineering libraries, designed for:

- 🎓 **USD Graduate Course** — Structured 6-week curriculum
- 🏢 **KrishAI Technologies** — Production reference implementations
- 📺 **YouTube Content** — Engaging, practical demos

> **Philosophy:** We don't just show "Hello World" examples. We implement **every major feature** from the official documentation, research papers, and production best practices — with cost controls, CI/CD integration, and real-world patterns.

---

## 📚 Libraries Covered

| Week | Library | Notebooks | Core Concept | Stars |
|------|---------|-----------|--------------|-------|
| 1 | 🎯 [**Instructor**](#1-instructor) | 4 | Typed LLM outputs (lowest barrier) | 12.9K |
| 2 | 🔒 [**Outlines**](#2-outlines) | 4 | Token-level guaranteed structure | 13.8K |
| 3 | 🎮 [**Guidance**](#3-guidance) | 4 | Python-native control flow | 21.4K |
| 4 | 🧪 [**Promptfoo**](#4-promptfoo) | 4 | Unit-test LLMs like software | 20.8K |
| 5 | 📊 [**Braintrust**](#5-braintrust) | 5 | Evaluation + observability | — |
| 6 | 🚀 [**DSPy**](#6-dspy) | 6 | Optimization + agents (capstone) | 34.2K |

---

## 🗂️ Project Structure

```
llm-engineering-toolkit/
├── 📦 pyproject.toml              # uv-managed dependencies (322 packages)
├── 🔒 uv.lock                     # Reproducible lock file
├── 🚀 setup.sh                    # One-command automated setup
├── 🛠️ Makefile                    # 15 developer shortcuts
├── 📖 README.md                   # This file
├── 🔑 .env.example                # API keys + cost-control toggles
│
├── 📓 notebooks/                  # 27 implementation notebooks
│   ├── 01_instructor/             # 4 notebooks
│   ├── 02_outlines/               # 4 notebooks
│   ├── 03_guidance/               # 4 notebooks
│   ├── 04_promptfoo/              # 4 notebooks
│   ├── 05_braintrust/             # 5 notebooks
│   └── 06_dspy/                   # 6 notebooks
│
├── 🧰 src/                        # Shared Python utilities
│   ├── config.py                  # Unified LM config (OpenAI/Anthropic/Ollama)
│   ├── cost_tracker.py            # Per-notebook cost estimates
│   ├── datasets.py                # Synthetic generators (zero API cost)
│   └── metrics.py                 # Evaluation metrics
│
├── 📊 data/                       # 5 synthetic datasets
│   ├── qa_pairs.jsonl             # 30 QA pairs
│   ├── math_problems.jsonl        # 50 GSM8K-style problems
│   ├── sentiment_data.jsonl       # 100 classification examples
│   ├── invoices.jsonl             # 20 invoice texts
│   └── rag_contexts.jsonl         # 30 RAG contexts
│
├── ⚙️ configs/                    # YAML configurations
│   └── promptfooconfig.yaml       # Sample Promptfoo eval config
│
└── 🚀 scripts/                    # Setup & deployment
    ├── ollama_setup.sh            # Pull local models
    ├── local_finetune.sh          # Local GPU setup
    └── runpod_setup.md            # Cloud GPU guide
```

---

## ⚡ Quick Start

### Prerequisites

- **Python 3.11+**
- **uv** package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **Node.js** (optional, for full Promptfoo features)
- **Ollama** (optional, for free local inference)

### 1-Minute Setup

```bash
# Clone the repository
git clone https://github.com/sourangshupal/llm-engineering-toolkit.git
cd llm-engineering-toolkit

# Run automated setup (installs deps, Jupyter kernel)
make install

# Add your API keys
cp .env.example .env
# Edit .env with your keys

# (Optional) Pull free local models
make ollama-setup

# Start Jupyter Lab
make notebooks
```

Then open [http://localhost:8888](http://localhost:8888) and navigate to `notebooks/01_instructor/`.

### 🖥️ Streamlit Teaching App

An interactive demo app is included to explore each library side-by-side:

```bash
# Start the Streamlit app
make app
```

Then open [http://localhost:8501](http://localhost:8501).

The app provides:
- One page per library (Instructor, Outlines, Guidance, Promptfoo, Braintrust, DSPy).
- Per-feature tabs showing **without library** vs **with library** comparisons.
- Live interactive inputs and code snippets.
- Built-in cost controls: premium API, cheap API, or free local Ollama.

### Makefile Commands

| Command | Description |
|---------|-------------|
| `make install` | 🔧 First-time setup |
| `make sync` | 🔄 Sync uv dependencies |
| `make ollama-setup` | 🦙 Pull local Ollama models |
| `make notebooks` | 📓 Start Jupyter Lab |
| `make app` | 🖥️ Start the Streamlit teaching app |
| `make eval` | 🧪 Run Promptfoo evaluation |
| `make redteam` | 🚨 Run red team scan |
| `make braintrust-eval` | 📊 Run Braintrust eval |
| `make fmt` | ✨ Format code with ruff |
| `make lint` | 🔍 Lint code with ruff |
| `make test` | 🧪 Run pytest |
| `make clean` | 🧹 Clean cache files |
| `make cost-report` | 💰 Show full cost report |

---

## 💰 Cost Control

Every notebook includes a **cost estimate cell**. You control costs via `.env`:

| Mode | Setting | Full Course Cost | Speed |
|------|---------|------------------|-------|
| 🏎️ **Premium** (GPT-4o) | Default | ~$50-75 | Fastest |
| 💎 **Cheap** (GPT-4o-mini) | `USE_SMALL_MODEL=true` | ~$5-10 | Fast |
| 🆓 **Free** (Local) | `USE_OLLAMA=true` | **$0** | CPU/GPU |

### Cost-Saving Tips

```bash
# .env file
USE_SMALL_MODEL=true        # 10x cheaper API calls
USE_OLLAMA=true            # Fully local inference
SAMPLE_SIZE=50             # Reduce dataset size
DSPY_OPTIMIZER_TRIALS=10   # Fewer optimization trials
REDTEAM_SAMPLE_SIZE=50     # Smaller red team scan
```

---

## 📓 Notebook Guide

---

### 🎯 1. Instructor — Typed LLM Outputs

> **GitHub:** [instructor-ai/instructor](https://github.com/instructor-ai/instructor) | **Downloads:** 3M+/month  
> **Core idea:** The cleanest way to get validated Pydantic objects from any LLM. Patch your existing client with one line.

**Features Implemented:**
- ✅ One-line client patching (`instructor.from_openai`, `from_anthropic`, `from_provider`)
- ✅ 15+ provider support (OpenAI, Anthropic, Google, Mistral, Cohere, Groq, Ollama, vLLM)
- ✅ Automatic validation + retries with error feedback
- ✅ Nested & complex Pydantic schemas
- ✅ Streaming partial objects (`create_partial`, `create_iterable`)
- ✅ Hooks system for logging and cost tracking
- ✅ Field-level validators as prompts
- ✅ Async support (`AsyncOpenAI`)
- ✅ Multimodal extraction (vision + text)
- ✅ Mode system (`TOOLS`, `JSON_SCHEMA`, `ANTHROPIC_TOOLS`)
- ✅ Extended thinking with Claude (`thinking=` parameter, NOT deprecated `ANTHROPIC_REASONING_TOOLS`)
- ✅ `create_with_completion` for raw + typed output
- ✅ Multi-language SDKs (TypeScript, Go, Ruby, Elixir, Rust)

**Notebooks:**
| # | Title | Runtime |
|---|-------|---------|
| 1.1 | [Core Extraction](notebooks/01_instructor/01_core_extraction.ipynb) | ~25 min |
| 1.2 | [Validators & Self-Correction](notebooks/01_instructor/02_validators.ipynb) | ~40 min |
| 1.3 | [Streaming for Responsive UIs](notebooks/01_instructor/03_streaming.ipynb) | ~45 min |
| 1.4 | [Local Pipeline with Ollama](notebooks/01_instructor/04_local_pipeline.ipynb) | ~50 min |

---

### 🔒 2. Outlines — Guaranteed Structured Generation

> **GitHub:** [dottxt-ai/outlines](https://github.com/dottxt-ai/outlines) | **Stars:** 13.8K  
> **Core idea:** Mathematically guaranteed structured generation. The model physically cannot produce invalid output.

**Features Implemented:**
- ✅ Token-level constraint enforcement via finite-state automata (FSA)
- ✅ Pydantic model output — always valid JSON
- ✅ Full JSON Schema spec support
- ✅ Regex-guided generation
- ✅ Context-free grammars (Lark + EBNF)
- ✅ Choice / Enum generation (zero hallucination)
- ✅ Function signature generation (schema from Python function)
- ✅ Vision model support (`Chat` + `Image` inputs)
- ✅ Multi-backend (Transformers, vLLM, Ollama, SGLang, OpenAI)
- ✅ Async & streaming
- ✅ Standalone logits processors (`JSONLogitsProcessor`)
- ✅ vLLM guided decoding integration (`guided_*` params)
- ✅ `outlines-core` Rust library for custom serving

**Notebooks:**
| # | Title | Runtime |
|---|-------|---------|
| 2.1 | [Token-Level Constraints](notebooks/02_outlines/01_token_constraints.ipynb) | ~35 min |
| 2.2 | [Pydantic Production Pipelines](notebooks/02_outlines/02_pydantic_pipeline.ipynb) | ~50 min |
| 2.3 | [CFG Code & SQL Generation](notebooks/02_outlines/03_cfg_codegen.ipynb) | ~45 min |
| 2.4 | [Vision + Structured Output](notebooks/02_outlines/04_vision_structure.ipynb) | ~40 min |

---

### 🎮 3. Guidance — Python-Native Control Flow

> **GitHub:** [guidance-ai/guidance](https://github.com/guidance-ai/guidance) | **Stars:** 21.4K  
> **Core idea:** Interleave Python logic directly with LLM generation. Token-by-token control with conditionals, loops, regex, grammars.

**Features Implemented:**
- ✅ Python-native control flow (`@guidance` decorator)
- ✅ JSON schema enforcement with Pydantic (`guidance.json`)
- ✅ Regex-guided generation at token level
- ✅ Context-free grammars (Lark format)
- ✅ `select()` for exact choices (guaranteed, no parsing)
- ✅ Single API call execution (no prompt chaining latency)
- ✅ `@guidance` composability (stateless vs stateful)
- ✅ Jupyter Notebook live streaming widget
- ✅ Multi-backend (Transformers, llama.cpp, OpenAI, Anthropic, Azure)
- ✅ Token healing (prevents tokenization artifacts)
- ✅ `capture()`, `with_temperature()`, `one_or_more()`, `zero_or_more()`
- ✅ Fast-forwarding of deterministic tokens

**Notebooks:**
| # | Title | Runtime |
|---|-------|---------|
| 3.1 | [Constrained Generation Basics](notebooks/03_guidance/01_constrained_gen.ipynb) | ~30 min |
| 3.2 | [CFG & SQL Generation](notebooks/03_guidance/02_cfg_sql.ipynb) | ~45 min |
| 3.3 | [Agent Logic & Tool Integration](notebooks/03_guidance/03_agent_logic.ipynb) | ~40 min |
| 3.4 | [Benchmark Showdown](notebooks/03_guidance/04_benchmark_showdown.ipynb) | ~60 min |

---

### 🧪 4. Promptfoo — Unit Tests for LLMs

> **GitHub:** [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo) | **Stars:** 20.8K  
> **Core idea:** Unit-testing framework for LLM prompts, RAG pipelines, and agents. YAML-based, CI/CD native.

**Features Implemented:**
- ✅ YAML-based test suites (`promptfooconfig.yaml`)
- ✅ Multi-provider comparison matrix (GPT-4o vs Claude vs Llama)
- ✅ 20+ assertion types (`equals`, `contains`, `regex`, `is-json`, `latency`, `cost`)
- ✅ LLM-as-Judge (`llm-rubric`) with weighted scoring
- ✅ Red teaming & vulnerability scanning (50+ plugins)
- ✅ CI/CD integration (GitHub Actions, GitLab, Jenkins)
- ✅ Agent & multi-turn evaluation (`trajectory:tool-used`)
- ✅ RAG-specific assertions (`faithfulness`, `context-recall`, `context-precision`)
- ✅ Python library mode (`promptfoo.evaluate()`)
- ✅ Both Node.js and Python installation paths

**Notebooks:**
| # | Title | Runtime |
|---|-------|---------|
| 4.1 | [First Eval Suite](notebooks/04_promptfoo/01_first_eval.ipynb) | ~30 min |
| 4.2 | [RAG Pipeline Testing](notebooks/04_promptfoo/02_rag_testing.ipynb) | ~50 min |
| 4.3 | [Red Team Run](notebooks/04_promptfoo/03_redteam.ipynb) | ~60 min |
| 4.4 | [Custom LLM-as-Judge](notebooks/04_promptfoo/04_custom_judge.ipynb) | ~40 min |

---

### 📊 5. Braintrust — Evaluation & Observability

> **Website:** [braintrust.dev](https://braintrust.dev) | **Users:** Notion, Stripe, Vercel, Zapier, Airtable  
> **Core idea:** End-to-end LLM evaluation + observability. Run experiments, manage datasets, score with LLM-as-judge, trace production traffic.

**Features Implemented:**
- ✅ Experiments & A/B evaluation (`Eval`)
- ✅ Dataset management (versioned, persistent)
- ✅ AutoEvals library (`Factuality`, `Hallucination`, `Toxicity`, `Battle`)
- ✅ Custom scorers (code + LLM-based)
- ✅ Full-stack tracing (`@traced`, `start_span`)
- ✅ Online scoring (production monitoring)
- ✅ Prompt Playground (interactive web UI)
- ✅ Loop — AI-assisted optimization
- ✅ CI/CD integration (GitHub Actions, GitLab, CircleCI)
- ✅ OpenTelemetry & framework integrations (LangChain, Instructor, LiteLLM, DSPy)
- ✅ Prompt management as versioned artifacts
- ✅ Watch mode for rapid iteration (`--watch`)
- ✅ Git metadata linking & experiment reproducibility
- ✅ Brainstore (purpose-built AI database)
- ✅ Statistical calibration of LLM judges (TPR/TNR)

**Notebooks:**
| # | Title | Runtime |
|---|-------|---------|
| 5.1 | [First Experiment](notebooks/05_braintrust/01_first_experiment.ipynb) | ~35 min |
| 5.2 | [Prompt A/B Testing](notebooks/05_braintrust/02_ab_testing.ipynb) | ~45 min |
| 5.3 | [Custom LLM Judge](notebooks/05_braintrust/03_custom_judge.ipynb) | ~50 min |
| 5.4 | [Agent Tracing](notebooks/05_braintrust/04_agent_tracing.ipynb) | ~60 min |
| 5.5 | [CI/CD Integration](notebooks/05_braintrust/05_ci_integration.ipynb) | ~40 min |

---

### 🚀 6. DSPy — Programming Language Models

> **GitHub:** [stanfordnlp/dspy](https://github.com/stanfordnlp/dspy) | **Stars:** 34.2K  
> **Core idea:** Programming — not prompting — language models. Define what the model should do in clean Python. DSPy compiles the best prompt automatically.

**Features Implemented:**
- ✅ Signatures (typed input/output pairs, replacing hand-written prompts)
- ✅ Core modules: `Predict`, `ChainOfThought`, `ProgramOfThought`, `ReAct`, `CodeAct`, `Refine`, `RLM`, `MultiChainComparison`, `BestOfN`, `Parallel`
- ✅ Optimizers: `BootstrapFewShot`, `MIPROv2`, `SIMBA`, `GEPA`, `Ensemble`, `BetterTogether`, `BootstrapFinetune`
- ✅ GEPA (Genetic-Pareto Prompt Evolution) — outperforms RL on benchmarks
- ✅ SIMBA (Stochastic Introspective Mini-Batch Ascent) — best for agents
- ✅ MLflow integration for optimizer tracking
- ✅ Assertions (`Assert`, `Suggest`) for runtime constraints
- ✅ Multi-LM support (`dspy.LM`, `dspy.context`)
- ✅ RAG pipelines with multi-hop retrieval
- ✅ ReAct agents with MCP tools
- ✅ Evaluation framework (`Evaluate`, `SemanticF1`, `CompleteAndGrounded`)
- ✅ Save/load, streaming, async, caching

**Notebooks:**
| # | Title | Runtime |
|---|-------|---------|
| 6.1 | [Signatures & Core Modules](notebooks/06_dspy/01_signatures_modules.ipynb) | ~20 min |
| 6.2 | [Optimizers: Bootstrap vs MIPROv2](notebooks/06_dspy/02_optimizers.ipynb) | ~45 min |
| 6.3 | [RAG with Assertions](notebooks/06_dspy/03_rag_pipeline.ipynb) | ~60 min |
| 6.4 | [ReAct Agent with Tools](notebooks/06_dspy/04_react_agent.ipynb) | ~45 min |
| 6.5 | [GEPA Optimizer Deep Dive](notebooks/06_dspy/05_gepa_optimizer.ipynb) | ~90 min |
| 6.6 | [Finetuning + BetterTogether](notebooks/06_dspy/06_finetuning.ipynb) | ~4 hours |

---

## 📊 Comparison Matrix

| Dimension | 🎯 Instructor | 🔒 Outlines | 🎮 Guidance | 🧪 Promptfoo | 📊 Braintrust | 🚀 DSPy |
|-----------|-------------|-------------|-------------|--------------|---------------|---------|
| **Primary job** | Structured extraction | Guaranteed structure | Constrained generation | LLM testing | Eval & observability | Prompt optimization |
| **Guarantee level** | Validation + retry | Token-level math | Token-level math | Test coverage | Experiment tracking | Optimized, not guaranteed |
| **Prompt writing** | N/A | N/A | Manual (Python) | Manual (YAML) | N/A | Automated |
| **Works local** | ✅ Full | ✅ Full | ✅ Full | ✅ Full | ⚠️ Partial | ✅ Full |
| **Works API** | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes |
| **RAG support** | Via extraction | N/A | Via tools | Native assertions | Native tracing | Native |
| **Agent support** | Via extraction | N/A | Via control flow | Trajectory assertions | Full tracing | ReAct, CodeAct, RLM |
| **Streaming** | ✅ Partial[Model] | ✅ Yes | ✅ Live widget | ❌ No | ❌ No | ✅ Yes |
| **Async** | ✅ Full | ✅ Yes | ⚠️ Partial | ❌ No | ❌ No | ✅ Yes |
| **CI/CD integration** | ❌ No | ❌ No | ❌ No | ✅ First-class | ✅ First-class | ⚠️ Partial |
| **Extended thinking** | ✅ Claude only | ❌ No | ❌ No | ❌ No | ❌ No | ❌ No |
| **Multi-language** | Py/TS/Go/Rust | Python only | Python only | JS/Python | Py/TS | Python only |
| **Finetuning support** | ❌ No | ❌ No | ❌ No | ❌ No | ❌ No | ✅ BetterTogether |
| **Learning curve** | Very low | Low | Medium | Low | Medium | High |

---

## 🎓 Recommended Sequencing

### For USD Graduate Course

```
Week 1:  🎯 Instructor    → Typed LLM outputs (lowest barrier)
Week 2:  🔒 Outlines      → Token-level constraints vs post-gen validation
Week 3:  🎮 Guidance      → Python-native control flow, CFGs, fast-forwarding
Week 4:  🧪 Promptfoo     → Testing LLM outputs like software (CI/CD mindset)
Week 5:  📊 Braintrust    → Evaluation, observability, statistical calibration
Week 6:  🚀 DSPy          → Optimization, SIMBA, GEPA, RLM (capstone module)
```

### For KrishAI Production (Priority Order)

```
Priority 1: 🎯 Instructor  → Immediate ROI for any extraction pipeline
Priority 2: 📊 Braintrust  → Quality assurance before client deployment
Priority 3: 🧪 Promptfoo   → CI/CD gate on prompt changes
Priority 4: 🔒 Outlines    → For high-stakes structured output requirements
Priority 5: 🚀 DSPy        → For complex multi-stage pipelines needing optimization
Priority 6: 🎮 Guidance    → For local model deployments needing token control
```

### For YouTube Content (Engagement Order)

```
Video 1: 🎯 Instructor  → "Get Structured Output from ANY LLM in 5 Minutes"
Video 2: 🔒 Outlines    → "LLMs That CANNOT Produce Invalid JSON"
Video 3: 🚀 DSPy        → "Stop Writing Prompts — Let DSPy Write Them For You"
Video 4: 🎮 Guidance    → "Control LLMs Token by Token with Python"
Video 5: 🧪 Promptfoo   → "Unit Test Your AI Apps Before They Break in Production"
Video 6: 📊 Braintrust  → "How Top AI Teams Evaluate LLMs at Scale"
```

---

## 🔑 API Keys Required

| Service | Key | Required For | Get It At |
|---------|-----|--------------|-----------|
| OpenAI | `OPENAI_API_KEY` | Most notebooks (unless using Ollama) | [platform.openai.com](https://platform.openai.com) |
| Anthropic | `ANTHROPIC_API_KEY` | Claude notebooks | [console.anthropic.com](https://console.anthropic.com) |
| Braintrust | `BRAINTRUST_API_KEY` | Week 5 notebooks | [braintrust.dev](https://braintrust.dev) |
| Google | `GOOGLE_API_KEY` | Gemini demos (optional) | [makersuite.google.com](https://makersuite.google.com) |
| Mistral | `MISTRAL_API_KEY` | Mistral demos (optional) | [console.mistral.ai](https://console.mistral.ai) |
| Groq | `GROQ_API_KEY` | Fast inference demos (optional) | [console.groq.com](https://console.groq.com) |

---

## 🖥️ Hardware Requirements

| Task | Minimum | Recommended | Cloud Alternative |
|------|---------|-------------|-------------------|
| **CPU inference** | 8GB RAM | 16GB RAM | — |
| **GPU inference** | 8GB VRAM | 16GB+ VRAM | RunPod / Lambda |
| **Fine-tuning** | 16GB VRAM | 24GB+ VRAM | RunPod A6000 (~$2.50/hr) |
| **DSPy optimization** | — | — | API only |

---

## 🧪 Running Tests

```bash
# Run all tests
make test

# Run specific test file
uv run pytest tests/test_instructor.py -v

# Type checking
make typecheck

# Linting
make lint
```

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Install with dev dependencies
uv sync --all-extras

# Install pre-commit hooks
uv run pre-commit install

# Run the full test suite
make test
```

---

## 📄 License

This project is licensed under the **MIT License** — for USD Graduate Course and KrishAI Technologies production use.

```
MIT License

Copyright (c) 2026 KrishAI Technologies

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

## 🙏 Acknowledgments

- **Stanford NLP** for DSPy
- **Microsoft Research** for Guidance
- **.txt (dottxt-ai)** for Outlines
- **Instructor AI** for Instructor
- **Braintrust** for Braintrust
- **Promptfoo** for Promptfoo

---

## 📬 Contact

- 🌐 **Website:** [krishai.com](https://krishai.com)
- 🐦 **Twitter/X:** [@krishai](https://twitter.com/krishai)
- 💼 **LinkedIn:** [KrishAI Technologies](https://linkedin.com/company/krishai)
- 📧 **Email:** hello@krishai.com

---

<p align="center">
  <b>Built with ❤️ for the AI engineering community</b>
</p>

<p align="center">
  <a href="#-llm-libraries--deep-feature-implementation">⬆️ Back to Top</a>
</p>
