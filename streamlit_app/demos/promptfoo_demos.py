"""Demo functions for the Promptfoo library."""

from typing import Any


def manual_assertion(output: str, expected: str) -> dict[str, Any]:
    """Simulate a manual Python assertion on LLM output."""
    passed = expected.lower() in output.lower()
    return {"passed": passed, "type": "manual_contains", "expected": expected}


def promptfoo_contains_assertion(expected: str) -> dict[str, Any]:
    """Return a Promptfoo-style 'contains' assertion config."""
    return {"type": "contains", "value": expected}


def promptfoo_llm_rubric_assertion(criteria: str) -> dict[str, Any]:
    """Return a Promptfoo LLM-rubric assertion config."""
    return {"type": "llm-rubric", "value": criteria}


def manual_rag_faithfulness(answer: str, context: str) -> dict[str, Any]:
    """Manual check that answer is grounded in context."""
    import re

    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"\b\w+\b", text.lower()))

    words = _tokens(answer)
    context_words = _tokens(context)
    overlap = words & context_words
    score = len(overlap) / len(words) if words else 1.0
    return {"passed": score >= 0.5, "score": score, "type": "manual_faithfulness"}


def promptfoo_rag_assertions() -> list[dict[str, Any]]:
    """Return Promptfoo RAG-specific assertions."""
    return [
        {"type": "faithfulness", "threshold": 0.7},
        {"type": "context-recall", "threshold": 0.7},
        {"type": "context-precision", "threshold": 0.7},
    ]


def sample_eval_config() -> str:
    """Return a sample Promptfoo YAML config snippet."""
    return """prompts:
  - "Answer the question concisely.\\n\\nQuestion: {{question}}\\nAnswer:"
providers:
  - openai:gpt-4o-mini
tests:
  - vars:
      question: "What is the capital of France?"
    assert:
      - type: contains
        value: "Paris"
""".strip()
