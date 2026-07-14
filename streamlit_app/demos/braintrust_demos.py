"""Demo functions for the Braintrust library."""

from typing import Any


def manual_experiment_record(output: str, expected: str) -> dict[str, Any]:
    """Simulate a manual experiment record stored ad-hoc."""
    return {
        "output": output,
        "expected": expected,
        "score": 1.0 if expected.lower() in output.lower() else 0.0,
        "logged_to": "notebook cell only",
    }


def braintrust_experiment_structure() -> dict[str, Any]:
    """Return the structure of a Braintrust experiment."""
    return {
        "project": "llm-libraries-demo",
        "experiment": "instructor-extraction-v1",
        "dataset": "invoices.jsonl",
        "scorers": ["Factuality", "Custom code scorer"],
    }


def manual_ab_comparison(a_score: float, b_score: float) -> str:
    """Manual A/B comparison without statistics."""
    if a_score > b_score:
        return f"Prompt A wins ({a_score:.2f} > {b_score:.2f})"
    if b_score > a_score:
        return f"Prompt B wins ({b_score:.2f} > {a_score:.2f})"
    return "Tie"


def braintrust_ab_metrics() -> dict[str, Any]:
    """Return A/B metrics structure."""
    return {
        "prompt_a": {"mean_score": 0.82, "n": 100},
        "prompt_b": {"mean_score": 0.89, "n": 100},
        "p_value": 0.03,
        "winner": "prompt_b",
    }


def manual_agent_trace(steps: list[str]) -> dict[str, Any]:
    """Manual representation of agent steps."""
    return {"steps": steps, "observable": False}


def braintrust_trace_spans() -> list[dict[str, Any]]:
    """Return sample Braintrust trace spans."""
    return [
        {"name": "retrieve", "input": "user query", "output": "context chunks"},
        {"name": "generate", "input": "context + query", "output": "draft answer"},
        {"name": "verify", "input": "draft answer", "output": "final answer"},
    ]
