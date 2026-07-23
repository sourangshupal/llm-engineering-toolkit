"""Demo functions for the Guidance library."""

import re
from typing import cast


def manual_classification(text: str, labels: list[str]) -> str:
    """Simulate manual classification by keyword matching."""
    lowered = text.lower()
    if any(word in lowered for word in ["love", "amazing", "best", "fantastic"]):
        return "positive"
    if any(word in lowered for word in ["terrible", "waste", "poor", "horrible"]):
        return "negative"
    return "neutral"


def guidance_select_labels() -> list[str]:
    """Return labels used in the Guidance select demo."""
    return ["positive", "negative", "neutral"]


def manual_json_generation(prompt: str) -> str:
    """Simulate raw LLM JSON generation."""
    return '{"priority": "high", "category": "billing"}'


def guidance_json_schema() -> str:
    """Return the JSON schema used in the Guidance demo."""
    return """
class SupportTicket(BaseModel):
    customer_name: str
    priority: Literal["low", "medium", "high", "critical"]
    category: Literal["billing", "technical", "shipping", "other"]
    summary: str = Field(max_length=200)
    escalate_to_human: bool
""".strip()


def manual_sql_with_validation(prompt: str) -> str:
    """Simulate raw SQL generation followed by validation."""
    sql = "SELECT * FROM orders WHERE status = 'shipped'"
    if re.match(r"^SELECT\s+.*\s+FROM\s+\w+", sql, re.IGNORECASE):
        return sql
    return "INVALID SQL"


def guidance_sql_grammar() -> str:
    """Return a simple SQL grammar for Guidance."""
    return r"""
start: "SELECT " columns " FROM " table_name

columns: "*" | column (", " column)*
column: /[a-z_]+/
table_name: /[a-z_]+/
""".strip()


def run_guidance_select(model_name: str, api_key: str, text: str, labels: list[str]) -> str:
    """Run a live Guidance select() call, forcing the model to pick one label."""
    import guidance
    from guidance import select

    lm = guidance.models.OpenAI(model_name, api_key=api_key, echo=False)
    lm += (
        f"Classify the sentiment of this review as one of {labels}.\n"
        f"Review: {text}\nSentiment: "
    )
    lm += select(labels, name="sentiment")
    return cast(str, lm["sentiment"])


def run_guidance_json(model_name: str, api_key: str, prompt: str) -> str:
    """Run a live Guidance JSON-schema-constrained generation."""
    from typing import Literal

    import guidance
    from guidance import json as guidance_json
    from pydantic import BaseModel, Field

    class SupportTicket(BaseModel):
        priority: Literal["low", "medium", "high", "critical"]
        category: Literal["billing", "technical", "shipping", "other"]
        escalate_to_human: bool

    lm = guidance.models.OpenAI(model_name, api_key=api_key, echo=False)
    lm += f"{prompt}\n"
    lm += guidance_json(name="ticket", schema=SupportTicket)
    return cast(str, lm["ticket"])
