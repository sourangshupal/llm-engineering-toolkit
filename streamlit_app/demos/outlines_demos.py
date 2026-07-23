"""Demo functions for the Outlines library."""

import json
import re
from typing import Any, cast


def manual_json_extraction(text: str) -> dict[str, Any]:
    """Naive manual JSON extraction by prompting + parsing."""
    # Simulate a raw LLM response that might be malformed.
    raw = '{"name": "Alice", "age": 30, "city": "NYC"}'
    try:
        return cast(dict[str, Any], json.loads(raw))
    except json.JSONDecodeError:
        return {"error": "Invalid JSON", "raw": raw}


def outlines_json_schema() -> str:
    """Return the Pydantic schema used for Outlines JSON generation."""
    return """
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(..., min_length=1)
    age: int = Field(..., ge=0, le=150)
    city: str
""".strip()


def manual_regex_extraction(text: str, pattern: str) -> list[str]:
    """Manual regex extraction without token-level guarantees."""
    try:
        return re.findall(pattern, text)
    except re.error as exc:
        return [f"Regex error: {exc}"]


def outlines_regex_pattern() -> str:
    """Return a sample regex pattern for Outlines."""
    return r"\+\d{1,3}-\d{5}-\d{5}"


def manual_sql_generation(prompt: str) -> str:
    """Simulate raw LLM SQL generation that may be invalid."""
    return "SELECT * FROM users WHERE name = 'Alice'"


def simple_sql_grammar() -> str:
    """Return a simple SQL grammar in Lark format."""
    return r"""
start: "SELECT " columns " FROM " table_name

columns: "*" | column (", " column)*
column: /[a-z_]+/
table_name: /[a-z_]+/
""".strip()


def validate_simple_sql(sql: str) -> bool:
    """Basic SQL validation for the demo grammar."""
    sql = sql.strip().upper()
    return sql.startswith("SELECT") and " FROM " in sql


def run_outlines_json_extraction(model_name: str, api_key: str, text: str) -> dict[str, Any]:
    """Run a live Outlines JSON-schema-constrained generation via the OpenAI backend."""
    import outlines
    from openai import OpenAI
    from pydantic import BaseModel, Field

    class Person(BaseModel):
        name: str = Field(..., min_length=1)
        age: int = Field(..., ge=0, le=150)
        city: str

    model = outlines.from_openai(OpenAI(api_key=api_key), model_name)
    result = model(text, Person)
    return cast(dict[str, Any], Person.model_validate_json(result).model_dump())
