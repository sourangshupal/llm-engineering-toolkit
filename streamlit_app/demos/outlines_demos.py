"""Demo functions for the Outlines library."""

import re
from typing import Any, cast


def manual_json_extraction(text: str) -> dict[str, Any]:
    """Naive manual JSON scrape of free-form text — no schema, no guarantees."""
    name_match = re.search(r"named?\s+([A-Z][a-z]+)", text)
    age_match = re.search(r"\bage[d]?\s*[:,]?\s*(\d{1,3})\b|\b(\d{1,3})\s*years?\s*old\b", text)
    city_match = re.search(r"\bfrom\s+([A-Z][a-zA-Z\s]*?)\.?$", text)
    age = None
    if age_match:
        age = int(age_match.group(1) or age_match.group(2))
    return {
        "name": name_match.group(1) if name_match else None,
        "age": age,
        "city": city_match.group(1).strip() if city_match else None,
    }


def outlines_json_schema() -> str:
    """Return the Pydantic schema used for Outlines JSON generation."""
    return """
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(..., min_length=1)
    age: int = Field(..., ge=0, le=150)
    city: str
""".strip()


_POSITIVE_WORDS = {"good", "great", "love", "excellent", "happy", "amazing", "best"}
_NEGATIVE_WORDS = {"bad", "terrible", "hate", "awful", "worst", "poor", "broken"}


def manual_sentiment_classification(text: str) -> str:
    """Naive keyword-count sentiment guess — no guarantee of a valid label."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    pos = len(words & _POSITIVE_WORDS)
    neg = len(words & _NEGATIVE_WORDS)
    if pos == 0 and neg == 0:
        return "unsure"  # not even one of the three allowed labels
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "mixed"  # also not a valid label — this is exactly what Outlines prevents


def outlines_choice_schema() -> str:
    """Return the Pydantic schema used for Outlines choice-constrained generation."""
    return """
from typing import Literal
from pydantic import BaseModel

class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
""".strip()


def run_outlines_sentiment(model_name: str, api_key: str, text: str) -> str:
    """Run a live Outlines choice-constrained generation via the OpenAI backend.

    The output is guaranteed to be exactly one of "positive"/"negative"/"neutral".
    """
    from typing import Literal

    import outlines
    from openai import OpenAI
    from pydantic import BaseModel

    class Sentiment(BaseModel):
        sentiment: Literal["positive", "negative", "neutral"]

    model = outlines.from_openai(OpenAI(api_key=api_key), model_name)
    result = model(f"Classify the sentiment of this text: {text}", Sentiment)
    return cast(str, Sentiment.model_validate_json(result).sentiment)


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
    """Naive keyword-based SQL guess from a free-form prompt — often wrong or malformed."""
    lower = prompt.lower()
    table_match = re.search(r"\b(users?|orders?|products?|customers?|invoices?)\b", lower)
    table = f"{table_match.group(1).rstrip('s')}s" if table_match else "table"
    if "all" in lower or "list" in lower:
        return f"SELECT * FROM {table}"
    name_match = re.search(r"named?\s+([A-Z][a-z]+)", prompt)
    if name_match:
        return f"SELECT * FROM {table} WHERE name = '{name_match.group(1)}'"
    return f"SELECT {table}"  # malformed on purpose — naive guessing breaks here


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
