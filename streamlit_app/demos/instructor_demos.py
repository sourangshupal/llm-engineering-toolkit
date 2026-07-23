"""Demo functions for the Instructor library."""

import re
from collections.abc import Iterator
from typing import Any, cast


def format_extraction_prompt(text: str) -> str:
    """Return the extraction prompt used with Instructor."""
    return (
        "Extract the invoice details from the following text as a JSON object "
        "with fields: invoice_number, customer_name, items, subtotal, tax_rate, "
        "total_amount, payment_status.\n\n"
        f"Text: {text}"
    )


def manual_invoice_extraction(text: str) -> dict[str, Any]:
    """Naive manual extraction using regex and keyword matching."""
    amounts = re.findall(r"\$(\d+(?:\.\d{2})?)", text)
    status = "pending"
    for candidate in ["paid", "overdue", "pending"]:
        if candidate in text.lower():
            status = candidate
            break
    return {
        "customer_name": None,
        "total_amount": f"${amounts[-1]}" if amounts else None,
        "payment_status": status,
    }


def validate_invoice_math(
    items: list[dict[str, Any]], subtotal: float, tax_rate: float, total: float
) -> bool:
    """Check that invoice line-item math is internally consistent."""
    expected_subtotal = sum(
        cast(int, item.get("quantity", 0)) * cast(float, item.get("unit_price", 0.0))
        for item in items
    )
    expected_total = expected_subtotal * (1 + tax_rate)
    return abs(subtotal - expected_subtotal) < 0.01 and abs(total - expected_total) < 0.01


_CATEGORY_WORDS = {
    "billing": ["invoice", "charge", "refund", "payment", "billing"],
    "technical": ["bug", "error", "crash", "broken", "not working"],
    "account": ["password", "login", "account", "locked"],
}


def manual_classify_ticket(text: str) -> dict[str, str]:
    """Naive keyword-based ticket triage — no guaranteed category/priority set."""
    lower = text.lower()
    category = "other"
    for cat, words in _CATEGORY_WORDS.items():
        if any(w in lower for w in words):
            category = cat
            break
    priority = "high" if any(w in lower for w in ["urgent", "asap", "immediately"]) else "low"
    return {"category": category, "priority": priority}


def run_instructor_classify(client, text: str) -> dict[str, Any] | None:
    """Classify a support ticket into a fixed category/priority set via Instructor."""
    from typing import Literal

    from pydantic import BaseModel

    class TicketClassification(BaseModel):
        category: Literal["billing", "technical", "account", "other"]
        priority: Literal["low", "medium", "high"]

    try:
        return cast(
            dict[str, Any] | None,
            client.messages.create(
                model="gpt-4o-mini",
                response_model=TicketClassification,
                messages=[
                    {
                        "role": "user",
                        "content": f"Classify this support ticket:\n\n{text}",
                    }
                ],
            ).model_dump(),
        )
    except Exception:
        return None


def manual_nested_extraction(text: str) -> dict[str, Any]:
    """Regex-only best-effort at a nested order structure — visibly weak."""
    name_match = re.search(r"for\s+([A-Z][a-z]+\s[A-Z][a-z]+)", text)
    city_match = re.search(r"(?:to|in)\s+([A-Z][a-z]+)(?:,|\.|$)", text)
    item_matches = re.findall(r"(\d+)\s*x\s*([A-Za-z ]+?)(?:,|\.|$)", text)
    return {
        "customer_name": name_match.group(1) if name_match else None,
        "shipping_address": {"city": city_match.group(1) if city_match else None},
        "items": [{"quantity": int(q), "description": d.strip()} for q, d in item_matches],
    }


def run_instructor_nested_extraction(client, text: str) -> dict[str, Any] | None:
    """Extract a nested order (address + line items) via Instructor."""
    from pydantic import BaseModel

    class Address(BaseModel):
        street: str
        city: str
        postal_code: str

    class LineItem(BaseModel):
        description: str
        quantity: int

    class Order(BaseModel):
        customer_name: str
        shipping_address: Address
        items: list[LineItem]

    try:
        return cast(
            dict[str, Any] | None,
            client.messages.create(
                model="gpt-4o-mini",
                response_model=Order,
                messages=[
                    {
                        "role": "user",
                        "content": f"Extract the order details as structured data:\n\n{text}",
                    }
                ],
            ).model_dump(),
        )
    except Exception:
        return None


def run_instructor_validated_total(client, subtotal: float, tax_rate: float) -> dict[str, Any]:
    """Ask the model for an invoice total, with a Pydantic validator enforcing the math.

    Instructor automatically retries the LLM call, feeding the validator's error
    message back to the model, until the returned total satisfies the constraint
    (or retries are exhausted) — that automatic retry loop is what a plain
    Python assert cannot do on its own.
    """
    from pydantic import BaseModel, field_validator

    expected = subtotal * (1 + tax_rate)

    class ValidatedTotal(BaseModel):
        total: float

        @field_validator("total")
        @classmethod
        def check_total(cls, v: float) -> float:
            if abs(v - expected) > 0.01:
                raise ValueError(
                    f"total must equal subtotal * (1 + tax_rate) = {expected:.2f}, got {v}"
                )
            return v

    try:
        result = client.messages.create(
            model="gpt-4o-mini",
            response_model=ValidatedTotal,
            max_retries=3,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Subtotal is {subtotal} and tax rate is {tax_rate}. "
                        "Give me the invoice total as a single number."
                    ),
                }
            ],
        )
        return {"total": result.total, "note": "Instructor retried automatically until the validator passed."}
    except Exception as exc:
        return {"error": str(exc)}


def run_instructor_streaming_extraction(client, text: str) -> Iterator[dict[str, Any]]:
    """Yield progressively-filled invoice objects as Instructor streams the response.

    A generator, not a plain return — the caller re-renders each partial dict as it
    arrives instead of waiting for the full response, using the same Invoice schema
    as the Core Extraction tab.
    """
    from typing import Literal

    from pydantic import BaseModel

    class InvoiceItem(BaseModel):
        description: str
        quantity: int
        unit_price: float
        total: float

    class Invoice(BaseModel):
        invoice_number: str
        customer_name: str
        items: list[InvoiceItem]
        subtotal: float
        tax_rate: float
        total_amount: float
        payment_status: Literal["paid", "pending", "overdue"]

    stream = client.messages.create_partial(
        model="gpt-4o-mini",
        response_model=Invoice,
        messages=[{"role": "user", "content": format_extraction_prompt(text)}],
    )
    for partial in stream:
        # Mid-stream partials have incomplete nested items (e.g. an InvoiceItem
        # missing quantity/unit_price so far) — Pydantic's strict serializer warns
        # on every such chunk. Expected and harmless while streaming; silence it.
        yield cast(dict[str, Any], partial.model_dump(warnings=False))


def run_instructor_extraction(client, text: str) -> dict[str, Any] | None:
    """Run Instructor extraction using the provided patched client.

    This function is kept thin so the UI layer can pass any configured client.
    """
    from typing import Literal

    from pydantic import BaseModel

    class InvoiceItem(BaseModel):
        description: str
        quantity: int
        unit_price: float
        total: float

    class Invoice(BaseModel):
        invoice_number: str
        customer_name: str
        items: list[InvoiceItem]
        subtotal: float
        tax_rate: float
        total_amount: float
        payment_status: Literal["paid", "pending", "overdue"]

    try:
        return cast(
            dict[str, Any] | None,
            client.messages.create(
                model="gpt-4o-mini",
                response_model=Invoice,
                messages=[{"role": "user", "content": format_extraction_prompt(text)}],
            ).model_dump(),
        )
    except Exception:
        return None
