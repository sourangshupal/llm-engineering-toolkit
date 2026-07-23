"""Instructor library demo page."""

import streamlit as st

from streamlit_app.components.cost_badge import show_cost_estimate
from streamlit_app.components.demo_layout import render_demo
from streamlit_app.demos.instructor_demos import (
    manual_classify_ticket,
    manual_invoice_extraction,
    manual_nested_extraction,
    run_instructor_classify,
    run_instructor_extraction,
    run_instructor_nested_extraction,
    run_instructor_streaming_extraction,
    run_instructor_validated_total,
)
from streamlit_app.utils.state import get_configured_model, init_session_state
from streamlit_app.utils.validators import validate_required_key

st.set_page_config(page_title="Instructor — LLM Libraries", page_icon="🎯", layout="wide")

state = init_session_state(st.session_state)
model = get_configured_model(state)

st.title("🎯 Instructor — Typed LLM Outputs")
st.markdown(
    """
    [Instructor](https://github.com/instructor-ai/instructor) patches your existing LLM client
    so you get **validated Pydantic objects** back instead of raw text.
    """
)

overview, core_extraction, classify_tab, nested_tab, validators_tab, streaming_tab = st.tabs(
    ["Overview", "Core Extraction", "Classification", "Nested Schema", "Validators", "Streaming"]
)

with overview:
    st.markdown(
        """
        ### Why Instructor?

        - One-line client patching (`instructor.from_openai`).
        - Automatic validation + retries with error feedback.
        - Works with OpenAI, Anthropic, Ollama, and 15+ providers.
        - Perfect for extraction, classification, and structured generation tasks.
        """
    )

with core_extraction:
    show_cost_estimate(model, calls=3, tokens_per_call=2)

    sample_text = st.text_area(
        "Invoice text",
        value="Invoice #2024001 for Jane Smith. Item 1 x10 @ $216.74. Tax: 5%. Total: $2275.77. Status: paid.",
        height=120,
    )

    def instructor_extraction_demo(text: str):
        if state.get("use_ollama"):
            st.warning(
                "Instructor extraction via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_invoice_extraction(text)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None

        import instructor
        from openai import OpenAI

        client = instructor.from_openai(OpenAI(api_key=state["openai_api_key"]))
        return run_instructor_extraction(client, text)

    if st.button("Run extraction demo", key="instructor_core_btn"):
        render_demo(
            title="Structured Invoice Extraction",
            concept="Extract structured invoice fields from free-form text.",
            without_fn=manual_invoice_extraction,
            with_fn=instructor_extraction_demo,
            inputs={"text": sample_text},
            benefits=[
                "No brittle regex or string parsing.",
                "Output is a validated Pydantic object.",
                "Missing or malformed fields raise clear errors.",
            ],
            without_code="# Manual extraction\nimport re\namounts = re.findall(r'\\$\\d+\\.\\d+', text)\nstatus = 'paid' if 'paid' in text.lower() else 'pending'",
            with_code="# With Instructor\nimport instructor\nfrom openai import OpenAI\nclient = instructor.from_openai(OpenAI())\ninvoice = client.messages.create(\n    model='gpt-4o-mini',\n    response_model=Invoice,\n    messages=[...]\n)",
        )

with classify_tab:
    show_cost_estimate(model, calls=3, tokens_per_call=2)

    ticket_text = st.text_area(
        "Support ticket",
        value="URGENT: I was charged twice on my last invoice, please refund immediately.",
        height=100,
        key="instructor_ticket_text",
    )

    def instructor_classify_demo(text: str):
        if state.get("use_ollama"):
            st.warning(
                "Instructor classification via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_classify_ticket(text)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None

        import instructor
        from openai import OpenAI

        client = instructor.from_openai(OpenAI(api_key=state["openai_api_key"]))
        return run_instructor_classify(client, text)

    if st.button("Run classification demo", key="instructor_classify_btn"):
        render_demo(
            title="Support Ticket Triage",
            concept="Classify free-form text into a fixed category/priority set.",
            without_fn=manual_classify_ticket,
            with_fn=instructor_classify_demo,
            inputs={"text": ticket_text},
            benefits=[
                "Category and priority are guaranteed to be from the allowed set.",
                "No downstream `if category not in [...]` guard needed.",
                "Same pattern extends to routing, tagging, and moderation.",
            ],
            without_code="# Without Instructor\nfor cat, words in category_words.items():\n    if any(w in text.lower() for w in words):\n        category = cat",
            with_code="# With Instructor\nclass TicketClassification(BaseModel):\n    category: Literal['billing', 'technical', 'account', 'other']\n    priority: Literal['low', 'medium', 'high']\n\nresult = client.messages.create(response_model=TicketClassification, ...)",
        )

with nested_tab:
    show_cost_estimate(model, calls=4, tokens_per_call=3)

    order_text = st.text_area(
        "Order description",
        value=(
            "Order for Jane Smith, ship to 12 Baker Street, London, postal code NW1 6XE. "
            "Items: 2 x Wireless Mouse, 1 x USB-C Hub."
        ),
        height=100,
        key="instructor_order_text",
    )

    def instructor_nested_demo(text: str):
        if state.get("use_ollama"):
            st.warning(
                "Instructor nested extraction via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_nested_extraction(text)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None

        import instructor
        from openai import OpenAI

        client = instructor.from_openai(OpenAI(api_key=state["openai_api_key"]))
        return run_instructor_nested_extraction(client, text)

    if st.button("Run nested extraction demo", key="instructor_nested_btn"):
        render_demo(
            title="Nested Order Extraction",
            concept="Extract an object containing a nested address and a list of line items.",
            without_fn=manual_nested_extraction,
            with_fn=instructor_nested_demo,
            inputs={"text": order_text},
            benefits=[
                "Nested models (Address, list[LineItem]) validate recursively.",
                "Regex has no concept of structure — it just grabs nearby text.",
                "Instructor retries automatically if a nested field is missing.",
            ],
            without_code="# Without Instructor\nname = re.search(r'for (...)', text)\nitems = re.findall(r'(\\d+) x ([\\w ]+)', text)  # flat, no real nesting",
            with_code="# With Instructor\nclass Order(BaseModel):\n    customer_name: str\n    shipping_address: Address\n    items: list[LineItem]\n\norder = client.messages.create(response_model=Order, ...)",
        )

with validators_tab:
    show_cost_estimate(model, calls=5, tokens_per_call=3)

    items = [
        {"quantity": 2, "unit_price": 50.0},
        {"quantity": 1, "unit_price": 25.0},
    ]
    subtotal = st.number_input("Subtotal", value=125.0, key="inv_subtotal")
    tax_rate = st.number_input("Tax rate", value=0.1, key="inv_tax")
    total = st.number_input("Total", value=137.5, key="inv_total")

    st.caption(
        "This tab asks the model to compute the total from subtotal + tax rate — it doesn't "
        "know the correct answer in advance, so it can genuinely get it wrong the first try."
    )

    def manual_validate(items, subtotal, tax_rate, total):
        expected_subtotal = sum(i["quantity"] * i["unit_price"] for i in items)
        expected_total = expected_subtotal * (1 + tax_rate)
        ok = abs(subtotal - expected_subtotal) < 0.01 and abs(total - expected_total) < 0.01
        return {
            "check": "✅ Math checks out" if ok else "❌ Math does not match",
            "recovery": "None — a failed check is a dead end. The caller has to handle it manually.",
        }

    def instructor_validate_demo(items, subtotal, tax_rate, total):
        if state.get("use_ollama"):
            st.warning(
                "Instructor validated retry via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_validate(items, subtotal, tax_rate, total)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None

        import instructor
        from openai import OpenAI

        client = instructor.from_openai(OpenAI(api_key=state["openai_api_key"]))
        return run_instructor_validated_total(client, subtotal, tax_rate)

    if st.button("Run validator demo", key="instructor_validator_btn"):
        render_demo(
            title="Invoice Math Validation",
            concept=(
                "A `@field_validator` on the Pydantic model rejects a wrong total and Instructor "
                "automatically re-asks the model with the error message until it self-corrects."
            ),
            without_fn=manual_validate,
            with_fn=instructor_validate_demo,
            inputs={"items": items, "subtotal": subtotal, "tax_rate": tax_rate, "total": total},
            benefits=[
                "A plain `assert`/`if` check is a dead end when it fails — no automatic recovery.",
                "Instructor feeds the validator's error back to the model and retries automatically.",
                "The model self-corrects until the constraint passes or retries are exhausted.",
            ],
            without_code=(
                "# Without Instructor\n"
                "if abs(total - subtotal * (1 + tax_rate)) > 0.01:\n"
                "    raise ValueError('bad total')  # caller must catch and retry by hand"
            ),
            with_code=(
                "# With Instructor\n"
                "class ValidatedTotal(BaseModel):\n"
                "    total: float\n\n"
                "    @field_validator('total')\n"
                "    @classmethod\n"
                "    def check_total(cls, v):\n"
                "        if abs(v - expected) > 0.01:\n"
                "            raise ValueError(f'total must equal {expected}')\n"
                "        return v\n\n"
                "result = client.messages.create(\n"
                "    response_model=ValidatedTotal, max_retries=3, ...\n"
                ")  # Instructor retries automatically on ValueError"
            ),
        )

with streaming_tab:
    show_cost_estimate(model, calls=4, tokens_per_call=2)
    st.markdown(
        """
        **Concept:** `client.messages.create_partial()` streams partial Pydantic objects as
        they are generated — each chunk fills in more fields, ideal for responsive UIs.
        """
    )

    stream_text = st.text_area(
        "Invoice text",
        value="Invoice #2024001 for Jane Smith. Item 1 x10 @ $216.74. Tax: 5%. Total: $2275.77. Status: paid.",
        height=100,
        key="instructor_stream_text",
    )

    if st.button("Run streaming demo", key="instructor_stream_btn"):
        if state.get("use_ollama"):
            st.warning("Streaming via Ollama is not configured in this demo. Enable an OpenAI key instead.")
        elif not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
        else:
            import instructor
            from openai import OpenAI

            client = instructor.from_openai(OpenAI(api_key=state["openai_api_key"]))
            placeholder = st.empty()
            try:
                for partial in run_instructor_streaming_extraction(client, stream_text):
                    placeholder.json(partial)
            except Exception as exc:
                st.error(f"Streaming failed: {exc}")

    st.caption(
        "Each render above overwrites the same placeholder as new fields arrive — "
        "watch `items`, `subtotal`, and `total_amount` fill in progressively."
    )
