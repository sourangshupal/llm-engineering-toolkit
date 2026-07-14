"""Instructor library demo page."""

import streamlit as st

from streamlit_app.components.cost_badge import show_cost_estimate
from streamlit_app.components.demo_layout import render_demo
from streamlit_app.demos.instructor_demos import (
    manual_invoice_extraction,
    run_instructor_extraction,
    validate_invoice_math,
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

overview, core_extraction, validators_tab, streaming_tab = st.tabs(
    ["Overview", "Core Extraction", "Validators", "Streaming"]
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

with validators_tab:
    show_cost_estimate(model, calls=5, tokens_per_call=3)

    items = [
        {"quantity": 2, "unit_price": 50.0},
        {"quantity": 1, "unit_price": 25.0},
    ]
    subtotal = st.number_input("Subtotal", value=125.0, key="inv_subtotal")
    tax_rate = st.number_input("Tax rate", value=0.1, key="inv_tax")
    total = st.number_input("Total", value=137.5, key="inv_total")

    def manual_validate(items, subtotal, tax_rate, total):
        expected_subtotal = sum(i["quantity"] * i["unit_price"] for i in items)
        expected_total = expected_subtotal * (1 + tax_rate)
        ok = abs(subtotal - expected_subtotal) < 0.01 and abs(total - expected_total) < 0.01
        return "✅ Math checks out" if ok else "❌ Math does not match"

    def instructor_validate(items, subtotal, tax_rate, total):
        ok = validate_invoice_math(items, subtotal, tax_rate, total)
        return "✅ Math checks out" if ok else "❌ Math does not match"

    if st.button("Run validator demo", key="instructor_validator_btn"):
        render_demo(
            title="Invoice Math Validation",
            concept="Validate that invoice line-item math is internally consistent.",
            without_fn=manual_validate,
            with_fn=instructor_validate,
            inputs={"items": items, "subtotal": subtotal, "tax_rate": tax_rate, "total": total},
            benefits=[
                "Validation logic is reusable and testable.",
                "Instructor can retry with field-level validators automatically.",
                "No custom error-handling loops in the application code.",
            ],
        )

with streaming_tab:
    show_cost_estimate(model, calls=4, tokens_per_call=2)
    st.markdown(
        """
        **Concept:** `instructor.create_partial()` streams partial Pydantic objects as they are generated,
        which is ideal for responsive UIs.

        *This demo requires a live OpenAI connection and is best experienced inside a running notebook.*
        """
    )
    st.info(
        "Streaming output is shown in the Instructor notebook: `notebooks/01_instructor/03_streaming.ipynb`."
    )
