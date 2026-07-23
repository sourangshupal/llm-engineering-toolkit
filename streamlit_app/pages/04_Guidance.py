"""Guidance library demo page."""

import streamlit as st

from streamlit_app.components.cost_badge import show_cost_estimate
from streamlit_app.components.demo_layout import render_demo
from streamlit_app.demos.guidance_demos import (
    guidance_json_schema,
    guidance_select_labels,
    guidance_sql_grammar,
    manual_classification,
    manual_json_generation,
    manual_sql_with_validation,
    run_guidance_json,
    run_guidance_select,
)
from streamlit_app.utils.state import get_configured_model, init_session_state
from streamlit_app.utils.validators import validate_required_key

st.set_page_config(page_title="Guidance — LLM Libraries", page_icon="🎮", layout="wide")

state = init_session_state(st.session_state)
model = get_configured_model(state)

st.title("🎮 Guidance — Python-Native Control Flow")
st.markdown(
    """
    [Guidance](https://github.com/guidance-ai/guidance) lets you interleave Python logic with LLM generation,
    controlling outputs token-by-token in a single API call.
    """
)

overview, select_tab, json_tab, cfg_tab = st.tabs(
    ["Overview", "select() Classification", "JSON Schema", "CFG SQL"]
)

with overview:
    st.markdown(
        """
        ### Why Guidance?

        - Python-native control flow: conditionals, loops, variable capture.
        - Token-level guarantees for JSON, regex, grammars, and choices.
        - Single API call instead of prompt chaining.
        - Live streaming widget in Jupyter/VS Code notebooks.
        """
    )

with select_tab:
    show_cost_estimate(model, calls=4, tokens_per_call=1)

    review = st.text_area(
        "Review text",
        value="I love this product! It works perfectly.",
        height=80,
        key="guidance_review",
    )

    def guidance_select_demo(text: str, labels: list[str]):
        if state.get("use_ollama"):
            st.warning(
                "Guidance select() via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_classification(text, labels)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_guidance_select(model, state["openai_api_key"], text, labels)

    if st.button("Run select() demo", key="guidance_select_btn"):
        render_demo(
            title="Zero-Hallucination Classification",
            concept="Force the model to pick exactly one option from a predefined list.",
            without_fn=manual_classification,
            with_fn=guidance_select_demo,
            inputs={"text": review, "labels": guidance_select_labels()},
            benefits=[
                "No post-hoc parsing or fuzzy matching.",
                "The model cannot output an invalid label.",
                "Branch Python logic on the selected value immediately.",
            ],
            without_code="# Without Guidance\nlabel = llm(prompt).strip().lower()",
            with_code="# With Guidance\nsentiment = select(['positive','negative','neutral'], name='sentiment')",
        )

with json_tab:
    show_cost_estimate(model, calls=4, tokens_per_call=2)

    ticket_prompt = st.text_input(
        "Prompt", value="Classify the support ticket.", key="guidance_json_prompt"
    )

    def guidance_json_demo(prompt: str):
        if state.get("use_ollama"):
            st.warning(
                "Guidance JSON generation via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_json_generation(prompt)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_guidance_json(model, state["openai_api_key"], prompt)

    if st.button("Run JSON schema demo", key="guidance_json_btn"):
        render_demo(
            title="JSON Schema Enforcement",
            concept="Generate JSON that conforms to a Pydantic model at the token level.",
            without_fn=manual_json_generation,
            with_fn=guidance_json_demo,
            inputs={"prompt": ticket_prompt},
            benefits=[
                "Field constraints (max_length, gt, le) are enforced during generation.",
                "No validation errors after the fact.",
                "Works with local and API models.",
            ],
            without_code="# Without Guidance\nraw = llm(prompt)\ndata = json.loads(raw)",
            with_code=guidance_json_schema()
            + "\n\n# With Guidance\nlm += gen_json(name='ticket', schema=SupportTicket)",
        )

with cfg_tab:
    show_cost_estimate(model, calls=5, tokens_per_call=2)
    st.caption(
        "Lark-grammar constraints need logit-level access unavailable via the OpenAI API — "
        "this demo stays simulated. Real grammar generation works with local backends "
        "(`guidance.models.Transformers`, `LlamaCpp`)."
    )

    sql_prompt = st.text_input(
        "SQL prompt", value="Generate a query to get all users.", key="guidance_sql_prompt"
    )

    def guidance_cfg_demo(prompt: str):
        # Simulated grammar-constrained SQL.
        return "SELECT * FROM users"

    if st.button("Run CFG SQL demo", key="guidance_cfg_btn"):
        render_demo(
            title="CFG-Guided SQL in One Call",
            concept="Use a Lark grammar to generate valid SQL within a single Guidance program.",
            without_fn=manual_sql_with_validation,
            with_fn=guidance_cfg_demo,
            inputs={"prompt": sql_prompt},
            benefits=[
                "No multi-step prompt chaining.",
                "Grammar and Python control flow are interleaved.",
                "Output is guaranteed syntactically valid.",
            ],
            without_code="# Without Guidance\nsql = llm(prompt)\nif not validate(sql): retry...",
            with_code=guidance_sql_grammar()
            + "\n\n# With Guidance\nlm += gen('sql', grammar=sql_grammar)",
        )
