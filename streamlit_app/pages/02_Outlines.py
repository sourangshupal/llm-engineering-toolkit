"""Outlines library demo page."""

import streamlit as st

from streamlit_app.components.cost_badge import show_cost_estimate
from streamlit_app.components.demo_layout import render_demo
from streamlit_app.demos.outlines_demos import (
    manual_json_extraction,
    manual_regex_extraction,
    manual_sentiment_classification,
    manual_sql_generation,
    outlines_choice_schema,
    outlines_json_schema,
    outlines_regex_pattern,
    run_outlines_json_extraction,
    run_outlines_sentiment,
    simple_sql_grammar,
    validate_simple_sql,
)
from streamlit_app.utils.state import get_configured_model, init_session_state
from streamlit_app.utils.validators import validate_required_key

st.set_page_config(page_title="Outlines — LLM Libraries", page_icon="🔒", layout="wide")

state = init_session_state(st.session_state)
model = get_configured_model(state)

st.title("🔒 Outlines — Guaranteed Structured Generation")
st.markdown(
    """
    [Outlines](https://github.com/dottxt-ai/outlines) enforces structure at the **token level**
    using finite-state automata, so the model physically cannot produce invalid output.
    """
)

overview, json_tab, choice_tab, regex_tab, cfg_tab = st.tabs(
    ["Overview", "JSON from Pydantic", "Choice-Constrained", "Regex-Guided", "CFG SQL"]
)

with overview:
    st.markdown(
        """
        ### Why Outlines?

        - Token-level constraints via FSA — not post-hoc validation.
        - Always-valid JSON, regex matches, and grammar-conforming output.
        - Great for high-stakes structured generation (forms, code, SQL).
        """
    )

with json_tab:
    show_cost_estimate(model, calls=5, tokens_per_call=2)

    json_prompt = st.text_input(
        "Prompt", value="Generate a person named Alice, age 30, from NYC.", key="outlines_json_prompt"
    )

    def outlines_json_demo(text: str):
        if state.get("use_ollama"):
            st.warning(
                "Outlines JSON generation via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_json_extraction(text)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_outlines_json_extraction(model, state["openai_api_key"], text)

    if st.button("Run JSON demo", key="outlines_json_btn"):
        render_demo(
            title="JSON from Pydantic",
            concept="Force the model to emit JSON that always matches a Pydantic schema.",
            without_fn=manual_json_extraction,
            with_fn=outlines_json_demo,
            inputs={"text": json_prompt},
            benefits=[
                "No fragile `json.loads` after generation.",
                "Required fields and types are guaranteed.",
                "Malformed outputs are mathematically impossible.",
            ],
            without_code="# Without Outlines\nraw = llm(prompt)\ndata = json.loads(raw)  # may raise JSONDecodeError",
            with_code=outlines_json_schema()
            + "\n\n# With Outlines\nperson = outlines.generate.json(model, schema=Person)(prompt)",
        )

with choice_tab:
    show_cost_estimate(model, calls=3, tokens_per_call=1)

    sentiment_text = st.text_area(
        "Review text",
        value="The battery life is amazing but the screen cracked after one week.",
        height=80,
        key="outlines_sentiment_text",
    )

    def outlines_sentiment_demo(text: str):
        if state.get("use_ollama"):
            st.warning(
                "Outlines choice generation via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_sentiment_classification(text)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_outlines_sentiment(model, state["openai_api_key"], text)

    if st.button("Run choice demo", key="outlines_choice_btn"):
        render_demo(
            title="Choice-Constrained Sentiment",
            concept="Force the model to output exactly one of a fixed set of labels.",
            without_fn=manual_sentiment_classification,
            with_fn=outlines_sentiment_demo,
            inputs={"text": sentiment_text},
            benefits=[
                "Output can never be an unexpected label like 'mixed' or 'unsure'.",
                "No downstream `if label not in allowed_values` guard needed.",
                "Works over the OpenAI API today (JSON-schema based, not logit-level).",
            ],
            without_code="# Without Outlines\nsentiment = keyword_heuristic(text)  # may return 'mixed', 'unsure', ...",
            with_code=outlines_choice_schema()
            + "\n\n# With Outlines\nresult = model(prompt, Sentiment)  # always positive/negative/neutral",
        )

with regex_tab:
    show_cost_estimate(model, calls=4, tokens_per_call=2)
    st.caption(
        "Regex-constrained token sampling needs logit-level access, which the OpenAI API "
        "doesn't expose — this demo stays simulated. Real regex generation works with local "
        "backends (`outlines.from_transformers`, `from_llamacpp`, `from_vllm`)."
    )

    sample_text = st.text_area(
        "Text to search",
        value="Call us at +91-98765-43210 for support.",
        height=80,
        key="outlines_regex_text",
    )
    pattern = st.text_input(
        "Regex pattern", value=outlines_regex_pattern(), key="outlines_regex_pattern"
    )

    def outlines_regex_demo(text: str, pattern: str):
        # Simulated token-level regex guarantee.
        import re

        matches = re.findall(pattern, text)
        return matches if matches else ["No match (Outlines would block invalid tokens)"]

    if st.button("Run regex demo", key="outlines_regex_btn"):
        render_demo(
            title="Regex-Guided Extraction",
            concept="Constrain generation to match a regex pattern at the token level.",
            without_fn=manual_regex_extraction,
            with_fn=outlines_regex_demo,
            inputs={"text": sample_text, "pattern": pattern},
            benefits=[
                "Post-hoc regex can miss partial matches.",
                "Outlines guarantees the entire output matches the regex.",
                "Ideal for IDs, dates, phone numbers.",
            ],
            without_code="# Without Outlines\nmatches = re.findall(pattern, text)",
            with_code='# With Outlines\nresult = outlines.generate.regex(model, pattern=r"\\+\\d{1,3}-\\d{5}-\\d{5}")(prompt)',
        )

with cfg_tab:
    show_cost_estimate(model, calls=5, tokens_per_call=2)
    st.caption(
        "CFG-constrained generation also needs logit-level access unavailable via the OpenAI "
        "API — this demo stays simulated. Real grammar generation works with local backends."
    )

    sql_prompt = st.text_input(
        "SQL prompt", value="Generate a query to list all users.", key="outlines_sql_prompt"
    )

    def outlines_cfg_demo(prompt: str):
        # Simulated grammar-constrained output.
        return "SELECT * FROM users"

    if st.button("Run CFG demo", key="outlines_cfg_btn"):
        render_demo(
            title="CFG-Guided SQL",
            concept="Generate SQL that is guaranteed to conform to a context-free grammar.",
            without_fn=manual_sql_generation,
            with_fn=outlines_cfg_demo,
            inputs={"prompt": sql_prompt},
            benefits=[
                "Raw LLM SQL often has syntax errors.",
                "Grammar enforcement produces always-valid SQL.",
                "No separate parser/validator needed.",
            ],
            without_code="# Without Outlines\nsql = llm(prompt)  # may be invalid SQL",
            with_code=simple_sql_grammar()
            + "\n\n# With Outlines\nsql = outlines.generate.cfg(model, grammar=sql_grammar)(prompt)",
        )

    st.markdown("**Grammar validator (manual check):**")
    test_sql = st.text_input("Test SQL", value="SELECT * FROM users", key="outlines_test_sql")
    if validate_simple_sql(test_sql):
        st.success("✅ Valid simple SELECT")
    else:
        st.error("❌ Does not match simple SELECT grammar")
