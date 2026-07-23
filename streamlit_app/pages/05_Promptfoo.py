"""Promptfoo library demo page."""

import streamlit as st

from streamlit_app.components.cost_badge import show_cost_estimate
from streamlit_app.components.demo_layout import render_demo
from streamlit_app.demos.promptfoo_demos import (
    manual_assertion,
    manual_rag_faithfulness,
    promptfoo_contains_assertion,
    promptfoo_rag_assertions,
    sample_eval_config,
)
from streamlit_app.utils.state import get_configured_model, init_session_state

st.set_page_config(page_title="Promptfoo — LLM Libraries", page_icon="🧪", layout="wide")

state = init_session_state(st.session_state)
model = get_configured_model(state)

st.title("🧪 Promptfoo — Unit Tests for LLMs")
st.markdown(
    """
    [Promptfoo](https://github.com/promptfoo/promptfoo) brings software-style unit testing to LLM prompts,
    RAG pipelines, and agents with YAML-configured assertions.
    """
)

overview, eval_tab, rag_tab, redteam_tab = st.tabs(
    ["Overview", "Eval Suite", "RAG Testing", "Red Team"]
)

with overview:
    st.markdown(
        """
        ### Why Promptfoo?

        - YAML-based test suites that live in version control.
        - 20+ assertion types: equality, regex, JSON, latency, cost, LLM-rubric.
        - RAG-specific assertions: faithfulness, context-recall, context-precision.
        - Red team scanning with 50+ vulnerability plugins.
        - CI/CD native (GitHub Actions, GitLab, Jenkins).
        """
    )

with eval_tab:
    show_cost_estimate(model, calls=10, tokens_per_call=1)

    output = st.text_area(
        "LLM output",
        value="Paris is the capital of France.",
        height=80,
        key="promptfoo_output",
    )
    expected = st.text_input("Expected substring", value="Paris", key="promptfoo_expected")

    if st.button("Run assertion demo", key="promptfoo_eval_btn"):
        render_demo(
            title="First Eval Suite",
            concept="Replace ad-hoc assertions with a reusable, declarative test config.",
            without_fn=manual_assertion,
            with_fn=lambda output, expected: promptfoo_contains_assertion(expected),
            inputs={"output": output, "expected": expected},
            benefits=[
                "Tests are version-controlled and reproducible.",
                "Easy to add new providers and prompts.",
                "LLM-as-judge rubrics provide nuanced scoring.",
            ],
            without_code="# Without Promptfoo\nassert 'Paris' in output.lower()",
            with_code=sample_eval_config(),
        )

with rag_tab:
    show_cost_estimate(model, calls=15, tokens_per_call=2)

    answer = st.text_area(
        "Generated answer",
        value="The return policy allows items to be returned within 30 days.",
        height=80,
        key="promptfoo_answer",
    )
    context = st.text_area(
        "Retrieved context",
        value="Our return policy allows items to be returned within 30 days with original receipt.",
        height=80,
        key="promptfoo_context",
    )

    if st.button("Run RAG test demo", key="promptfoo_rag_btn"):
        render_demo(
            title="RAG Pipeline Testing",
            concept="Verify that answers are grounded in retrieved context.",
            without_fn=manual_rag_faithfulness,
            with_fn=lambda answer, context: promptfoo_rag_assertions(),
            inputs={"answer": answer, "context": context},
            benefits=[
                "Faithfulness catches hallucinated answers.",
                "Context-recall and precision measure retriever quality.",
                "Run the same suite across multiple providers.",
            ],
            without_code="# Without Promptfoo\noverlap = set(answer.split()) & set(context.split())",
            with_code="""# promptfooconfig.yaml
assert:
  - type: faithfulness
    threshold: 0.7
  - type: context-recall
    threshold: 0.7
  - type: context-precision
    threshold: 0.7""",
        )

with redteam_tab:
    show_cost_estimate(model, calls=25, tokens_per_call=2)
    st.markdown(
        """
        **Concept:** `promptfoo redteam run` automatically probes the application for
        jailbreaks, prompt injection, PII leakage, and other vulnerabilities.
        """
    )
    st.code("promptfoo redteam run", language="bash")
    st.info(
        "Red team scans are best run from the terminal using `make redteam`. "
        "See `configs/promptfooconfig.yaml` for a starting point."
    )
    st.markdown("**With Promptfoo:** 50+ built-in plugins, automated reporting, CI gates.")
    st.markdown(
        "**Without Promptfoo:** Manual adversarial prompt crafting, no systematic coverage."
    )
