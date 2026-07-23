"""Braintrust library demo page."""

import streamlit as st

from streamlit_app.components.cost_badge import show_cost_estimate
from streamlit_app.components.demo_layout import render_demo
from streamlit_app.demos.braintrust_demos import (
    braintrust_ab_metrics,
    braintrust_experiment_structure,
    braintrust_trace_spans,
    manual_ab_comparison,
    manual_agent_trace,
    manual_experiment_record,
)
from streamlit_app.utils.state import get_configured_model, init_session_state

st.set_page_config(page_title="Braintrust — LLM Libraries", page_icon="📊", layout="wide")

state = init_session_state(st.session_state)
model = get_configured_model(state)

st.title("📊 Braintrust — Evaluation & Observability")
st.markdown(
    """
    [Braintrust](https://braintrust.dev) provides end-to-end LLM evaluation, dataset management,
    LLM-as-judge scoring, and production tracing.
    """
)

overview, experiment_tab, ab_tab, tracing_tab = st.tabs(
    ["Overview", "Experiments", "A/B Testing", "Agent Tracing"]
)

with overview:
    st.markdown(
        """
        ### Why Braintrust?

        - Track experiments with git metadata and reproducible configs.
        - AutoEvals library: Factuality, Hallucination, Toxicity, Battle.
        - Custom code and LLM-based scorers.
        - Full-stack tracing with `@traced` and `start_span`.
        - CI/CD integration and statistical calibration of judges.
        """
    )

with experiment_tab:
    show_cost_estimate(model, calls=10, tokens_per_call=2)

    output = st.text_area("Model output", value="Paris", height=80, key="braintrust_output")
    expected = st.text_area("Expected", value="Paris", height=80, key="braintrust_expected")

    if st.button("Run experiment demo", key="braintrust_exp_btn"):
        render_demo(
            title="Tracked Experiments",
            concept="Log every run to a versioned experiment instead of scattered notebook cells.",
            without_fn=manual_experiment_record,
            with_fn=lambda output, expected: braintrust_experiment_structure(),
            inputs={"output": output, "expected": expected},
            benefits=[
                "Compare results across model versions and prompts.",
                "Git-linked reproducibility.",
                "Built-in statistical summaries.",
            ],
            without_code="# Without Braintrust\nresults.append({'output': output, 'score': score})",
            with_code="""# With Braintrust\nfrom braintrust import Eval\n\nEval('my-project', data=dataset, task=task, scores=[factuality])""",
        )

with ab_tab:
    show_cost_estimate(model, calls=20, tokens_per_call=2)

    a_score = st.slider("Prompt A score", 0.0, 1.0, 0.82, key="braintrust_a")
    b_score = st.slider("Prompt B score", 0.0, 1.0, 0.89, key="braintrust_b")

    if st.button("Run A/B demo", key="braintrust_ab_btn"):
        render_demo(
            title="Prompt A/B Testing",
            concept="Compare two prompts with statistical rigor instead of guessing.",
            without_fn=manual_ab_comparison,
            with_fn=lambda a_score, b_score: braintrust_ab_metrics(),
            inputs={"a_score": a_score, "b_score": b_score},
            benefits=[
                "Statistical significance (p-value) is computed automatically.",
                "Track mean scores and sample sizes per variant.",
                "Avoid declaring winners on noisy small samples.",
            ],
            without_code="# Without Braintrust\nif a_score > b_score: print('A wins')",
            with_code="""# With Braintrust\nexperiment = Eval('my-project', experiment='prompt-b')\n# Braintrust reports p-value and confidence intervals automatically.""",
        )

with tracing_tab:
    show_cost_estimate(model, calls=8, tokens_per_call=2)

    steps = st.text_area(
        "Agent steps (one per line)",
        value="retrieve\ngenerate\nverify",
        height=100,
        key="braintrust_steps",
    )

    if st.button("Run tracing demo", key="braintrust_trace_btn"):
        render_demo(
            title="Agent Tracing",
            concept="Replace black-box agents with fully observable multi-span traces.",
            without_fn=manual_agent_trace,
            with_fn=lambda steps: braintrust_trace_spans(),
            inputs={"steps": steps.splitlines()},
            benefits=[
                "See inputs/outputs for every step.",
                "Identify latency and failure points quickly.",
                "Link traces to experiments for regression analysis.",
            ],
            without_code="# Without Braintrust\nresult = agent.run(query)  # opaque",
            with_code="""# With Braintrust\n@traced\ndef retrieve(query): ...\n@traced\ndef generate(context, query): ...""",
        )
