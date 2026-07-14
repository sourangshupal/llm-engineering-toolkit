"""DSPy library demo page."""

import streamlit as st

from streamlit_app.components.cost_badge import show_cost_estimate
from streamlit_app.components.demo_layout import render_demo
from streamlit_app.demos.dspy_demos import (
    dspy_better_together_note,
    dspy_optimizer_list,
    dspy_rag_signature,
    dspy_react_code,
    dspy_signature_string,
    manual_ensemble,
    manual_few_shot,
    manual_prompt,
    manual_rag_pipeline,
    manual_react_loop,
)
from streamlit_app.utils.state import get_configured_model, init_session_state

st.set_page_config(page_title="DSPy — LLM Libraries", page_icon="🚀", layout="wide")

state = init_session_state(st.session_state)
model = get_configured_model(state)

st.title("🚀 DSPy — Programming Language Models")
st.markdown(
    """
    [DSPy](https://github.com/stanfordnlp/dspy) lets you define what the model should do in clean Python
    (signatures, modules, metrics) and automatically compiles the best prompt and few-shot examples.
    """
)

overview, sig_tab, optimizer_tab, rag_tab, agent_tab = st.tabs(
    ["Overview", "Signatures", "Optimizers", "RAG with Assertions", "ReAct Agent"]
)

with overview:
    st.markdown(
        """
        ### Why DSPy?

        - Replace hand-written prompts with typed **Signatures**.
        - Optimizers like `BootstrapFewShot`, `MIPROv2`, and `GEPA` tune prompts automatically.
        - Built-in modules: `Predict`, `ChainOfThought`, `ReAct`, `CodeAct`.
        - Assertions and suggestions for runtime constraints.
        - Save/load optimized programs for production.
        """
    )

with sig_tab:
    show_cost_estimate(model, calls=5, tokens_per_call=2)

    question = st.text_input("Question", value="What is the capital of India?", key="dspy_question")

    def dspy_signature_demo(question: str):
        # Simulated DSPy output.
        return "New Delhi"

    if st.button("Run signature demo", key="dspy_sig_btn"):
        render_demo(
            title="Signatures Replace Prompts",
            concept="Declare input/output types instead of writing fragile f-string prompts.",
            without_fn=manual_prompt,
            with_fn=dspy_signature_demo,
            inputs={"question": question},
            benefits=[
                "No prompt engineering by hand.",
                "Model-agnostic: same signature works with GPT-4, Claude, Llama.",
                "Type-safe inputs and outputs.",
            ],
            without_code='# Without DSPy\nprompt = f"Answer: {question}"',
            with_code=dspy_signature_string(),
        )

with optimizer_tab:
    show_cost_estimate(model, calls=30, tokens_per_call=3)
    st.warning("This demo is expensive because optimizers make many LLM calls.")

    examples = st.number_input(
        "Number of examples", min_value=1, max_value=5, value=2, key="dspy_examples"
    )

    def dspy_optimizer_demo(examples: int):
        return {
            "optimizer": "MIPROv2",
            "trials": examples * 5,
            "improvement": "+15% on dev set",
            "note": "DSPy compiles better instructions and few-shot demos automatically.",
        }

    if st.button("Run optimizer demo", key="dspy_opt_btn"):
        render_demo(
            title="Automatic Prompt Optimization",
            concept="Let DSPy optimizers generate instructions and few-shot examples given a metric.",
            without_fn=lambda examples: manual_few_shot(
                "Answer:", [{"question": "Q", "answer": "A"}] * examples
            ),
            with_fn=dspy_optimizer_demo,
            inputs={"examples": examples},
            benefits=[
                "No manual few-shot tuning.",
                "Optimizers search prompt and demonstration space.",
                "Optimized program can be saved and reused.",
            ],
            without_code="# Without DSPy\nprompt += '\\n\\n'.join(examples)",
            with_code="""# With DSPy\nfrom dspy.teleprompt import MIPROv2\noptimized = MIPROv2(metric=score).compile(program, trainset=trainset)""",
        )

with rag_tab:
    show_cost_estimate(model, calls=15, tokens_per_call=3)

    rag_question = st.text_input("Question", value="What is the return policy?", key="dspy_rag_q")
    rag_context = st.text_area(
        "Context",
        value="Our return policy allows items to be returned within 30 days with original receipt.",
        height=80,
        key="dspy_rag_ctx",
    )

    def dspy_rag_demo(question: str, context: str):
        # Simulated grounded answer.
        return "Items can be returned within 30 days with original receipt."

    if st.button("Run RAG demo", key="dspy_rag_btn"):
        render_demo(
            title="RAG with Assertions",
            concept="Add runtime constraints so answers must be grounded and concise.",
            without_fn=manual_rag_pipeline,
            with_fn=dspy_rag_demo,
            inputs={"question": rag_question, "context": rag_context},
            benefits=[
                "Hard constraints trigger self-correction loops.",
                "Soft constraints guide the model toward desired formats.",
                "No separate validation pipeline needed.",
            ],
            without_code="# Without DSPy\nanswer = generate(context, question)  # may hallucinate",
            with_code=dspy_rag_signature()
            + "\n\n# With DSPy\ndspy.Assert(answer in context, 'Answer must be grounded')",
        )

with agent_tab:
    show_cost_estimate(model, calls=12, tokens_per_call=3)

    agent_question = st.text_input(
        "Agent question",
        value="What is the GDP of India in 2024 divided by its population?",
        key="dspy_agent_q",
    )

    def dspy_react_demo(question: str):
        # Simulated ReAct trace.
        return {
            "thought": "I need the GDP and population, then divide.",
            "actions": [
                "search_web('India GDP 2024')",
                "search_web('India population 2024')",
                "calculator('gdp/population')",
            ],
            "answer": "Approximately $2,500 per capita",
        }

    if st.button("Run ReAct demo", key="dspy_agent_btn"):
        render_demo(
            title="ReAct Agent with Tools",
            concept="Build tool-using agents declaratively instead of writing custom parsing loops.",
            without_fn=manual_react_loop,
            with_fn=dspy_react_demo,
            inputs={"question": agent_question, "tools": ["search_web", "calculator"]},
            benefits=[
                "Tool docstrings become descriptions automatically.",
                "`max_iters` prevents infinite loops.",
                "Can be optimized like any other DSPy module.",
            ],
            without_code="# Without DSPy\nwhile not done:\n    parse tool call, execute, append observation",
            with_code=dspy_react_code(),
        )

    st.divider()
    st.markdown(f"**BetterTogether / Finetuning:** {dspy_better_together_note()}")
    st.markdown(f"**DSPy optimizers:** {', '.join(dspy_optimizer_list())}")
    st.markdown(f"**Manual ensemble example:** winner = `{manual_ensemble(['A', 'A', 'B'])}`")
