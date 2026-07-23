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
    manual_direct_answer,
    manual_ensemble,
    manual_few_shot,
    manual_prompt,
    manual_rag_pipeline,
    manual_react_loop,
    manual_single_shot,
    run_dspy_cot,
    run_dspy_multihop,
    run_dspy_optimizer,
    run_dspy_rag,
    run_dspy_react,
    run_dspy_signature,
)
from streamlit_app.utils.state import get_configured_model, init_session_state
from streamlit_app.utils.validators import validate_required_key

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

overview, sig_tab, cot_tab, multihop_tab, optimizer_tab, rag_tab, agent_tab = st.tabs(
    [
        "Overview",
        "Signatures",
        "ChainOfThought",
        "Multi-Hop Reasoning",
        "Optimizers",
        "RAG with Assertions",
        "ReAct Agent",
    ]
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
        if state.get("use_ollama"):
            st.warning(
                "DSPy via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_prompt(question)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_dspy_signature(model, state["openai_api_key"], question)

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

with cot_tab:
    show_cost_estimate(model, calls=5, tokens_per_call=3)

    cot_question = st.text_input(
        "Word problem",
        value="A train travels 60 mph for 2.5 hours, then 40 mph for 1.5 hours. How far did it travel in total?",
        key="dspy_cot_question",
    )

    def dspy_cot_demo(question: str):
        if state.get("use_ollama"):
            st.warning(
                "DSPy ChainOfThought via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_direct_answer(question)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_dspy_cot(model, state["openai_api_key"], question)

    if st.button("Run ChainOfThought demo", key="dspy_cot_btn"):
        render_demo(
            title="ChainOfThought Reasoning",
            concept="Force the model to reason step-by-step before answering multi-step problems.",
            without_fn=manual_direct_answer,
            with_fn=dspy_cot_demo,
            inputs={"question": cot_question},
            benefits=[
                "Step-by-step reasoning is generated automatically — no manual 'think step by step' prompt.",
                "The `reasoning` field is inspectable, not hidden inside the answer.",
                "Same signature swap (`Predict` -> `ChainOfThought`) works on any task.",
            ],
            without_code="# Without DSPy\nanswer = 'probably ' + str(first_number_in(question))  # no real reasoning",
            with_code="# With DSPy\ncot = dspy.ChainOfThought('question -> answer')\nresult = cot(question=question)\nresult.reasoning, result.answer",
        )

with multihop_tab:
    show_cost_estimate(model, calls=10, tokens_per_call=3)

    multihop_question = st.text_input(
        "Multi-hop question",
        value="What country is the city with the Eiffel Tower located in?",
        key="dspy_multihop_question",
    )

    def dspy_multihop_demo(question: str):
        if state.get("use_ollama"):
            st.warning(
                "DSPy multi-hop via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_single_shot(question)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_dspy_multihop(model, state["openai_api_key"], question)

    if st.button("Run multi-hop demo", key="dspy_multihop_btn"):
        render_demo(
            title="Multi-Hop Reasoning Program",
            concept="Chain two DSPy modules together: find an intermediate fact, then answer using it.",
            without_fn=manual_single_shot,
            with_fn=dspy_multihop_demo,
            inputs={"question": multihop_question},
            benefits=[
                "A single prompt can't chain facts it wasn't given together.",
                "DSPy composes multiple Predict/ChainOfThought calls into one program.",
                "Each hop is independently inspectable and optimizable.",
            ],
            without_code="# Without DSPy\nfor key, fact in facts.items():\n    if key in question.lower():\n        return fact  # stops at the first matching fact",
            with_code="""# With DSPy
class MultiHop(dspy.Module):
    def __init__(self):
        self.hop1 = dspy.Predict('question, facts -> intermediate_entity')
        self.hop2 = dspy.Predict('question, intermediate_entity, facts -> answer')

    def forward(self, question):
        e = self.hop1(question=question, facts=facts).intermediate_entity
        return self.hop2(question=question, intermediate_entity=e, facts=facts)""",
        )

with optimizer_tab:
    show_cost_estimate(model, calls=30, tokens_per_call=3)
    st.warning("This demo is expensive because optimizers make many LLM calls.")

    examples = st.number_input(
        "Number of examples", min_value=1, max_value=5, value=2, key="dspy_examples"
    )

    trainset = [
        {"question": "What is the capital of France?", "answer": "Paris"},
        {"question": "What is the capital of Japan?", "answer": "Tokyo"},
        {"question": "What is the capital of Italy?", "answer": "Rome"},
        {"question": "What is the capital of Egypt?", "answer": "Cairo"},
        {"question": "What is the capital of Brazil?", "answer": "Brasilia"},
    ]

    def dspy_optimizer_demo(examples: int):
        if state.get("use_ollama"):
            st.warning(
                "DSPy optimizers via Ollama are not configured in this demo. Using manual fallback."
            )
            return manual_few_shot("Answer:", trainset[:examples])
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_dspy_optimizer(model, state["openai_api_key"], trainset[:examples])

    st.caption(
        "Both sides below use the same trainset — the only difference is whether the few-shot "
        "examples are hand-picked or searched and validated by DSPy."
    )

    if st.button("Run optimizer demo", key="dspy_opt_btn"):
        render_demo(
            title="Automatic Prompt Optimization",
            concept=(
                "DSPy's BootstrapFewShot runs the program over the trainset, keeps only the "
                "examples whose predicted answer passes the metric, and proves the compiled "
                "program on a held-out question that was never in the trainset."
            ),
            without_fn=lambda examples: manual_few_shot("Answer:", trainset[:examples]),
            with_fn=dspy_optimizer_demo,
            inputs={"examples": examples},
            benefits=[
                "No manual few-shot tuning — same trainset, but DSPy picks and validates the demos.",
                "Only examples that pass the metric are kept, not just the first N in order.",
                "The optimized program is tested on a held-out question to check it generalizes.",
            ],
            without_code=(
                "# Without DSPy — every trainset example gets stuffed in, unvalidated\n"
                "prompt = 'Answer:'\n"
                "for ex in trainset:\n"
                "    prompt += f'\\nQ: {ex[\"question\"]} A: {ex[\"answer\"]}'"
            ),
            with_code=(
                "# With DSPy\n"
                "from dspy.teleprompt import BootstrapFewShot\n\n"
                "optimizer = BootstrapFewShot(metric=exact_match)\n"
                "compiled = optimizer.compile(program, trainset=trainset)\n"
                "compiled(question='What is the capital of Germany?')  # never seen in trainset"
            ),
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
        if state.get("use_ollama"):
            st.warning(
                "DSPy via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_rag_pipeline(question, context)
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_dspy_rag(model, state["openai_api_key"], question, context)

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
            + "\n\n# With DSPy\nrag = dspy.Predict(RAG)\nresult = rag(context=context, question=question)",
        )

with agent_tab:
    show_cost_estimate(model, calls=12, tokens_per_call=3)

    agent_question = st.text_input(
        "Agent question",
        value=(
            "India's GDP is approximately 3.7e12 USD and its population is approximately "
            "1.42e9. What is the GDP per capita? Use the calculator tool."
        ),
        key="dspy_agent_q",
    )
    st.caption(
        "The agent only has a calculator tool (no web search) — the question gives it the raw "
        "numbers so it has something real to compute instead of guessing at unknown figures."
    )

    def dspy_react_demo(question: str, tools: list[str]):
        if state.get("use_ollama"):
            st.warning(
                "DSPy ReAct via Ollama is not configured in this demo. Using manual fallback."
            )
            return manual_react_loop(question, ["calculator"])
        if not validate_required_key("openai", {"openai": state.get("openai_api_key", "")}):
            st.error("OpenAI API key is required. Add it on the Home page or enable Ollama.")
            return None
        return run_dspy_react(model, state["openai_api_key"], question)

    if st.button("Run ReAct demo", key="dspy_agent_btn"):
        render_demo(
            title="ReAct Agent with Tools",
            concept="Build tool-using agents declaratively instead of writing custom parsing loops.",
            without_fn=manual_react_loop,
            with_fn=dspy_react_demo,
            inputs={"question": agent_question, "tools": ["calculator"]},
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
