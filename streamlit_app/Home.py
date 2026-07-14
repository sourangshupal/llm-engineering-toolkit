"""Home page for the LLM Libraries Streamlit teaching app."""

import streamlit as st

from src import config as app_config
from streamlit_app.utils.state import init_session_state

st.set_page_config(
    page_title="LLM Libraries — Teaching App",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state from a dict backed by environment defaults.
state = init_session_state(st.session_state)

# Populate API keys from environment on first load if not already set.
for key, env_value in {
    "openai_api_key": app_config.OPENAI_API_KEY or "",
    "anthropic_api_key": app_config.ANTHROPIC_API_KEY or "",
    "braintrust_api_key": app_config.BRAINTRUST_API_KEY or "",
}.items():
    if not state.get(key):
        state[key] = env_value or ""

st.title("🧠 LLM Libraries — Interactive Teaching App")

st.markdown(
    """
    Welcome! This app demonstrates six important LLM engineering libraries side-by-side:
    **Instructor, Outlines, Guidance, Promptfoo, Braintrust,** and **DSPy**.

    For each library, you will see:
    - **Without the library:** the manual, brittle way to solve a problem.
    - **With the library:** the cleaner, more robust library-driven solution.
    - **Live demos:** change inputs and watch the difference in real time.
    """
)

st.divider()

st.header("⚙️ Global Settings")

left, right = st.columns(2)
with left:
    st.subheader("Cost Mode")
    state["use_ollama"] = st.toggle(
        "Use Ollama (free local models)",
        value=state["use_ollama"],
        help="Routes all demos to a local Ollama server at the URL below.",
    )
    state["use_small_model"] = st.toggle(
        "Use small/cheap API models (GPT-4o-mini, Claude Sonnet)",
        value=state["use_small_model"],
        disabled=state["use_ollama"],
        help="10x cheaper than premium models. Ignored when Ollama is enabled.",
    )
    state["ollama_base_url"] = st.text_input(
        "Ollama base URL",
        value=state["ollama_base_url"],
        disabled=not state["use_ollama"],
    )

with right:
    st.subheader("API Keys")
    state["openai_api_key"] = st.text_input(
        "OpenAI API key",
        value=state["openai_api_key"],
        type="password",
        help="Required unless using Ollama for all demos.",
    )
    state["anthropic_api_key"] = st.text_input(
        "Anthropic API key",
        value=state["anthropic_api_key"],
        type="password",
        help="Required for Claude demos unless using Ollama.",
    )
    state["braintrust_api_key"] = st.text_input(
        "Braintrust API key",
        value=state["braintrust_api_key"],
        type="password",
        help="Required for Week 5 (Braintrust) demos.",
    )

st.divider()

st.header("📚 Choose a Library")
st.markdown(
    "Use the sidebar on the left to navigate to a library. Each page has tabs for individual features."
)

st.info(
    "💡 Tip: Start with **Instructor** for the lowest barrier to entry, or jump to **DSPy** for the capstone."
)
