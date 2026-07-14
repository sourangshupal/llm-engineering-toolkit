"""Streamlit session-state helpers."""

from typing import Any


def init_session_state(state: Any) -> Any:
    """Initialize default session-state keys.

    Accepts a dictionary so it can be tested with a plain dict outside of a
    running Streamlit app.
    """
    defaults = {
        "model_choice": "openai",
        "use_ollama": False,
        "use_small_model": False,
        "ollama_base_url": "http://localhost:11434",
        "openai_api_key": "",
        "anthropic_api_key": "",
        "braintrust_api_key": "",
    }
    for key, value in defaults.items():
        if key not in state:
            state[key] = value
    return state


def get_configured_model(state: Any) -> str:
    """Return the active model name based on session-state toggles."""
    if state.get("use_ollama"):
        return "ollama/llama3.1"
    if state.get("use_small_model"):
        return "gpt-4o-mini"
    return "gpt-4o"
