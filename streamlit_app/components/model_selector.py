"""Model selector helper."""


def get_available_models() -> list[dict[str, str]]:
    """Return the list of models available in the demo app."""
    return [
        {"id": "gpt-4o", "name": "GPT-4o (Premium)", "tier": "premium", "provider": "openai"},
        {
            "id": "claude-opus-4-6",
            "name": "Claude Opus 4.6 (Premium)",
            "tier": "premium",
            "provider": "anthropic",
        },
        {"id": "gpt-4o-mini", "name": "GPT-4o-mini (Cheap)", "tier": "cheap", "provider": "openai"},
        {
            "id": "claude-sonnet-4-6",
            "name": "Claude Sonnet 4.6 (Cheap)",
            "tier": "cheap",
            "provider": "anthropic",
        },
        {
            "id": "ollama/llama3.1",
            "name": "Llama 3.1 (Local / Free)",
            "tier": "free",
            "provider": "ollama",
        },
        {
            "id": "ollama/qwen2.5",
            "name": "Qwen 2.5 (Local / Free)",
            "tier": "free",
            "provider": "ollama",
        },
    ]


def model_selector(key: str = "model_selector") -> str:
    """Render a Streamlit model selector and return the selected model id."""
    import streamlit as st

    models = get_available_models()
    return st.selectbox(
        "Model",
        options=[m["id"] for m in models],
        format_func=lambda x: next(m["name"] for m in models if m["id"] == x),
        key=key,
    )
