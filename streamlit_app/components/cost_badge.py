"""Cost estimate display helper."""

# Mirror of src.cost_tracker pricing for use in the UI layer.
_MODEL_PRICING = {
    "gpt-4o": 0.005,
    "gpt-4o-mini": 0.0005,
    "claude-opus-4-6": 0.015,
    "claude-sonnet-4-6": 0.003,
    "ollama/llama3.1": 0.0,
    "ollama/qwen2.5": 0.0,
    "ollama/phi4": 0.0,
}
_DEFAULT_PRICE = 0.005


def format_cost_estimate(model: str, calls: int, tokens_per_call: int) -> str:
    """Return a human-readable cost estimate for a demo."""
    price = _MODEL_PRICING.get(model, _DEFAULT_PRICE)
    cost = calls * tokens_per_call * price
    if cost == 0.0:
        return "Free (local model)"
    return f"~${cost:.2f} USD with {model}"


def show_cost_estimate(model: str, calls: int, tokens_per_call: int) -> None:
    """Display a cost estimate in Streamlit."""
    import streamlit as st

    estimate = format_cost_estimate(model, calls, tokens_per_call)
    st.caption(f"💰 Cost estimate: {estimate}")
