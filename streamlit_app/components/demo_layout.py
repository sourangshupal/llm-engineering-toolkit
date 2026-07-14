"""Reusable two-column "without/with" demo layout."""

from collections.abc import Callable
from typing import Any

import streamlit as st

from streamlit_app.components.code_block import show_code
from streamlit_app.components.output_card import output_card


def render_demo(
    title: str,
    concept: str,
    without_fn: Callable,
    with_fn: Callable,
    inputs: dict[str, Any],
    benefits: list[str],
    without_code: str = "",
    with_code: str = "",
) -> None:
    """Render a standard side-by-side demo comparing manual vs library approaches."""
    st.subheader(title)
    st.markdown(concept)

    # Run both approaches on the same inputs.
    try:
        without_result = without_fn(**inputs)
        without_kind = "neutral"
    except Exception as exc:
        without_result = str(exc)
        without_kind = "error"

    try:
        with_result = with_fn(**inputs)
        with_kind = "success"
    except Exception as exc:
        with_result = str(exc)
        with_kind = "error"

    left, right = st.columns(2)
    with left:
        st.markdown("**❌ Without the library**")
        output_card("Output", _format_result(without_result), kind=without_kind)
        if without_code:
            show_code(without_code, expanded=True)
    with right:
        st.markdown("**✅ With the library**")
        output_card("Output", _format_result(with_result), kind=with_kind)
        if with_code:
            show_code(with_code, expanded=True)

    st.markdown("**Why it matters:**")
    for benefit in benefits:
        st.markdown(f"- {benefit}")


def _format_result(result: Any) -> str:
    """Convert a result object to a display string."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        import json

        return json.dumps(result, indent=2, default=str)
    return str(result)
