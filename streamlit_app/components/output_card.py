"""Styled output card helper."""

import streamlit as st


def output_card(title: str, body: str, kind: str = "neutral") -> None:
    """Render a styled output container.

    kind: "neutral" | "success" | "error"
    """
    if kind == "success":
        st.success(f"**{title}**\n\n{body}")
    elif kind == "error":
        st.error(f"**{title}**\n\n{body}")
    else:
        st.info(f"**{title}**\n\n{body}")
