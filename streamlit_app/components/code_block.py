"""Syntax-highlighted code display helper."""

import streamlit as st


def show_code(code: str, language: str = "python", expanded: bool = False) -> None:
    """Display a code block in an optional expander."""
    if expanded:
        with st.expander("📄 View code"):
            st.code(code, language=language)
    else:
        st.code(code, language=language)
