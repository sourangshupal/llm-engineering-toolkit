"""Webinar intro page: the arc from raw prompts to compiled programs."""

import streamlit as st

from streamlit_app.components.output_card import output_card
from streamlit_app.utils.state import get_configured_model, init_session_state

st.set_page_config(page_title="From Prompts to Programs — LLM Libraries", page_icon="🧭", layout="wide")

state = init_session_state(st.session_state)
model = get_configured_model(state)

st.title("🧭 From Prompts to Programs")
st.markdown(
    """
    A raw f-string prompt is fragile: no guaranteed structure, no guaranteed validity,
    no way to systematically improve it. This webinar walks through three libraries
    that each remove one failure mode — ending with **DSPy**, which turns the whole
    thing into a compiled, optimizable *program* instead of a hand-tuned prompt.
    """
)

st.divider()

col1, col2, col3 = st.columns(3)
with col1:
    output_card(
        "1. Instructor — typed output",
        "Patches your LLM client so responses come back as validated Pydantic "
        "objects instead of raw text. Solves: unstructured, unvalidated output.",
        kind="neutral",
    )
with col2:
    output_card(
        "2. Outlines — guaranteed-valid generation",
        "Constrains token-level generation (regex, JSON schema, CFG) so the model "
        "*cannot* produce invalid output. Solves: output that's structured but still "
        "occasionally wrong-shaped or off-grammar.",
        kind="neutral",
    )
with col3:
    output_card(
        "3. DSPy — the compiled program",
        "Declares signatures instead of prompts, then optimizers (BootstrapFewShot, "
        "MIPROv2, GEPA) search for the best instructions and few-shot examples "
        "automatically. Solves: prompts that are structured and valid, but still "
        "hand-tuned and brittle.",
        kind="success",
    )

st.divider()
st.markdown("### What breaks at each stage")
st.markdown(
    """
| Stage | What you get | What's still missing |
|---|---|---|
| Raw prompt | Whatever the model feels like returning | No structure, no validation |
| **Instructor** | Validated, typed Python objects | Model can still be pushed off-schema at the token level; no way to *guarantee* valid syntax mid-generation |
| **Outlines** | Guaranteed-valid tokens (schema/regex/CFG enforced) | Still a single hand-written prompt — no optimization, no reuse across models |
| **DSPy** | A declarative program (signatures + modules) that compiles its own prompts and few-shot examples, and can be re-optimized as models/data change | — this is the destination |
    """
)

st.divider()
st.markdown("### Jump to a live demo")
link_col1, link_col2, link_col3 = st.columns(3)
with link_col1:
    st.page_link("pages/01_Instructor.py", label="🎯 Instructor demos", icon="➡️")
with link_col2:
    st.page_link("pages/02_Outlines.py", label="🔒 Outlines demos", icon="➡️")
with link_col3:
    st.page_link("pages/03_DSPy.py", label="🚀 DSPy demos", icon="➡️")
