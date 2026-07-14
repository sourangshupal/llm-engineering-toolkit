"""Tests for Streamlit app state utilities."""

from streamlit_app.utils.state import get_configured_model, init_session_state


class TestInitSessionState:
    def test_initializes_all_defaults(self):
        state = {}
        init_session_state(state)

        assert state["model_choice"] == "openai"
        assert state["use_ollama"] is False
        assert state["use_small_model"] is False
        assert state["ollama_base_url"] == "http://localhost:11434"
        assert state["openai_api_key"] == ""
        assert state["anthropic_api_key"] == ""

    def test_preserves_existing_values(self):
        state = {"use_ollama": True, "model_choice": "anthropic"}
        init_session_state(state)

        assert state["use_ollama"] is True
        assert state["model_choice"] == "anthropic"
        assert state["use_small_model"] is False

    def test_does_not_overwrite_unrelated_keys(self):
        state = {"custom_key": 123}
        init_session_state(state)

        assert state["custom_key"] == 123


class TestGetConfiguredModel:
    def test_defaults_to_premium_openai(self):
        state = {"use_ollama": False, "use_small_model": False}
        assert get_configured_model(state) == "gpt-4o"

    def test_small_model_toggle(self):
        state = {"use_ollama": False, "use_small_model": True}
        assert get_configured_model(state) == "gpt-4o-mini"

    def test_ollama_toggle(self):
        state = {"use_ollama": True, "use_small_model": False}
        assert get_configured_model(state) == "ollama/llama3.1"

    def test_ollama_overrides_small_model(self):
        state = {"use_ollama": True, "use_small_model": True}
        assert get_configured_model(state) == "ollama/llama3.1"
