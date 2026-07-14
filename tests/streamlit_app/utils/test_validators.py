"""Tests for Streamlit app validators."""

from streamlit_app.utils.validators import validate_required_key


class TestValidateRequiredKey:
    def test_returns_true_when_key_present(self):
        keys = {"openai": "sk-test"}
        assert validate_required_key("openai", keys) is True

    def test_returns_false_when_key_missing(self):
        keys = {}
        assert validate_required_key("openai", keys) is False

    def test_returns_false_when_key_empty(self):
        keys = {"openai": ""}
        assert validate_required_key("openai", keys) is False

    def test_returns_false_when_key_whitespace(self):
        keys = {"openai": "   "}
        assert validate_required_key("openai", keys) is False
