"""Tests for Streamlit app component helpers."""

from streamlit_app.components.cost_badge import format_cost_estimate
from streamlit_app.components.model_selector import get_available_models


class TestFormatCostEstimate:
    def test_free_model(self):
        assert "Free" in format_cost_estimate("ollama/llama3.1", calls=10, tokens_per_call=2)

    def test_premium_model(self):
        result = format_cost_estimate("gpt-4o", calls=10, tokens_per_call=2)
        assert "$0.10" in result

    def test_cheap_model(self):
        result = format_cost_estimate("gpt-4o-mini", calls=10, tokens_per_call=2)
        assert "$0.01" in result

    def test_unknown_model_defaults_to_premium_pricing(self):
        result = format_cost_estimate("unknown-model", calls=10, tokens_per_call=2)
        assert "$0.10" in result


class TestGetAvailableModels:
    def test_returns_three_tiers(self):
        models = get_available_models()
        tiers = {m["tier"] for m in models}
        assert tiers == {"premium", "cheap", "free"}

    def test_each_model_has_required_fields(self):
        models = get_available_models()
        for model in models:
            assert "id" in model
            assert "name" in model
            assert "tier" in model
            assert "provider" in model
