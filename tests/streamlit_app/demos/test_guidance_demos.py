"""Tests for Guidance demo functions."""

from streamlit_app.demos.guidance_demos import (
    guidance_json_schema,
    guidance_select_labels,
    guidance_sql_grammar,
    manual_classification,
    manual_json_generation,
    manual_sql_with_validation,
)


class TestManualClassification:
    def test_positive_sentiment(self):
        assert manual_classification("I love this product!", guidance_select_labels()) == "positive"

    def test_negative_sentiment(self):
        assert manual_classification("Terrible quality.", guidance_select_labels()) == "negative"

    def test_neutral_sentiment(self):
        assert manual_classification("It is okay.", guidance_select_labels()) == "neutral"


class TestManualJsonGeneration:
    def test_returns_json_string(self):
        result = manual_json_generation("prompt")
        assert '"priority": "high"' in result


class TestManualSqlWithValidation:
    def test_valid_sql_passes(self):
        assert (
            manual_sql_with_validation("select orders")
            == "SELECT * FROM orders WHERE status = 'shipped'"
        )


class TestSnippets:
    def test_select_labels_has_three(self):
        assert set(guidance_select_labels()) == {"positive", "negative", "neutral"}

    def test_json_schema_includes_support_ticket(self):
        assert "SupportTicket" in guidance_json_schema()

    def test_sql_grammar_includes_select(self):
        assert "SELECT" in guidance_sql_grammar()
