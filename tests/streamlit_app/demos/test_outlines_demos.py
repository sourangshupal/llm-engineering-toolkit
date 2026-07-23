"""Tests for Outlines demo functions."""

from streamlit_app.demos.outlines_demos import (
    manual_json_extraction,
    manual_regex_extraction,
    manual_sentiment_classification,
    manual_sql_generation,
    outlines_choice_schema,
    outlines_json_schema,
    outlines_regex_pattern,
    simple_sql_grammar,
    validate_simple_sql,
)


class TestManualJsonExtraction:
    def test_extracts_fields_from_input(self):
        result = manual_json_extraction("Generate a person named Alice, age 30, from NYC.")
        assert result["name"] == "Alice"
        assert result["age"] == 30
        assert result["city"] == "NYC"

    def test_reacts_to_different_input(self):
        result = manual_json_extraction("Generate a person named Bob, age 45, from Seattle.")
        assert result["name"] == "Bob"
        assert result["age"] == 45

    def test_missing_fields_are_none(self):
        result = manual_json_extraction("Say hello.")
        assert result["name"] is None
        assert result["age"] is None


class TestManualSqlGeneration:
    def test_reacts_to_different_prompts(self):
        list_all = manual_sql_generation("Generate a query to list all users.")
        named = manual_sql_generation("Find the customer named Alice.")
        assert list_all != named
        assert "users" in list_all.lower()
        assert "Alice" in named


class TestManualSentimentClassification:
    def test_detects_positive(self):
        assert manual_sentiment_classification("This is great, I love it.") == "positive"

    def test_detects_negative(self):
        assert manual_sentiment_classification("Terrible, worst purchase ever.") == "negative"

    def test_returns_invalid_label_when_unsure(self):
        assert manual_sentiment_classification("It exists.") == "unsure"


class TestManualRegexExtraction:
    def test_extracts_phone_numbers(self):
        text = "Call +91-98765-43210 or +1-12345-67890"
        pattern = r"\+\d{1,3}-\d{5}-\d{5}"
        assert manual_regex_extraction(text, pattern) == ["+91-98765-43210", "+1-12345-67890"]

    def test_returns_error_for_invalid_regex(self):
        result = manual_regex_extraction("text", "[invalid")
        assert "Regex error" in result[0]


class TestValidateSimpleSql:
    def test_valid_select_passes(self):
        assert validate_simple_sql("SELECT * FROM users") is True

    def test_invalid_sql_fails(self):
        assert validate_simple_sql("DROP TABLE users") is False


class TestSnippets:
    def test_json_schema_snippet_includes_pydantic(self):
        assert "BaseModel" in outlines_json_schema()

    def test_regex_pattern_is_phone(self):
        assert "\\+\\d{1,3}" in outlines_regex_pattern()

    def test_sql_grammar_includes_select(self):
        assert "SELECT" in simple_sql_grammar()

    def test_choice_schema_includes_literal(self):
        assert "Literal" in outlines_choice_schema()
