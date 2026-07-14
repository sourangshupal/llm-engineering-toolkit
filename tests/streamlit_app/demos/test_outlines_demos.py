"""Tests for Outlines demo functions."""

from streamlit_app.demos.outlines_demos import (
    manual_json_extraction,
    manual_regex_extraction,
    outlines_json_schema,
    outlines_regex_pattern,
    simple_sql_grammar,
    validate_simple_sql,
)


class TestManualJsonExtraction:
    def test_returns_parsed_dict(self):
        result = manual_json_extraction("any text")
        assert result["name"] == "Alice"
        assert result["age"] == 30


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
