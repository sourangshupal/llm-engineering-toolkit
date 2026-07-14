"""Tests for Promptfoo demo functions."""

from streamlit_app.demos.promptfoo_demos import (
    manual_assertion,
    manual_rag_faithfulness,
    promptfoo_contains_assertion,
    promptfoo_llm_rubric_assertion,
    promptfoo_rag_assertions,
    sample_eval_config,
)


class TestManualAssertion:
    def test_passes_when_output_contains_expected(self):
        result = manual_assertion("Paris is the capital of France.", "Paris")
        assert result["passed"] is True

    def test_fails_when_output_missing_expected(self):
        result = manual_assertion("London is the capital of the UK.", "Paris")
        assert result["passed"] is False


class TestPromptfooAssertions:
    def test_contains_assertion(self):
        assertion = promptfoo_contains_assertion("Paris")
        assert assertion["type"] == "contains"
        assert assertion["value"] == "Paris"

    def test_llm_rubric_assertion(self):
        assertion = promptfoo_llm_rubric_assertion("The response should be concise.")
        assert assertion["type"] == "llm-rubric"


class TestRagFaithfulness:
    def test_high_overlap_passes(self):
        result = manual_rag_faithfulness(
            "The return policy allows 30 days.", "Return policy: 30 days with receipt."
        )
        assert result["passed"] is True

    def test_low_overlap_fails(self):
        result = manual_rag_faithfulness("The sky is blue.", "Return policy: 30 days with receipt.")
        assert result["passed"] is False


class TestRagAssertions:
    def test_returns_three_assertions(self):
        assertions = promptfoo_rag_assertions()
        types = {a["type"] for a in assertions}
        assert types == {"faithfulness", "context-recall", "context-precision"}


class TestSampleEvalConfig:
    def test_config_includes_providers_and_tests(self):
        config = sample_eval_config()
        assert "providers:" in config
        assert "tests:" in config
