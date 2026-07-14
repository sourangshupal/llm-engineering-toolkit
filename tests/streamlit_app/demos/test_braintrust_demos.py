"""Tests for Braintrust demo functions."""

from streamlit_app.demos.braintrust_demos import (
    braintrust_ab_metrics,
    braintrust_experiment_structure,
    braintrust_trace_spans,
    manual_ab_comparison,
    manual_agent_trace,
    manual_experiment_record,
)


class TestManualExperimentRecord:
    def test_passes_when_output_matches(self):
        result = manual_experiment_record("Paris", "Paris")
        assert result["score"] == 1.0

    def test_fails_when_output_mismatches(self):
        result = manual_experiment_record("London", "Paris")
        assert result["score"] == 0.0


class TestManualAbComparison:
    def test_a_wins(self):
        assert "A wins" in manual_ab_comparison(0.9, 0.7)

    def test_b_wins(self):
        assert "B wins" in manual_ab_comparison(0.7, 0.9)

    def test_tie(self):
        assert manual_ab_comparison(0.8, 0.8) == "Tie"


class TestBraintrustStructures:
    def test_experiment_structure_has_project(self):
        structure = braintrust_experiment_structure()
        assert "project" in structure
        assert "experiment" in structure

    def test_ab_metrics_declares_winner(self):
        metrics = braintrust_ab_metrics()
        assert metrics["winner"] == "prompt_b"
        assert "p_value" in metrics

    def test_trace_spans_have_inputs_and_outputs(self):
        spans = braintrust_trace_spans()
        for span in spans:
            assert "name" in span
            assert "input" in span
            assert "output" in span


class TestManualAgentTrace:
    def test_trace_is_not_observable(self):
        result = manual_agent_trace(["step1", "step2"])
        assert result["observable"] is False
        assert result["steps"] == ["step1", "step2"]
