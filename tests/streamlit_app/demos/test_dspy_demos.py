"""Tests for DSPy demo functions."""

from streamlit_app.demos.dspy_demos import (
    dspy_better_together_note,
    dspy_optimizer_list,
    dspy_rag_signature,
    dspy_react_code,
    dspy_signature_string,
    manual_direct_answer,
    manual_ensemble,
    manual_few_shot,
    manual_prompt,
    manual_rag_pipeline,
    manual_react_loop,
    manual_single_shot,
)


class TestManualPrompt:
    def test_includes_question(self):
        question = "What is RAG?"
        assert question in manual_prompt(question)


class TestManualFewShot:
    def test_includes_examples(self):
        examples = [{"question": "Q1", "answer": "A1"}]
        prompt = manual_few_shot("Answer:", examples)
        assert "Q: Q1" in prompt
        assert "A: A1" in prompt


class TestManualRagPipeline:
    def test_uses_context(self):
        result = manual_rag_pipeline("What is the policy?", "Return policy is 30 days.")
        assert "Return policy" in result


class TestManualReactLoop:
    def test_lists_tools(self):
        tools = ["search", "calculator"]
        result = manual_react_loop("What is 2+2?", tools)
        assert "search" in result
        assert "calculator" in result


class TestManualDirectAnswer:
    def test_guesses_first_number_ignoring_the_math(self):
        question = "A train travels 60 mph for 2.5 hours. How far did it go?"
        assert manual_direct_answer(question) == "probably 60"

    def test_no_numbers_returns_unknown(self):
        assert manual_direct_answer("What is the capital of France?") == "I don't know"


class TestManualSingleShot:
    def test_returns_first_matching_fact(self):
        result = manual_single_shot("What country is the city with the Eiffel Tower located in?")
        assert result == "The Eiffel Tower is located in Paris."

    def test_unknown_question_returns_unknown(self):
        assert manual_single_shot("What is 2+2?") == "I don't know"


class TestManualEnsemble:
    def test_majority_wins(self):
        outputs = ["A", "A", "B"]
        assert manual_ensemble(outputs) == "A"


class TestDspySnippets:
    def test_signature_includes_input_output_fields(self):
        sig = dspy_signature_string()
        assert "InputField" in sig
        assert "OutputField" in sig

    def test_optimizer_list_has_mipro(self):
        assert "MIPROv2" in dspy_optimizer_list()

    def test_rag_signature_includes_context(self):
        assert "context: str" in dspy_rag_signature()

    def test_react_code_uses_react(self):
        assert "dspy.ReAct" in dspy_react_code()

    def test_better_together_note_mentions_finetuning(self):
        assert "fine-tuning" in dspy_better_together_note().lower()
