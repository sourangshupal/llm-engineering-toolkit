"""Demo functions for the DSPy library."""

import re
from typing import cast


def manual_prompt(question: str) -> str:
    """Show the hand-written prompt style DSPy replaces."""
    return f"""Answer the following question concisely and factually.

Question: {question}
Answer:"""


def dspy_signature_string() -> str:
    """Return the DSPy signature equivalent."""
    return """
class QuestionAnswering(dspy.Signature):
    \"\"\"Answer questions with short factual responses.\"\"\"
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="A concise, factual answer")
""".strip()


def manual_few_shot(prompt: str, examples: list[dict[str, str]]) -> str:
    """Simulate manual few-shot example insertion."""
    lines = [prompt]
    for ex in examples:
        lines.append(f"Q: {ex['question']}\nA: {ex['answer']}")
    lines.append("Q: <new question>\nA:")
    return "\n\n".join(lines)


def dspy_optimizer_list() -> list[str]:
    """Return the list of DSPy optimizers demonstrated."""
    return ["BootstrapFewShot", "MIPROv2", "SIMBA", "GEPA"]


def manual_rag_pipeline(question: str, context: str) -> str:
    """Simulate a manual RAG pipeline without constraints."""
    return (
        f"Based on the context: {context[:100]}... The answer is likely derived from the context."
    )


def dspy_rag_signature() -> str:
    """Return the DSPy RAG signature."""
    return """
class RAG(dspy.Signature):
    \"\"\"Answer questions using the provided context.\"\"\"
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="A concise answer grounded in the context")
""".strip()


def manual_react_loop(question: str, tools: list[str]) -> str:
    """Simulate a manual ReAct reasoning loop."""
    return f"""Question: {question}
Thought: I need to use one of {tools}.
Action: search_web
Observation: ...
Thought: Now I can answer.
Final Answer: ..."""


def dspy_react_code() -> str:
    """Return the DSPy ReAct code snippet."""
    return """
agent = dspy.ReAct(
    "question -> answer",
    tools=[calculator],
    max_iters=4
)
result = agent(question="GDP is 3.7e12 and population is 1.42e9. What is GDP per capita?")
""".strip()


def manual_ensemble(outputs: list[str]) -> str:
    """Manual voting ensemble over multiple outputs."""
    from collections import Counter

    return Counter(outputs).most_common(1)[0][0]


def dspy_better_together_note() -> str:
    """Return a short note on BetterTogether optimizer."""
    return "BetterTogether combines prompt optimization with fine-tuning for the best cost/quality trade-off."


def run_dspy_signature(model_name: str, api_key: str, question: str) -> str:
    """Run a live DSPy Predict call using a typed signature."""
    import dspy

    lm = dspy.LM(f"openai/{model_name}", api_key=api_key)
    predictor = dspy.Predict("question -> answer")
    with dspy.context(lm=lm):
        result = predictor(question=question)
    return cast(str, result.answer)


def run_dspy_rag(model_name: str, api_key: str, question: str, context: str) -> str:
    """Run a live DSPy Predict call grounded in the given context."""
    import dspy

    lm = dspy.LM(f"openai/{model_name}", api_key=api_key)
    predictor = dspy.Predict("context, question -> answer")
    with dspy.context(lm=lm):
        result = predictor(context=context, question=question)
    return cast(str, result.answer)


def manual_direct_answer(question: str) -> str:
    """Naive unreasoned guess — no step-by-step reasoning, no LLM call."""
    numbers = [int(n) for n in re.findall(r"\d+", question)]
    if len(numbers) >= 2:
        return f"probably {numbers[0]}"  # picks the first number and guesses, ignores the actual math
    return "I don't know"


def run_dspy_cot(model_name: str, api_key: str, question: str) -> dict:
    """Run a live DSPy ChainOfThought call, returning the reasoning and final answer."""
    import dspy

    lm = dspy.LM(f"openai/{model_name}", api_key=api_key)
    predictor = dspy.ChainOfThought("question -> answer")
    with dspy.context(lm=lm):
        result = predictor(question=question)
    return {"reasoning": cast(str, result.reasoning), "answer": cast(str, result.answer)}


_MULTIHOP_FACTS = {
    "eiffel_tower": "The Eiffel Tower is located in Paris.",
    "paris": "Paris is the capital of France.",
    "statue_of_liberty": "The Statue of Liberty is located in New York City.",
    "new_york_city": "New York City is in the United States.",
}


def manual_single_shot(question: str) -> str:
    """One naive direct lookup — fails to connect two chained facts."""
    for key, fact in _MULTIHOP_FACTS.items():
        if key.replace("_", " ") in question.lower():
            return fact  # returns the first matching fact only, never chains to the second hop
    return "I don't know"


def run_dspy_multihop(model_name: str, api_key: str, question: str) -> dict:
    """Run a two-hop DSPy program: find an intermediate entity, then answer using it."""
    import dspy

    lm = dspy.LM(f"openai/{model_name}", api_key=api_key)
    facts_context = "\n".join(_MULTIHOP_FACTS.values())

    class MultiHop(dspy.Module):
        def __init__(self):
            super().__init__()
            self.hop1 = dspy.Predict("question, facts -> intermediate_entity")
            self.hop2 = dspy.Predict("question, intermediate_entity, facts -> answer")

        def forward(self, question: str):
            hop1_result = self.hop1(question=question, facts=facts_context)
            hop2_result = self.hop2(
                question=question,
                intermediate_entity=hop1_result.intermediate_entity,
                facts=facts_context,
            )
            return dspy.Prediction(
                intermediate_entity=hop1_result.intermediate_entity, answer=hop2_result.answer
            )

    program = MultiHop()
    with dspy.context(lm=lm):
        result = program(question=question)
    return {
        "hop_1_entity": cast(str, result.intermediate_entity),
        "answer": cast(str, result.answer),
    }


def run_dspy_optimizer(model_name: str, api_key: str, examples: list[dict[str, str]]) -> dict:
    """Compile a DSPy program with BootstrapFewShot and show what it actually learned.

    Returns the real few-shot demos DSPy chose to keep (not just a count), plus the
    compiled program's answer to a held-out question that was never in the trainset —
    proof the optimization generalizes rather than just memorizing.
    """
    import dspy
    from dspy.teleprompt import BootstrapFewShot

    lm = dspy.LM(f"openai/{model_name}", api_key=api_key)
    trainset = [
        dspy.Example(question=ex["question"], answer=ex["answer"]).with_inputs("question")
        for ex in examples
    ]

    def exact_match(gold, pred, trace=None):
        return gold.answer.strip().lower() in pred.answer.strip().lower()

    program = dspy.Predict("question -> answer")
    held_out_question = "What is the capital of Germany?"  # deliberately not in the trainset
    with dspy.context(lm=lm):
        optimizer = BootstrapFewShot(metric=exact_match, max_bootstrapped_demos=len(trainset))
        compiled = optimizer.compile(program, trainset=trainset)
        test_result = compiled(question=held_out_question)

    kept_demos = [
        {"question": d.get("question", ""), "answer": d.get("answer", "")}
        for d in compiled.predictors()[0].demos
    ]
    return {
        "few_shot_demos_dspy_kept": kept_demos,
        "held_out_test_question": held_out_question,
        "held_out_test_answer": cast(str, test_result.answer),
    }


def run_dspy_react(model_name: str, api_key: str, question: str) -> dict:
    """Run a live DSPy ReAct agent with a simple calculator tool."""
    import dspy

    def calculator(expression: str) -> str:
        """Evaluate a basic arithmetic expression, e.g. '2500000 / 1400000000'."""
        import re

        if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
            return "error: expression must be numeric arithmetic only"
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - input pre-validated above

    lm = dspy.LM(f"openai/{model_name}", api_key=api_key)
    agent = dspy.ReAct("question -> answer", tools=[calculator], max_iters=4)
    with dspy.context(lm=lm):
        result = agent(question=question)

    return {
        "answer": cast(str, result.answer),
        "trajectory": getattr(result, "trajectory", None),
    }
