"""Demo functions for the DSPy library."""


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
    tools=[search_web, calculator],
    max_iters=5
)
result = agent(question="What is 234 * 567?")
""".strip()


def manual_ensemble(outputs: list[str]) -> str:
    """Manual voting ensemble over multiple outputs."""
    from collections import Counter

    return Counter(outputs).most_common(1)[0][0]


def dspy_better_together_note() -> str:
    """Return a short note on BetterTogether optimizer."""
    return "BetterTogether combines prompt optimization with fine-tuning for the best cost/quality trade-off."
