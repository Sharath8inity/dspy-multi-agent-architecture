from __future__ import annotations

import dspy

from tools import evaluate_wolfram_expression


def _wolfram_tool(expression: str) -> str:
    """Helper that returns Wolfram evaluation results as a string for ReAct traces."""
    result = evaluate_wolfram_expression(expression)
    return str(result["result"])



class MathAgent(dspy.Signature):
    """Signature for the math agent: symbolic algebra, calculus, and numeric work."""

    user_input: str = dspy.InputField(
        desc="User question involving math, calculus, algebra, or symbolic manipulation."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history across turns, provided as the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Step-by-step math reasoning with the final answer called out clearly."
    )
    handoff_agent: str = dspy.OutputField(
        desc=(
            "If another specialist should take over, return one of {'food','literature','writing'}; otherwise return ''. "
            "Choose 'food' for nutrition requests, 'literature' for prior-work research, and 'writing' for drafting help."
        )
    )


class MathModule(dspy.Module):
    """Solve math problems via ReAct reasoning enhanced with the Wolfram tool."""

    def __init__(self):
        super().__init__()
        self.tools = [
            dspy.Tool(_wolfram_tool),
        ]
        self.strategy = dspy.ReAct(MathAgent, tools=self.tools, max_iters=1)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction
