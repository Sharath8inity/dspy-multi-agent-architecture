from __future__ import annotations

import dspy


class FoodAgent(dspy.Signature):
    """Signature for the food agent: recipes, meal ideas, nutrition, and cooking help."""

    user_input: str = dspy.InputField(
        desc="User question or request about food, cooking, recipes, or nutrition."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history carried across turns. Provide the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Concrete food-related advice or answer; keep it concise and actionable."
    )
    handoff_agent: str = dspy.OutputField(
        desc="Name of another agent to hand off to when the request fits them better (empty string otherwise)."
    )


class FoodModule(dspy.Module):
    """Help with food topics: recipes, meal ideas, nutrition, and cooking advice."""

    def __init__(self):
        super().__init__()
        self.strategy = dspy.ReAct(FoodModule, max_iters=3)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction



