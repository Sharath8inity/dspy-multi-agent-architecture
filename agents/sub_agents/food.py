from __future__ import annotations

import dspy
from tools import load_product_details

class FoodAgent(dspy.Signature):
    """Signature for the food agent: recipes, meal ideas, nutrition, and cooking help."""

    user_input: str = dspy.InputField(
        desc="User question or request about food, cooking methods, ingredients, or nutrition insight."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history carried across turns. Provide the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Concrete food-related advice or answer; keep it concise and actionable."
    )
    handoff_agent: str = dspy.OutputField(
        desc="Return '' if you can fully answer the request. Otherwise name the best-fit specialist in {'catchall','literature','news'} based purely on the user's intent (not keywords)."
    )


class FoodModule(dspy.Module):
    """Help with food topics: recipes, meal ideas, nutrition, and cooking advice."""

    def __init__(self):
        super().__init__()
        self.tools = [
            dspy.Tool(load_product_details),
        ]
        self.strategy = dspy.ReAct(FoodAgent, tools=self.tools, max_iters=1)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction



