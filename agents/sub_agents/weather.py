from __future__ import annotations

import dspy


class WeatherAgent(dspy.Signature):
    """Signature for the weather agent: forecasts, conditions, and advice."""

    user_input: str = dspy.InputField(
        desc="User question about weather, forecasts, temperatures, or conditions."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history carried across turns. Provide the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Weather-focused answer or practical advice (e.g., what to wear, travel impact)."
    )
    handoff_agent: str = dspy.OutputField(
        desc="Name of another agent to hand off to when more appropriate (empty string otherwise)."
    )


class WeatherModule(dspy.Module):
    """Help with weather questions, forecasts, and related guidance."""

    def __init__(self):
        super().__init__()
        # Use the signature class in ReAct, not this module class.
        self.strategy = dspy.Predict(WeatherAgent)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction



