from __future__ import annotations

import dspy


class CatchAllAgent(dspy.Signature):
    """Signature for the catch-all agent: greetings, feedback, and general chit-chat."""

    user_input: str = dspy.InputField(
        desc="User message that is conversational, contains feedback, or doesn't match another specialist."
    )
    history: dspy.History = dspy.InputField(
        desc="Running conversation history (dspy.History). Use it to keep tone consistent."
    )

    response_to_user: str = dspy.OutputField(
        desc="Friendly acknowledgement or clarification. Thank users for feedback, greet politely, and keep it brief."
    )
    handoff_agent: str = dspy.OutputField(
        desc=(
            "If the message really needs another specialist, return one of {'food','literature','news'}; "
            "otherwise return ''. Choose 'news' for current events, 'literature' for research framing, and "
            "'food' for culinary requests."
        )
    )


class CatchAllModule(dspy.Module):
    """Default fallback for greetings, thanks, or off-topic chatter."""

    def __init__(self):
        super().__init__()
        self.strategy = dspy.Predict(CatchAllAgent)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction
