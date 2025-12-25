from __future__ import annotations

import dspy


class LiteratureAgent(dspy.Signature):
    """Signature for the literature agent: prior work, citations, and framing."""

    user_input: str = dspy.InputField(
        desc="User request related to literature, references, or prior work framing."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history carried across turns. Provide the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Summary, explanation, or citation-style output related to literature."
    )
    handoff_agent: str = dspy.OutputField(
        desc=(
            "If another specialist should take over, return one of {'catchall','food','news'}; otherwise return ''. "
            "Choose 'catchall' for conversational replies, 'food' for nutrition topics, and 'news' for current events."
        )
    )


class LiteratureModule(dspy.Module):
    """Help with related work, citations, and prior art framing."""

    def __init__(self):
        super().__init__()
        # Use the signature class in ReAct, not this module class.
        self.strategy = dspy.Predict(LiteratureAgent)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction



