from __future__ import annotations

import dspy


class WritingAgent(dspy.Signature):
    """Signature for the writing agent: drafting and refining prose."""

    user_input: str = dspy.InputField(
        desc="User request related to drafting, editing, or structuring written content."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history carried across turns. Provide the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Drafted or revised text, or clear writing guidance."
    )
    handoff_agent: str = dspy.OutputField(
        desc=(
            "If another specialist should take over, return one of {'food','literature','math'}; otherwise return ''. "
            "Choose 'math' when equations or quantitative steps are needed, 'literature' for prior-work research, "
            "and 'food' for nutrition/cooking questions."
        )
    )


class WritingModule(dspy.Module):
    """Draft and refine sections, outlines, and positioning."""

    def __init__(self):
        super().__init__()
        # Use the signature class in ReAct, not this module class.
        self.strategy = dspy.Predict(WritingAgent)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction



