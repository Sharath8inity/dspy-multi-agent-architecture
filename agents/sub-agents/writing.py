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
        desc="Name of another agent to hand off to when more appropriate (empty string otherwise)."
    )


class WritingModule(dspy.Module):
    """Draft and refine sections, outlines, and positioning."""

    def __init__(self):
        super().__init__()
        self.strategy = dspy.ReAct(WritingModule, max_iters=3)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction



