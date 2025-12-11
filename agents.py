from __future__ import annotations

import dspy

from research.signatures import ResearchTurn


class BackgroundAgent(dspy.Module):
    """Gather background context and scope the research goal."""

    def __init__(self):
        super().__init__()
        self.strategy = dspy.ReAct(ResearchTurn, max_iters=3)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction


class LiteratureAgent(dspy.Module):
    """Help with related work, citations, and prior art framing."""

    def __init__(self):
        super().__init__()
        self.strategy = dspy.ReAct(ResearchTurn, max_iters=3)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction


class MethodologyAgent(dspy.Module):
    """Shape methodology, experiments, and evaluation plans."""

    def __init__(self):
        super().__init__()
        self.strategy = dspy.ReAct(ResearchTurn, max_iters=3)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction


class WritingAgent(dspy.Module):
    """Draft and refine sections, outlines, and positioning."""

    def __init__(self):
        super().__init__()
        self.strategy = dspy.ReAct(ResearchTurn, max_iters=3)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction


__all__ = [
    "BackgroundAgent",
    "LiteratureAgent",
    "MethodologyAgent",
    "WritingAgent",
]


