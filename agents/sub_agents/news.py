from __future__ import annotations
from typing import List
import dspy
from tools import web_search_tool

class NewsAgent(dspy.Signature):
    """Signature for the news agent: summarize current events with citations."""

    user_input: str = dspy.InputField(
        desc="User request about current events, market updates, or news stories."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history carried across turns. Provide the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Concise news summary with key facts and cited links."
    )
    handoff_agent: str = dspy.OutputField(
        desc=(
            "If another specialist should take over, return one of {'catchall','food','literature'}; "
            "otherwise return ''. Choose 'catchall' for greetings/feedback, 'food' for nutrition topics, "
            "and 'literature' for deeper research contexts."
        )
    )


class NewsModule(dspy.Module):
    """Aggregate up-to-date news using ReAct with the web search tool."""

    def __init__(self):
        super().__init__()
        self.tools = [
            dspy.Tool(web_search_tool),
        ]
        self.strategy = dspy.ReAct(NewsAgent, tools=self.tools, max_iters=1)

    def forward(self, user_input: str, history: dspy.History):
        prediction = self.strategy(user_input=user_input, history=history)
        self.output = prediction
        return prediction
