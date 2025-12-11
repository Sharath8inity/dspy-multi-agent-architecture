from __future__ import annotations

import dspy


class ResearchTurn(dspy.Signature):
    """Shared signature for all research agents."""

    user_input: str = dspy.InputField(
        desc="The latest user message in the research conversation."
    )
    history: dspy.History = dspy.InputField(
        desc="Conversation history carried across turns. Provide the running dspy.History instance."
    )

    response_to_user: str = dspy.OutputField(
        desc="Assistant reply to the user for this turn. Keep it concise and actionable."
    )
    handoff_agent: str = dspy.OutputField(
        desc="Name of another agent to hand off to when more appropriate (empty string otherwise)."
    )


