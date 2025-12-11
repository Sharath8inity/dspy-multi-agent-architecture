from __future__ import annotations

import os
from typing import Dict, Optional

import dspy
from dotenv import load_dotenv

from research.agents import BackgroundAgent, LiteratureAgent, MethodologyAgent, WritingAgent
from research.observability import langfuse_tracing
from research.routing import route_with_handoff

load_dotenv(override=True)
dspy.configure(lm=dspy.LM("gemini/gemini-2.5-flash-lite", api_key=os.getenv("GOOGLE_API_KEY")), temperature=0, reasoning_effort="low")


class ResearchBotModule(dspy.Module):
    """Top-level router that coordinates the research agents with handoffs."""

    def __init__(self):
        super().__init__()
        self.modules: Dict[str, dspy.Module] = {
            "background": BackgroundAgent(),
            "literature": LiteratureAgent(),
            "methodology": MethodologyAgent(),
            "writing": WritingAgent(),
        }
        self.context_sources: Dict[str, Optional[str]] = {
            "background": "",
            "literature": "",
            "methodology": "",
            "writing": "",
        }
        self.active_module_name: Optional[str] = None

    def forward(
        self,
        user_input: str,
        history: Optional[dspy.History] = None,
        active_module_name: Optional[str] = None,
    ):
        if active_module_name:
            self.active_module_name = active_module_name

        result, updated_module = route_with_handoff(
            user_input=user_input,
            history=history,
            modules=self.modules,
            active_module_name=self.active_module_name,
        )
        self.active_module_name = updated_module
        self.output = result
        return result


class ResearchCLI:
    """Simple CLI loop for multi-turn research conversations."""

    EXIT_KEYWORDS = {"exit", "quit", "bye", "goodbye", "close", "stop"}

    def __init__(self):
        self.chatbot = ResearchBotModule()
        self.history = dspy.History(messages=[])
        self.user_id = os.getenv("USER_ID") or "research-cli"
        self.session_id = os.getenv("SESSION_ID", "research-cli")
        self.model_name = "gemini/gemini-2.5-flash-lite"

    def run(self) -> None:
        print("🧪 Research CLI ready. Type 'exit' to quit.")
        while True:
            self._announce_active_agent()
            query = input("🧑 You: ").strip()
            if not query:
                continue
            if self._should_exit(query):
                print("🤖 Bot: Thanks for exploring. Goodbye!")
                break

            response = self._invoke_router(query)
            self._process_response(query, response)
            dspy.inspect_history()

    def _should_exit(self, query: str) -> bool:
        return query.lower() in self.EXIT_KEYWORDS

    def _invoke_router(self, query: str) -> Dict:
        with langfuse_tracing(
            user_id=self.user_id,
            session_id=self.session_id,
            lm_model=self.model_name,
        ):
            return self.chatbot(
                user_input=query,
                history=self.history,
                active_module_name=self.chatbot.active_module_name,
            )

    def _process_response(self, query: str, response: Dict) -> None:
        assistant_reply = response.get("response_to_user") or "Handing off your request..."
        print(f"🤖 Bot: {assistant_reply}")

        handoff_agent = response.get("handoff_agent") or ""
        if handoff_agent:
            source_module = response.get("active_module") or "router"
            print(f"↪ Handoff requested to {handoff_agent} (from {source_module}).")

        # Track minimal history for the next turn.
        self.history.messages.append(
            {
                "user_input": query,
                "response_to_user": assistant_reply,
                "active_module": response.get("active_module", ""),
            }
        )

    def _announce_active_agent(self) -> None:
        label = self.chatbot.active_module_name or "background"
        print(f"\n🎯 Active agent: {label}")


if __name__ == "__main__":
    ResearchCLI().run()


