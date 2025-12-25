from __future__ import annotations
import json
import os
from typing import Dict
import dspy
from dotenv import load_dotenv
from agents.main import TopLevelModule
from observability import langfuse_tracing

load_dotenv(override=True)
gemini_config = dspy.LM("gemini/gemini-2.5-flash-lite", api_key=os.getenv("GOOGLE_API_KEY"), temperature=0, reasoning_effort="low")
ollama_config = dspy.LM("ollama/gpt-oss:20b", api_base=os.getenv("OLLAMA_API_BASE"), temperature=0)

dspy.configure(lm=gemini_config)

class ResearchCLI:
    """Simple CLI loop for multi-turn research conversations."""

    EXIT_KEYWORDS = {"exit", "quit", "bye", "goodbye", "close", "stop"}

    def __init__(self):
        self.chatbot = TopLevelModule()
        self.history = dspy.History(messages=[])
        self.user_id = os.getenv("USER_ID") or "research-cli"
        self.session_id = os.getenv("SESSION_ID", "research-cli")
        self.model_name = "gemini/gemini-2.5-flash-lite"

        # Ensure the JSONL log file exists so downstream tooling can rely on it.
        if not os.path.exists("data.jsonl"):
            with open("data.jsonl", "w", encoding="utf-8") as f:
                f.write("")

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

        # Persist turn data to JSONL for offline analysis.
        try:
            user_input_history = [m.get("user_input", "") for m in self.history.messages]
            record = {
                "session_id": self.session_id,
                "user_input_history": user_input_history,
                "response_to_user": assistant_reply,
                "handoff_agent": handoff_agent,
            }
            with open("data.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            # Logging failures should never crash the CLI.
            pass

    def _announce_active_agent(self) -> None:
        label = self.chatbot.active_module_name or "none"
        print(f"\n🎯 Active agent: {label}")


if __name__ == "__main__":
    ResearchCLI().run()


