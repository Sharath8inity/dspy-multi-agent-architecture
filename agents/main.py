from __future__ import annotations
from typing import Dict, Optional
import dspy
from agents.sub_agents.catch_all import CatchAllModule
from agents.sub_agents.food import FoodModule
from agents.sub_agents.literature import LiteratureModule
from agents.sub_agents.news import NewsModule
from routing import route_with_handoff


class TopLevelModule(dspy.Module):
    """Top-level router that coordinates the research agents with handoffs."""

    def __init__(self):
        super().__init__()
        # Use module classes (wrapping ReAct over signatures) as the routed agents.
        self.modules: Dict[str, dspy.Module] = {
            "food": FoodModule(),
            "literature": LiteratureModule(),
            "news": NewsModule(),
            "catchall": CatchAllModule(),
        }
        self.active_module_name: Optional[str] = None

    def forward(
        self,
        user_input: str,
        history: Optional[dspy.History] = None,
        active_module_name: Optional[str] = None,
    ):
        """Route the query to a single sub-module based on context and history."""
        # If a specific module is forced, use it; otherwise use the current active module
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
