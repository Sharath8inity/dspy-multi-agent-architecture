from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import dspy


def route_with_handoff(
    *,
    user_input: str,
    history: Optional[dspy.History],
    modules: Dict[str, dspy.Module],
    active_module_name: Optional[str],
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Invoke the current module; if it requests a handoff, invoke the target module once."""

    def _call_module(target_name: str) -> Tuple[str, dspy.Prediction]:
        module = modules[target_name]
        prediction = module(user_input=user_input, history=history)
        return target_name, prediction

    current_module = active_module_name or "food"
    current_module, prediction = _call_module(current_module)

    requested_handoff = (getattr(prediction, "handoff_agent", "") or "").strip()
    if requested_handoff and requested_handoff != current_module:
        if requested_handoff in modules:
            current_module, prediction = _call_module(requested_handoff)
        else:
            # Invalid handoff target; ignore to keep the conversation alive.
            setattr(prediction, "handoff_agent", "")
            requested_handoff = ""

    response_text = getattr(prediction, "response_to_user", "")
    handoff_agent = getattr(prediction, "handoff_agent", "") or ""
    commands = (getattr(prediction, "commands", "") or "").strip()

    continuation = not bool(handoff_agent)

    result = {
        "response_to_user": response_text,
        "continuation": continuation,
        "handoff_agent": handoff_agent,
        "active_module": current_module or "",
    }

    if response_text:
        updated_module = current_module
    else:
        updated_module = active_module_name

    return result, updated_module


