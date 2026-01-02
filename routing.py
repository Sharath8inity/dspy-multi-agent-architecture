from typing import Any, Callable, Dict, Optional, Tuple, Union
import inspect
import re
import dspy

HANDOFF_TO_MODULE = {
    "catchall": "catchall",
    "catchallagent": "catchall",
    "catchallmodule": "catchall",
    "food": "food",
    "foodagent": "food",
    "foodmodule": "food",
    "literature": "literature",
    "literatureagent": "literature",
    "literaturemodule": "literature",
    "news": "news",
    "newsagent": "news",
    "newsmodule": "news",
}

_PREFERRED_START_ORDER: Tuple[str, ...] = ("food", "literature", "news", "catchall")

_HANDOFF_NORMALIZER = re.compile(r"[^a-z]")

def _pick_initial_module(modules: Dict[str, dspy.Module]) -> str:
    """Prefer specialist agents before falling back to catchall."""

    for name in _PREFERRED_START_ORDER:
        if name in modules:
            return name
    return next(iter(modules.keys()))

def map_handoff_agent(handoff_agent: str) -> Optional[str]:
    """Translate a handoff token emitted by a sub-agent to a module key."""
    handoff_agent = (handoff_agent or "").strip()
    if not handoff_agent:
        return None
    normalized = _HANDOFF_NORMALIZER.sub("", handoff_agent.lower())
    if not normalized:
        return None
    target = HANDOFF_TO_MODULE.get(normalized)
    if target:
        return target
    if normalized in HANDOFF_TO_MODULE.values():
        return normalized
    return None

def _module_accepts_context(module: dspy.Module) -> bool:
    """Return True if the module's forward method accepts a context parameter."""
    forward = getattr(module, "forward", None)
    if not callable(forward):
        return False
    try:
        signature = inspect.signature(forward)
    except (ValueError, TypeError):
        return False
    return "context" in signature.parameters

ContextEntry = Union[Any, Callable[[], Any]]

def route_with_handoff(
    *,
    user_input: str,
    history: Optional[dspy.History],
    modules: Dict[str, dspy.Module],
    active_module_name: Optional[str],
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Invoke the current module once; if it requests a handoff, invoke the target module."""

    if not modules:
        raise ValueError("route_with_handoff requires at least one module to route to.")

    def _call_module(target_name: str) -> Tuple[str, dspy.Prediction]:
        module = modules[target_name]
        kwargs: Dict[str, Any] = {"user_input": user_input, "history": history}
        prediction = module(**kwargs)
        return target_name, prediction

    if active_module_name and active_module_name not in modules:
        active_module_name = None

    current_module = (
        active_module_name
        or _pick_initial_module(modules)
    )

    current_module, prediction = _call_module(current_module)

    handoff_origin = ""
    requested_handoff = map_handoff_agent(getattr(prediction, "handoff_agent", ""))
    has_valid_handoff = (
        requested_handoff and requested_handoff in modules and requested_handoff != current_module
    )
    if has_valid_handoff:
        handoff_origin = current_module
        current_module, prediction = _call_module(requested_handoff)

    response_text = getattr(prediction, "response_to_user", "")

    continuation_flag = not bool(handoff_origin)
    history_messages = getattr(history, "messages", None)
    is_first_turn = history is None or not history_messages

    result = {
        "response_to_user": response_text,
        "continuation": "" if is_first_turn else continuation_flag,
    }

    if response_text:
        updated_module = current_module
    elif handoff_origin:
        updated_module = requested_handoff or active_module_name
    else:
        updated_module = active_module_name

    return result, updated_module