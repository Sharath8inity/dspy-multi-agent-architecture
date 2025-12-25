import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from exa_py import Exa
from wolframclient.evaluation import WolframLanguageSession
from wolframclient.language import wlexpr

load_dotenv(override=True)


def web_search_tool(query: str) -> dict:
    """Search the web using Exa API."""
    api_key = os.getenv("EXA_API_KEY")
    if not api_key:
        raise ValueError("EXA_API_KEY environment variable is not set")

    exa = Exa(api_key=api_key)
    result = exa.search_and_contents(
        query,
        livecrawl="never",
        num_results=3,
        text={"max_characters": 1000},
        type="auto",
    )
    return {"results": result}


def _resolve_wolfram_kernel_path() -> Optional[str]:
    """Return an explicit kernel path if available."""
    env_path = os.getenv("WOLFRAM_KERNEL_PATH")
    candidates = [env_path] if env_path else []

    # Common Windows installation paths (include SystemFiles binary path per Wolfram docs).
    candidates.extend(
        [
            r"C:\Program Files\Wolfram Research\Wolfram\14.3\WolframKernel.exe",
            r"C:\Program Files\Wolfram Research\Wolfram\14.3\SystemFiles\Kernel\Binaries\Windows-x86-64\WolframKernel.exe",
            r"C:\Program Files\Wolfram Research\Wolfram\14.2\WolframKernel.exe",
            r"C:\Program Files\Wolfram Research\Wolfram\14.2\SystemFiles\Kernel\Binaries\Windows-x86-64\WolframKernel.exe",
        ]
    )

    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def evaluate_wolfram_expression(expression: str, *, timeout: Optional[int] = 30) -> Dict[str, Any]:
    """
    Evaluate a Wolfram Language expression via Wolfram Client and return the raw result.

    Set WOLFRAM_KERNEL_PATH if the Wolfram Language kernel is not on PATH. On Windows installs without WSL,
    pointing to SystemFiles\\Kernel\\Binaries\\Windows-x86-64\\WolframKernel.exe often works.
    """

    kernel_path = _resolve_wolfram_kernel_path()
    session_kwargs: Dict[str, Any] = {}
    if kernel_path:
        session_kwargs["kernel_path"] = kernel_path
    if timeout is not None:
        session_kwargs["timeout"] = timeout

    try:
        with WolframLanguageSession(**session_kwargs) as session:
            result = session.evaluate(wlexpr(expression))
    except Exception as exc:
        hint = (
            " Set WOLFRAM_KERNEL_PATH to your WolframKernel.exe (e.g., "
            r"C:\Program Files\Wolfram Research\Wolfram\14.3\SystemFiles\Kernel\Binaries\Windows-x86-64\WolframKernel.exe)."
        )
        raise RuntimeError(f"Failed to evaluate expression via Wolfram Language: {exc}.{hint}") from exc

    return {"result": result}