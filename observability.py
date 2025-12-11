from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from typing import Dict, Optional

from dotenv import load_dotenv

load_dotenv(override=True)

try:
    from langfuse import get_client, propagate_attributes
    from openinference.instrumentation.dspy import DSPyInstrumentor
except ImportError:  # pragma: no cover - optional observability
    get_client = None
    propagate_attributes = None
    DSPyInstrumentor = None


LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")

if LANGFUSE_PUBLIC_KEY:
    os.environ["LANGFUSE_PUBLIC_KEY"] = LANGFUSE_PUBLIC_KEY
if LANGFUSE_SECRET_KEY:
    os.environ["LANGFUSE_SECRET_KEY"] = LANGFUSE_SECRET_KEY
if LANGFUSE_HOST:
    os.environ["LANGFUSE_HOST"] = LANGFUSE_HOST
    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"{LANGFUSE_HOST}/ingestion/otel"
    os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = f"authorization=Bearer {LANGFUSE_SECRET_KEY}"
    os.environ["OTEL_EXPORTER_OTLP_TIMEOUT"] = "3600"

_langfuse_client = None
_dspy_instrumented = False
_auth_reported = False


def _env_configured() -> bool:
    return bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY and LANGFUSE_HOST)


def initialize_langfuse():
    global _langfuse_client, _dspy_instrumented, _auth_reported

    if not (_env_configured() and get_client):
        if not _auth_reported:
            print("⚠️  Langfuse env not set or package missing; tracing disabled.")
            _auth_reported = True
        return None

    if _langfuse_client is None:
        try:
            _langfuse_client = get_client()
        except Exception as exc:
            if not _auth_reported:
                print(f"⚠️  Unable to init Langfuse ({exc}); skipping tracing.")
                _auth_reported = True
            _langfuse_client = None
            return None

    if not _auth_reported and _langfuse_client is not None:
        try:
            if _langfuse_client.auth_check():
                print("✅ Langfuse client authenticated.")
            else:
                print("❌ Langfuse auth failed; check env vars.")
        except Exception as exc:  # pragma: no cover
            print(f"⚠️  Langfuse auth check failed ({exc}); continuing without tracing.")
            _langfuse_client = None
        finally:
            _auth_reported = True

    if _langfuse_client is not None and not _dspy_instrumented and DSPyInstrumentor:
        DSPyInstrumentor().instrument()
        _dspy_instrumented = True

    return _langfuse_client


@contextmanager
def langfuse_tracing(
    *,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    lm_model: Optional[str] = None,
    metadata: Optional[Dict[str, str]] = None,
    version: Optional[str] = None,
    tags: Optional[list[str]] = None,
):
    client = initialize_langfuse()

    propagation_kwargs = {}
    if user_id:
        propagation_kwargs["user_id"] = user_id
    if session_id:
        propagation_kwargs["session_id"] = session_id
    if lm_model:
        propagation_kwargs.setdefault("metadata", {})["lm_model"] = str(lm_model)
    if metadata:
        propagation_kwargs.setdefault("metadata", {}).update({k: str(v) for k, v in metadata.items()})
    if version:
        propagation_kwargs["version"] = version
    if tags:
        propagation_kwargs["tags"] = [str(tag) for tag in tags]

    if not propagation_kwargs or client is None or propagate_attributes is None:
        with nullcontext():
            yield
    else:
        with propagate_attributes(**propagation_kwargs):
            yield


