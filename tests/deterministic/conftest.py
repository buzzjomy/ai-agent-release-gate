"""VCR.py / pytest-recording configuration, custom JSON matcher, and scrubbers."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from app.agent import (
    CustomerOpsAgent,
    MarkdownPolicyRetriever,
    OpenAICompatibleLLMClient,
    ToolRegistry,
)
from app.resilience import ResilienceConfig, ResilientExecutor
from app.schemas import DEFAULT_POLICIES_DIR

CASSETTES_DIR = Path(__file__).resolve().parent / "cassettes"

# Sensitive headers stripped by VCR filter_headers and before_record hooks.
FILTERED_HEADERS: list[str] = [
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "api-key",
    "openai-organization",
    "openai-project",
    "cookie",
    "set-cookie",
    "x-session-token",
]

FILTERED_QUERY_PARAMETERS: list[str] = [
    "api_key",
    "key",
    "token",
    "access_token",
]

# Volatile / telemetry headers dropped from recorded requests so cassettes stay clean across OSes.
VOLATILE_REQUEST_HEADER_PREFIXES: tuple[str, ...] = ("x-stainless-",)
VOLATILE_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "openai-organization",
        "openai-project",
        "cookie",
        "x-session-token",
        "x-request-id",
        "date",
        "user-agent",
        "accept-encoding",
        "content-length",
        "connection",
        "host",
    }
)
VOLATILE_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "set-cookie",
        "openai-organization",
        "openai-project",
        "x-request-id",
        "cf-ray",
        "date",
        "x-session-token",
    }
)

# Volatile JSON keys ignored during parsed-JSON matching and stripped before recording.
VOLATILE_BODY_KEYS: frozenset[str] = frozenset(
    {
        "timestamp",
        "created_at",
        "request_id",
        "session_id",
    }
)

_API_KEY_PATTERN = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-]{8,}|(?:sk|pk)(?:-[A-Za-z0-9_]+)+|AIza[0-9A-Za-z_\-]{20,})"
)
_ORG_ID_PATTERN = re.compile(r"\borg-[A-Za-z0-9]{6,}\b")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


def scrub_text(text: str) -> str:
    """Redact API keys, bearer tokens, OpenAI org IDs, and email addresses from text."""
    scrubbed = _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    scrubbed = _ORG_ID_PATTERN.sub("[REDACTED_ORG]", scrubbed)
    scrubbed = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", scrubbed)
    return scrubbed


def _strip_volatile_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            key: _strip_volatile_keys(val)
            for key, val in obj.items()
            if key not in VOLATILE_BODY_KEYS
        }
    if isinstance(obj, list):
        return [_strip_volatile_keys(item) for item in obj]
    return obj


def canonicalize_chat_payload(payload: Any) -> Any:
    """Recursively normalize parsed OpenAI chat payloads independent of OS/Python key order."""
    if isinstance(payload, dict):
        normalized: dict[str, Any] = {}
        for key in sorted(payload.keys()):
            if key in VOLATILE_BODY_KEYS:
                continue
            val = payload[key]
            # Parse nested JSON strings (e.g. tool call arguments & tool JSON outputs) so key
            # ordering differences across Python/OS runs never break cassette matching.
            if key in {"arguments", "content"} and isinstance(val, str):
                stripped = val.strip()
                if stripped.startswith("{") and stripped.endswith("}"):
                    try:
                        nested = json.loads(stripped)
                    except ValueError:
                        normalized[key] = scrub_text(val)
                    else:
                        normalized[key] = canonicalize_chat_payload(nested)
                    continue
                normalized[key] = scrub_text(val)
            else:
                normalized[key] = canonicalize_chat_payload(val)
        return normalized
    if isinstance(payload, list):
        return [canonicalize_chat_payload(item) for item in payload]
    if isinstance(payload, str):
        return scrub_text(payload)
    return payload


def _decode_body(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, bytes):
        return body.decode("utf-8", errors="replace")
    return str(body)


def match_openai_chat_request(r1: Any, r2: Any) -> None:
    """Custom VCR matcher comparing parsed, canonicalized JSON chat payloads (ignoring headers)."""
    raw1 = _decode_body(getattr(r1, "body", None))
    raw2 = _decode_body(getattr(r2, "body", None))

    try:
        parsed1 = json.loads(raw1) if raw1 else {}
        parsed2 = json.loads(raw2) if raw2 else {}
    except ValueError as exc:
        if scrub_text(raw1) != scrub_text(raw2):
            raise AssertionError(f"Non-JSON request bodies differ: {exc}") from exc
        return

    canon1 = canonicalize_chat_payload(parsed1)
    canon2 = canonicalize_chat_payload(parsed2)

    if canon1 != canon2:
        diff1 = json.dumps(canon1, sort_keys=True, indent=2)
        diff2 = json.dumps(canon2, sort_keys=True, indent=2)
        raise AssertionError(
            "OpenAI chat request JSON payloads do not match.\n"
            f"Actual:\n{diff1}\n\nRecorded:\n{diff2}"
        )


def before_record_request(request: Any) -> Any:
    """Scrub secrets, org IDs, emails, and volatile telemetry headers/fields before recording."""
    # Remove volatile & sensitive headers (including X-Stainless-*).
    if hasattr(request, "headers") and request.headers is not None:
        keys_to_remove = [
            key
            for key in list(request.headers.keys())
            if key.lower() in VOLATILE_REQUEST_HEADERS
            or key.lower().startswith(VOLATILE_REQUEST_HEADER_PREFIXES)
        ]
        for key in keys_to_remove:
            del request.headers[key]

    # Scrub body text and strip volatile JSON fields while keeping clean canonical JSON.
    raw_body = _decode_body(getattr(request, "body", None))
    if raw_body:
        try:
            parsed = json.loads(raw_body)
        except ValueError:
            scrubbed = scrub_text(raw_body)
            request.body = (
                scrubbed.encode("utf-8") if isinstance(request.body, bytes) else scrubbed
            )
        else:
            cleaned = _strip_volatile_keys(parsed)
            serialized = scrub_text(json.dumps(cleaned, sort_keys=True))
            request.body = (
                serialized.encode("utf-8") if isinstance(request.body, bytes) else serialized
            )

    return request


def before_record_response(response: dict[str, Any]) -> dict[str, Any]:
    """Scrub secrets, org IDs, sensitive headers, and emails from recorded responses."""
    cleaned = copy.deepcopy(response)

    headers = cleaned.get("headers")
    if isinstance(headers, dict):
        for key in list(headers.keys()):
            if key.lower() in VOLATILE_RESPONSE_HEADERS:
                del headers[key]
            else:
                val = headers[key]
                if isinstance(val, list):
                    headers[key] = [scrub_text(str(item)) for item in val]
                elif isinstance(val, str):
                    headers[key] = scrub_text(val)

    body = cleaned.get("body")
    if isinstance(body, dict) and "string" in body:
        raw = body["string"]
        if isinstance(raw, bytes):
            body["string"] = scrub_text(raw.decode("utf-8", errors="replace")).encode("utf-8")
        elif isinstance(raw, str):
            body["string"] = scrub_text(raw)

    return cleaned


def pytest_recording_configure(config: pytest.Config, vcr: Any) -> None:
    """Register the OS/Python-independent parsed-JSON chat matcher with pytest-recording."""
    _ = config
    vcr.register_matcher("openai_chat_body", match_openai_chat_request)


@pytest.fixture(scope="module")
def vcr_cassette_dir() -> str:
    """Store all Layer 1 cassettes directly under tests/deterministic/cassettes/."""
    return str(CASSETTES_DIR)


@pytest.fixture
def vcr_config(record_mode: str) -> dict[str, Any]:
    """Offline-first VCR configuration with full request/response scrubbing and decompression."""
    return {
        "record_mode": record_mode,
        "decode_compressed_response": True,
        "filter_headers": FILTERED_HEADERS,
        "filter_query_parameters": FILTERED_QUERY_PARAMETERS,
        "before_record_request": before_record_request,
        "before_record_response": before_record_response,
        "match_on": ["method", "scheme", "host", "port", "path", "openai_chat_body"],
    }


@pytest.fixture
def make_replay_agent() -> Callable[[], CustomerOpsAgent]:
    """Factory building a real CustomerOpsAgent wired to OpenAICompatibleLLMClient (httpx)."""

    def _factory() -> CustomerOpsAgent:
        async def no_sleep(_delay: float) -> None:
            return None

        llm_client = OpenAICompatibleLLMClient(
            base_url="https://api.openai.com/v1",
            api_key="sk-offline-replay-placeholder",
            model="gpt-4o-mini",
            timeout_seconds=3.0,
        )
        executor = ResilientExecutor(
            config=ResilienceConfig(
                max_retries=2,
                timeout_seconds=3.0,
                total_timeout_seconds=8.0,
                base_backoff_seconds=0.0,
                jitter_ratio=0.0,
                failure_threshold=3,
                recovery_timeout_seconds=15.0,
            ),
            sleep_fn=no_sleep,
        )
        return CustomerOpsAgent(
            llm_client=llm_client,
            retriever=MarkdownPolicyRetriever(DEFAULT_POLICIES_DIR),
            tool_registry=ToolRegistry(),
            executor=executor,
        )

    return _factory
