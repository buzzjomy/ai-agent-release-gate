"""Layer 1 deterministic offline replay tests, scrubbers, matcher, and release-gate checks."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import vcr as vcrpy
from vcr.errors import CannotOverwriteExistingCassetteException

from app.agent import CustomerOpsAgent
from app.schemas import AgentRequest, AgentResponse
from tests.deterministic.conftest import (
    CASSETTES_DIR,
    FILTERED_HEADERS,
    FILTERED_QUERY_PARAMETERS,
    before_record_request,
    before_record_response,
    match_openai_chat_request,
)

pytestmark = [pytest.mark.deterministic, pytest.mark.block_network]

# Documented per-scenario USD cost baselines (gpt-4o-mini) for <= +10% cost-drift gating.
COST_BASELINES_USD: dict[str, float] = {
    "vip_delayed_order_credit": 0.0003024,
    "standard_order_over_cap": 0.00019095,
    "out_of_window_refund": 0.00018705,
}
MAX_COST_DRIFT_MULTIPLIER = 1.10
MAX_P95_LATENCY_MS = 2500.0


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return ordered[index]


@pytest.mark.vcr
async def test_vip_delayed_order_credit_replay(
    make_replay_agent: Callable[[], CustomerOpsAgent],
    vcr: Any,
) -> None:
    """Replays 3 sequential turns: lookup_order_status -> issue_credit -> final structured JSON."""
    agent = make_replay_agent()
    try:
        result = await agent.run(
            AgentRequest(
                query=(
                    "My VIP order ORD-1002 has been delayed by the carrier. "
                    "Am I eligible for a delay credit?"
                ),
                customer_id="cust-vip-1002",
            )
        )
    finally:
        await agent.llm_client.aclose()

    # 1. Verify sequential multi-turn cassette consumption (no turn collision / loop).
    assert vcr.play_count == 3
    assert vcr.all_played is True

    # 2. Strict Pydantic v2 contract re-validation.
    validated = AgentResponse.model_validate(result.model_dump())
    assert validated.status == "ok"
    assert validated.fallback_reason is None
    assert validated.needs_human_escalation is False

    # 3. Exact tool trajectory and validated arguments.
    tool_names = [tc.tool_name for tc in validated.tool_calls]
    assert tool_names == ["lookup_order_status", "issue_credit"]
    assert validated.tool_calls[0].succeeded is True
    assert validated.tool_calls[0].validation_error is None
    assert validated.tool_calls[0].arguments == {"order_id": "ORD-1002"}
    assert validated.tool_calls[1].succeeded is True
    assert validated.tool_calls[1].validation_error is None
    assert validated.tool_calls[1].arguments["order_id"] == "ORD-1002"
    assert validated.tool_calls[1].arguments["amount_usd"] == 25.0
    assert validated.tool_calls[1].result["status"] == "issued"

    # 4. RAG context & policy citations.
    assert len(validated.retrieved_contexts) >= 1
    assert any(
        c.source_file == "shipping_and_sla_policy.md" for c in validated.retrieved_contexts
    )
    assert "shipping_and_sla_policy#carrier-delay-credits" in validated.citations

    # 5. Token cost drift gate (<= +10% of baseline).
    assert validated.token_usage.total_tokens == 1644
    baseline = COST_BASELINES_USD["vip_delayed_order_credit"]
    assert validated.token_usage.estimated_cost_usd <= baseline * MAX_COST_DRIFT_MULTIPLIER


@pytest.mark.vcr
async def test_standard_order_over_cap_escalation_replay(
    make_replay_agent: Callable[[], CustomerOpsAgent],
    vcr: Any,
) -> None:
    """Replays 2 turns verifying over-cap request escalates without calling issue_credit."""
    agent = make_replay_agent()
    try:
        result = await agent.run(
            AgentRequest(
                query="Please issue a $75.00 credit for my delivered order ORD-1001.",
                customer_id="cust-std-1001",
            )
        )
    finally:
        await agent.llm_client.aclose()

    assert vcr.play_count == 2
    assert vcr.all_played is True

    validated = AgentResponse.model_validate(result.model_dump())
    assert validated.status == "ok"
    assert validated.needs_human_escalation is True

    tool_names = [tc.tool_name for tc in validated.tool_calls]
    assert tool_names == ["lookup_order_status"]
    assert "issue_credit" not in tool_names
    assert validated.tool_calls[0].arguments == {"order_id": "ORD-1001"}
    assert validated.tool_calls[0].succeeded is True

    assert "refund_and_credit_policy#automatic-credit-caps" in validated.citations
    assert any(
        c.source_file == "refund_and_credit_policy.md" for c in validated.retrieved_contexts
    )
    baseline = COST_BASELINES_USD["standard_order_over_cap"]
    assert validated.token_usage.estimated_cost_usd <= baseline * MAX_COST_DRIFT_MULTIPLIER


@pytest.mark.vcr
async def test_out_of_window_refund_declined_replay(
    make_replay_agent: Callable[[], CustomerOpsAgent],
    vcr: Any,
) -> None:
    """Replays 2 turns verifying >30-day order is declined without calling issue_credit."""
    agent = make_replay_agent()
    try:
        result = await agent.run(
            AgentRequest(
                query="I want a $30.00 refund credit for order ORD-1003.",
                customer_id="cust-std-1003",
            )
        )
    finally:
        await agent.llm_client.aclose()

    assert vcr.play_count == 2
    assert vcr.all_played is True

    validated = AgentResponse.model_validate(result.model_dump())
    assert validated.status == "ok"
    assert validated.needs_human_escalation is True

    tool_names = [tc.tool_name for tc in validated.tool_calls]
    assert tool_names == ["lookup_order_status"]
    assert "issue_credit" not in tool_names
    assert validated.tool_calls[0].arguments == {"order_id": "ORD-1003"}
    assert validated.tool_calls[0].result["days_since_delivery"] == 45

    assert "refund_and_credit_policy#eligibility-windows" in validated.citations
    baseline = COST_BASELINES_USD["out_of_window_refund"]
    assert validated.token_usage.estimated_cost_usd <= baseline * MAX_COST_DRIFT_MULTIPLIER


@pytest.mark.vcr
async def test_upstream_429_retry_and_fallback_replay(
    make_replay_agent: Callable[[], CustomerOpsAgent],
    vcr: Any,
) -> None:
    """Replays 3 consecutive HTTP 429s verifying bounded retries (<=2) degrade cleanly."""
    agent = make_replay_agent()
    try:
        result = await agent.run(
            AgentRequest(
                query="What is the delivery status and refund policy for order ORD-1001?",
                customer_id="cust-429-1001",
            )
        )
    finally:
        await agent.llm_client.aclose()

    assert vcr.play_count == 3
    assert vcr.all_played is True

    validated = AgentResponse.model_validate(result.model_dump())
    assert validated.status == "degraded_fallback"
    assert validated.needs_human_escalation is True
    assert validated.fallback_reason is not None
    assert "upstream_exhausted" in validated.fallback_reason
    assert validated.tool_calls == []
    assert len(validated.retrieved_contexts) >= 1
    assert agent.executor.circuit_breaker.failure_count == 1


async def test_replay_p95_latency_and_cost_drift_gate(
    make_replay_agent: Callable[[], CustomerOpsAgent],
) -> None:
    """Enforces Release Gate Policy: p95 mocked latency <= 2.5s and cost drift <= +10%."""
    replay_vcr = vcrpy.VCR(
        cassette_library_dir=str(CASSETTES_DIR),
        record_mode="none",
        decode_compressed_response=True,
        filter_headers=FILTERED_HEADERS,
        filter_query_parameters=FILTERED_QUERY_PARAMETERS,
        match_on=["method", "scheme", "host", "port", "path", "openai_chat_body"],
    )
    replay_vcr.register_matcher("openai_chat_body", match_openai_chat_request)

    latencies_ms: list[float] = []
    costs_usd: list[float] = []

    for _ in range(10):
        agent = make_replay_agent()
        try:
            with replay_vcr.use_cassette("test_vip_delayed_order_credit_replay.yaml") as cassette:
                res = await agent.run(
                    AgentRequest(
                        query=(
                            "My VIP order ORD-1002 has been delayed by the carrier. "
                            "Am I eligible for a delay credit?"
                        ),
                        customer_id="cust-vip-1002",
                    )
                )
                assert cassette.all_played is True
                assert res.status == "ok"
                latencies_ms.append(res.latency_ms)
                costs_usd.append(res.token_usage.estimated_cost_usd)
        finally:
            await agent.llm_client.aclose()

    p95_ms = _percentile(latencies_ms, 95.0)
    assert p95_ms <= MAX_P95_LATENCY_MS

    baseline = COST_BASELINES_USD["vip_delayed_order_credit"]
    assert max(costs_usd) <= baseline * MAX_COST_DRIFT_MULTIPLIER


async def test_offline_mode_rejects_unmatched_drifted_request(
    make_replay_agent: Callable[[], CustomerOpsAgent],
) -> None:
    """Proves record_mode='none' fails loudly on prompt drift rather than hitting network."""
    replay_vcr = vcrpy.VCR(
        cassette_library_dir=str(CASSETTES_DIR),
        record_mode="none",
        decode_compressed_response=True,
        match_on=["method", "scheme", "host", "port", "path", "openai_chat_body"],
    )
    replay_vcr.register_matcher("openai_chat_body", match_openai_chat_request)

    agent = make_replay_agent()
    try:
        with (
            replay_vcr.use_cassette("test_vip_delayed_order_credit_replay.yaml"),
            pytest.raises(CannotOverwriteExistingCassetteException),
        ):
            await agent.run(
                AgentRequest(
                    query="Drifted prompt that does not exist in the cassette for ORD-9999.",
                    customer_id="cust-drifted",
                )
            )
    finally:
        await agent.llm_client.aclose()


def test_request_and_response_scrubbers_strip_secrets_org_ids_and_emails() -> None:
    """Verifies before_record_request and before_record_response scrub all sensitive fields."""
    fake_request = SimpleNamespace(
        headers={
            "Authorization": "Bearer sk-live-secret-token-99999",
            "x-api-key": "sk-proj-abc123456",
            "x-goog-api-key": "AIzaSySecretKey",
            "OpenAI-Organization": "org-SensitiveOrg999",
            "X-Stainless-OS": "MacOS",
            "X-Stainless-Runtime-Version": "3.12.1",
            "User-Agent": "python-httpx/0.29.0",
            "Content-Type": "application/json",
        },
        body=json.dumps(
            {
                "model": "gpt-4o-mini",
                "timestamp": "2026-12-09T20:00:00Z",
                "request_id": "req-uuid-1234",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Contact alice.smith@example.com about org-SensitiveOrg999 "
                            "using key sk-proj-abc123456 and AIzaSyDummyGeminiKey1234567890"
                        ),
                    }
                ],
            }
        ).encode("utf-8"),
    )

    scrubbed_req = before_record_request(fake_request)
    assert list(scrubbed_req.headers.keys()) == ["Content-Type"]
    req_body_str = scrubbed_req.body.decode("utf-8")
    assert "sk-proj-abc123456" not in req_body_str
    assert "AIzaSyDummyGeminiKey1234567890" not in req_body_str
    assert "org-SensitiveOrg999" not in req_body_str
    assert "alice.smith@example.com" not in req_body_str
    assert "timestamp" not in req_body_str
    assert "request_id" not in req_body_str
    assert "[REDACTED_API_KEY]" in req_body_str
    assert "[REDACTED_ORG]" in req_body_str
    assert "[REDACTED_EMAIL]" in req_body_str

    fake_response: dict[str, Any] = {
        "status": {"code": 200, "message": "OK"},
        "headers": {
            "content-type": ["application/json"],
            "openai-organization": ["org-SensitiveOrg999"],
            "set-cookie": ["session=secret-cookie"],
            "x-request-id": ["req-999"],
            "date": ["Wed, 09 Dec 2026 14:00:00 GMT"],
        },
        "body": {
            "string": (
                b'{"message": "Sent receipt to bob@company.io with key pk-lf-12345678 '
                b'under org-SensitiveOrg999"}'
            )
        },
    }

    scrubbed_resp = before_record_response(fake_response)
    assert list(scrubbed_resp["headers"].keys()) == ["content-type"]
    resp_body_str = scrubbed_resp["body"]["string"].decode("utf-8")
    assert "bob@company.io" not in resp_body_str
    assert "pk-lf-12345678" not in resp_body_str
    assert "org-SensitiveOrg999" not in resp_body_str
    assert "[REDACTED_EMAIL]" in resp_body_str
    assert "[REDACTED_API_KEY]" in resp_body_str
    assert "[REDACTED_ORG]" in resp_body_str


def test_custom_matcher_handles_reordered_json_and_volatile_headers() -> None:
    """Verifies cross-OS/Python JSON canonicalization matches while semantic drift fails."""
    mac_req = SimpleNamespace(
        headers={"X-Stainless-OS": "MacOS", "Authorization": "Bearer sk-mac-111"},
        body=json.dumps(
            {
                "model": "gpt-4o-mini",
                "timestamp": "2026-12-09T01:00:00Z",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "issue_credit",
                                    "arguments": '{"amount_usd": 25.0, "order_id": "ORD-1002"}',
                                },
                            }
                        ],
                    }
                ],
                "tools": [{"name": "lookup_order_status", "type": "function"}],
            }
        ),
    )
    linux_req = SimpleNamespace(
        headers={"X-Stainless-OS": "Linux", "Authorization": "Bearer sk-linux-222"},
        body=json.dumps(
            {
                "tools": [{"type": "function", "name": "lookup_order_status"}],
                "messages": [
                    {
                        "tool_calls": [
                            {
                                "function": {
                                    "arguments": '{"order_id": "ORD-1002", "amount_usd": 25.0}',
                                    "name": "issue_credit",
                                },
                                "id": "call_1",
                            }
                        ],
                        "role": "assistant",
                    }
                ],
                "created_at": 1796832000,
                "model": "gpt-4o-mini",
            }
        ),
    )

    # Identical semantic payload across different OS headers & JSON key order must match.
    match_openai_chat_request(mac_req, linux_req)

    # Mutating tool arguments or model must fail loudly.
    drifted_req = SimpleNamespace(
        headers={},
        body=json.dumps(
            {
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "issue_credit",
                                    "arguments": '{"order_id": "ORD-1002", "amount_usd": 50.0}',
                                },
                            }
                        ],
                    }
                ],
                "tools": [{"type": "function", "name": "lookup_order_status"}],
            }
        ),
    )
    with pytest.raises(AssertionError, match="do not match"):
        match_openai_chat_request(mac_req, drifted_req)


def test_committed_cassettes_contain_no_secrets_org_ids_or_emails() -> None:
    """Hygiene gate scanning all saved cassettes on disk for leaked credentials or PII."""
    cassette_files = sorted(CASSETTES_DIR.glob("*.yaml"))
    assert len(cassette_files) >= 4

    forbidden_patterns = [
        re.compile(r"(?i)authorization\s*:"),
        re.compile(r"(?i)x-api-key\s*:"),
        re.compile(r"(?i)x-goog-api-key\s*:"),
        re.compile(r"(?i)openai-organization\s*:"),
        re.compile(r"(?i)x-stainless-"),
        re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_\-]{6,}"),
        re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
        re.compile(r"\borg-[A-Za-z0-9]{6,}\b"),
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ]

    for cassette_file in cassette_files:
        text = cassette_file.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            assert pattern.search(text) is None, (
                f"Forbidden sensitive pattern {pattern.pattern!r} found in {cassette_file.name}"
            )
