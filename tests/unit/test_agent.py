"""Offline unit tests for MarkdownPolicyRetriever, tools, CustomerOpsAgent, and FastAPI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent import (
    CustomerOpsAgent,
    LLMClientError,
    LLMToolCall,
    LLMTurnResult,
    MarkdownPolicyRetriever,
    OpenAICompatibleLLMClient,
    ToolRegistry,
    create_app,
)
from app.resilience import (
    ResilienceConfig,
    ResilientExecutor,
    UpstreamRateLimitError,
    UpstreamTransientError,
)
from app.schemas import DEFAULT_POLICIES_DIR, AgentRequest

pytestmark = pytest.mark.unit


class ScriptedLLMClient:
    """Deterministic stub LLM client replaying pre-scripted turns or errors."""

    def __init__(self, script: Sequence[LLMTurnResult | Exception], model: str = "gpt-4o-mini"):
        self._script = list(script)
        self._model = model
        self.calls: list[list[dict[str, Any]]] = []

    @property
    def model(self) -> str:
        return self._model

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMTurnResult:
        self.calls.append(list(messages))
        if not self._script:
            raise AssertionError("ScriptedLLMClient ran out of scripted turns.")
        next_item = self._script.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item

    async def aclose(self) -> None:
        return None


def test_markdown_policy_retriever_loads_and_ranks_local_docs() -> None:
    retriever = MarkdownPolicyRetriever(DEFAULT_POLICIES_DIR)
    assert len(retriever.chunks) >= 6

    delay_chunks = retriever.retrieve("delayed shipment carrier goodwill credit VIP", top_k=2)
    assert len(delay_chunks) == 2
    assert any("shipping_and_sla_policy" in c.doc_id for c in delay_chunks)
    assert all(c.score > 0 for c in delay_chunks)

    # Completely out-of-domain query returns empty retrieved contexts.
    missing_chunks = retriever.retrieve("quantum entanglement thermodynamics", top_k=3)
    assert missing_chunks == []


def test_tool_registry_validates_and_enforces_guardrails() -> None:
    registry = ToolRegistry()
    defs = registry.openai_tool_definitions()
    assert [d["function"]["name"] for d in defs] == ["lookup_order_status", "issue_credit"]

    lookup_ok = registry.execute("lookup_order_status", '{"order_id": "ORD-1002"}')
    assert lookup_ok.succeeded is True
    assert lookup_ok.result["status"] == "delayed"
    assert lookup_ok.result["customer_tier"] == "vip"

    # Malformed order_id rejected via Pydantic v2 without crashing.
    lookup_bad = registry.execute("lookup_order_status", '{"order_id": "bad-id"}')
    assert lookup_bad.succeeded is False
    assert lookup_bad.validation_error is not None

    # Issuing credit within VIP cap succeeds.
    credit_ok = registry.execute(
        "issue_credit",
        {"order_id": "ORD-1002", "amount_usd": 25.0, "reason": "Carrier delay >= 3 days"},
    )
    assert credit_ok.succeeded is True
    assert credit_ok.result["status"] == "issued"
    assert credit_ok.result["credit_id"] == "CRD-0001"

    # Issuing credit above Standard cap ($50) is rejected by business guardrail.
    credit_over_cap = registry.execute(
        "issue_credit",
        {"order_id": "ORD-1001", "amount_usd": 75.0, "reason": "Over standard cap"},
    )
    assert credit_over_cap.succeeded is False
    assert credit_over_cap.result["status"] == "rejected"

    # Issuing credit on order delivered > 30 days ago (ORD-1003) is rejected by guardrail.
    credit_out_of_window = registry.execute(
        "issue_credit",
        {"order_id": "ORD-1003", "amount_usd": 30.0, "reason": "Outside 30-day window"},
    )
    assert credit_out_of_window.succeeded is False
    assert credit_out_of_window.result["status"] == "rejected"

    # Unknown tool is safely captured in trace.
    unknown = registry.execute("delete_database", "{}")
    assert unknown.succeeded is False
    assert unknown.validation_error is not None


async def test_openai_compatible_client_url_normalization_and_error_mapping() -> None:
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        mode = request.headers.get("Authorization", "")
        if "429" in mode:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "rate"})
        if "503" in mode:
            return httpx.Response(503, json={"error": "unavailable"})
        if "400" in mode:
            return httpx.Response(400, json={"error": "bad request"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "answer": "Policy verified.",
                                    "citations": ["refund_and_credit_policy#automatic-credit-caps"],
                                    "confidence": 0.9,
                                    "needs_human_escalation": False,
                                }
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        # Base URL without /v1 (e.g. Toxiproxy http://localhost:8474) normalizes cleanly.
        client_ok = OpenAICompatibleLLMClient(
            base_url="http://localhost:8474",
            api_key="ok-key",
            http_client=http_client,
        )
        assert client_ok.endpoint == "http://localhost:8474/v1/chat/completions"
        turn = await client_ok.complete(messages=[{"role": "user", "content": "hi"}], tools=[])
        assert turn.total_tokens == 150
        assert captured_urls[-1] == "http://localhost:8474/v1/chat/completions"

        # Base URL with /v1 does not double /v1.
        client_429 = OpenAICompatibleLLMClient(
            base_url="https://api.openai.com/v1",
            api_key="key-429",
            http_client=http_client,
        )
        assert client_429.endpoint == "https://api.openai.com/v1/chat/completions"

        # Gemini OpenAI-compatible base URL (/v1beta/openai) resolves without inserting /v1.
        client_gemini = OpenAICompatibleLLMClient(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="ok-gemini-key",
            model="gemini-2.5-flash",
            http_client=http_client,
        )
        assert (
            client_gemini.endpoint
            == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        with pytest.raises(UpstreamRateLimitError) as exc_429:
            await client_429.complete(messages=[], tools=[])
        assert exc_429.value.retry_after_seconds == 1.5

        client_503 = OpenAICompatibleLLMClient(
            base_url="https://api.openai.com/v1",
            api_key="key-503",
            http_client=http_client,
        )
        with pytest.raises(UpstreamTransientError):
            await client_503.complete(messages=[], tools=[])

        client_400 = OpenAICompatibleLLMClient(
            base_url="https://api.openai.com/v1",
            api_key="key-400",
            http_client=http_client,
        )
        with pytest.raises(LLMClientError):
            await client_400.complete(messages=[], tools=[])


async def test_agent_multi_step_rag_and_tool_calling_happy_path() -> None:
    script = [
        LLMTurnResult(
            tool_calls=[
                LLMToolCall(
                    id="call_1",
                    name="lookup_order_status",
                    arguments=json.dumps({"order_id": "ORD-1002"}),
                )
            ],
            prompt_tokens=200,
            completion_tokens=25,
            total_tokens=225,
        ),
        LLMTurnResult(
            tool_calls=[
                LLMToolCall(
                    id="call_2",
                    name="issue_credit",
                    arguments=json.dumps(
                        {
                            "order_id": "ORD-1002",
                            "amount_usd": 25.0,
                            "reason": "VIP order delayed 4 days by carrier",
                        }
                    ),
                )
            ],
            prompt_tokens=280,
            completion_tokens=35,
            total_tokens=315,
        ),
        LLMTurnResult(
            content=json.dumps(
                {
                    "answer": (
                        "Order ORD-1002 has been delayed 4 days. As a VIP customer, "
                        "I issued a $25.00 goodwill credit (CRD-0001)."
                    ),
                    "citations": ["shipping_and_sla_policy#carrier-delay-credits"],
                    "confidence": 0.96,
                    "needs_human_escalation": False,
                }
            ),
            prompt_tokens=340,
            completion_tokens=50,
            total_tokens=390,
        ),
    ]

    agent = CustomerOpsAgent(
        llm_client=ScriptedLLMClient(script),
        retriever=MarkdownPolicyRetriever(DEFAULT_POLICIES_DIR),
        tool_registry=ToolRegistry(),
    )

    response = await agent.run(
        AgentRequest(
            query="My VIP order ORD-1002 is delayed. Can I get a carrier delay credit?",
            customer_id="cust-vip-1",
        )
    )

    assert response.status == "ok"
    assert response.fallback_reason is None
    assert response.needs_human_escalation is False
    assert len(response.retrieved_contexts) >= 1
    assert len(response.retrieval_context_texts) == len(response.retrieved_contexts)
    assert [tc.tool_name for tc in response.tool_calls] == ["lookup_order_status", "issue_credit"]
    assert all(tc.succeeded for tc in response.tool_calls)
    assert response.tool_calls[1].arguments["amount_usd"] == 25.0
    assert response.token_usage.total_tokens == 930
    assert response.token_usage.estimated_cost_usd > 0.0
    assert response.latency_ms >= 0.0


async def test_agent_recovers_from_invalid_tool_args_and_handles_max_steps() -> None:
    # LLM sends invalid tool args on step 1, then produces a valid structured answer on step 2.
    script_invalid_tool = [
        LLMTurnResult(
            tool_calls=[
                LLMToolCall(
                    id="call_bad",
                    name="lookup_order_status",
                    arguments=json.dumps({"order_id": "ambiguous-123"}),
                )
            ],
            prompt_tokens=100,
            completion_tokens=15,
            total_tokens=115,
        ),
        LLMTurnResult(
            content=json.dumps(
                {
                    "answer": "Please provide a valid order ID in the format ORD-XXXX.",
                    "citations": [
                        "refund_and_credit_policy#non-eligible-items-and-verification-rules"
                    ],
                    "confidence": 0.9,
                    "needs_human_escalation": False,
                }
            ),
            prompt_tokens=150,
            completion_tokens=30,
            total_tokens=180,
        ),
    ]
    agent = CustomerOpsAgent(
        llm_client=ScriptedLLMClient(script_invalid_tool),
        retriever=MarkdownPolicyRetriever(DEFAULT_POLICIES_DIR),
    )
    resp = await agent.run(AgentRequest(query="Check my order 123", customer_id="cust-2"))
    assert resp.status == "ok"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].succeeded is False
    assert resp.tool_calls[0].validation_error is not None

    # Step limit stops infinite tool-call loops cleanly.
    infinite_tool_script = [
        LLMTurnResult(
            tool_calls=[
                LLMToolCall(
                    id=f"call_{i}",
                    name="lookup_order_status",
                    arguments=json.dumps({"order_id": "ORD-1001"}),
                )
            ]
        )
        for i in range(3)
    ]
    looping_agent = CustomerOpsAgent(
        llm_client=ScriptedLLMClient(infinite_tool_script),
        retriever=MarkdownPolicyRetriever(DEFAULT_POLICIES_DIR),
    )
    loop_resp = await looping_agent.run(
        AgentRequest(query="Check ORD-1001", customer_id="cust-2", max_steps=2)
    )
    assert loop_resp.status == "degraded_fallback"
    assert loop_resp.needs_human_escalation is True
    assert loop_resp.fallback_reason is not None
    assert "max_steps_exceeded" in loop_resp.fallback_reason


def test_fastapi_endpoints_return_degraded_fallback_and_report_open_circuit() -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    # failure_threshold=1 so the first exhausted call opens the circuit immediately.
    executor = ResilientExecutor(
        config=ResilienceConfig(
            max_retries=2,
            timeout_seconds=1.0,
            total_timeout_seconds=4.0,
            base_backoff_seconds=0.0,
            jitter_ratio=0.0,
            failure_threshold=1,
            recovery_timeout_seconds=30.0,
        ),
        sleep_fn=no_sleep,
    )
    scripted_429s = [UpstreamRateLimitError("429") for _ in range(3)]
    agent = CustomerOpsAgent(
        llm_client=ScriptedLLMClient(scripted_429s),
        retriever=MarkdownPolicyRetriever(DEFAULT_POLICIES_DIR),
        executor=executor,
    )

    api = create_app(agent=agent)
    with TestClient(api) as client:
        health_before = client.get("/health")
        assert health_before.status_code == 200
        assert health_before.json()["status"] == "ok"
        assert health_before.json()["circuit_state"] == "closed"

        # First query exhausts 1 + 2 retries and returns HTTP 200 degraded fallback (zero 500s).
        first = client.post(
            "/v1/agent/query",
            json={"query": "Refund policy for ORD-1001?", "customer_id": "cust-3"},
        )
        assert first.status_code == 200
        assert first.headers["X-Agent-Status"] == "degraded_fallback"
        body1 = first.json()
        assert body1["status"] == "degraded_fallback"
        assert body1["needs_human_escalation"] is True
        assert "upstream_exhausted" in body1["fallback_reason"]
        assert len(body1["retrieved_contexts"]) >= 1

        # Health now reports open circuit.
        health_after = client.get("/health")
        assert health_after.status_code == 200
        assert health_after.json()["status"] == "degraded"
        assert health_after.json()["circuit_state"] == "open"

        # Second query fails fast immediately via open circuit breaker without calling LLM.
        second = client.post(
            "/v1/agent/query",
            json={"query": "Refund policy for ORD-1001?", "customer_id": "cust-3"},
        )
        assert second.status_code == 200
        assert second.headers["X-Agent-Status"] == "degraded_fallback"
        assert "circuit_open" in second.json()["fallback_reason"]
