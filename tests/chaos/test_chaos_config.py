"""Offline Layer 3 chaos configuration, mock upstream, workflow, and 25-user resilience tests."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from app.agent import (
    CustomerOpsAgent,
    MarkdownPolicyRetriever,
    OpenAICompatibleLLMClient,
    ToolRegistry,
    create_app,
)
from app.resilience import ResilienceConfig, ResilientExecutor
from app.schemas import DEFAULT_POLICIES_DIR, AgentResponse, HealthResponse
from tests.chaos.mock_upstream import create_mock_upstream_app

pytestmark = pytest.mark.chaos

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_toxiproxy_manifest_defines_25s_stall_and_packet_drop() -> None:
    cfg = json.loads((REPO_ROOT / "tests" / "chaos" / "toxiproxy.json").read_text(encoding="utf-8"))
    proxy = cfg["proxy"]
    assert proxy["name"] == "llm_upstream"
    assert proxy["listen"] == "0.0.0.0:8474"
    assert proxy["upstream"] == "mock-llm:9000"

    toxics = {t["name"]: t for t in cfg["toxics"]}
    assert "upstream_25s_stall" in toxics
    assert toxics["upstream_25s_stall"]["type"] == "latency"
    assert toxics["upstream_25s_stall"]["attributes"]["latency"] == 25000

    assert "packet_drop_limit" in toxics
    assert toxics["packet_drop_limit"]["type"] == "limit_data"

    assert 0.0 < cfg["mock_upstream"]["http_429_rate"] <= 1.0

    # Parse locustfile.py via AST (avoids gevent monkey-patching inside pytest asyncio loop).
    locust_src = (REPO_ROOT / "tests" / "chaos" / "locustfile.py").read_text(encoding="utf-8")
    ast.parse(locust_src)
    assert "process_exit_code = 1" in locust_src
    assert "verify_post_chaos_recovery" in locust_src


def test_docker_compose_routes_app_through_toxiproxy_dns() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    for required_service in ("app", "toxiproxy", "mock-llm", "qdrant", "langfuse"):
        assert required_service in services

    app_env = services["app"]["environment"]
    # Confirm traffic routes via Docker DNS (toxiproxy:8474), never localhost or live OpenAI.
    assert app_env["UPSTREAM_LLM_BASE_URL"] == "http://toxiproxy:8474"
    assert float(app_env["RESILIENCE_TIMEOUT_SECONDS"]) < 25.0
    assert float(app_env["RESILIENCE_TOTAL_TIMEOUT_SECONDS"]) < 25.0
    assert int(app_env["RESILIENCE_MAX_RETRIES"]) <= 2


def test_github_workflow_enforces_tiered_gates_and_fork_pr_safety() -> None:
    workflow_text = (REPO_ROOT / ".github" / "workflows" / "release-gate.yml").read_text(
        encoding="utf-8"
    )
    workflow = yaml.safe_load(workflow_text)

    triggers = workflow.get("on") or workflow.get(True)
    assert "push" in triggers
    assert "pull_request" in triggers
    assert "schedule" in triggers
    assert "workflow_dispatch" in triggers

    jobs = workflow["jobs"]
    assert set(jobs.keys()) == {"deterministic-gate", "eval-gate", "chaos-gate"}
    assert "--vcr-record=none" in workflow_text
    assert "--block-network" in workflow_text
    assert "fork PRs" in workflow_text
    assert "docker compose down -v" in workflow_text


def test_mock_upstream_returns_valid_json_and_injects_429s() -> None:
    mock_app = create_mock_upstream_app()
    with TestClient(mock_app) as client:
        assert client.get("/health").status_code == 200

        # Normal mode (0% 429) returns valid OpenAI-compatible JSON.
        ok_resp = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        parsed_inner = json.loads(body["choices"][0]["message"]["content"])
        assert "answer" in parsed_inner

        # 100% 429 mode injects HTTP 429 + Retry-After header.
        cfg_resp = client.post(
            "/chaos/config",
            json={"http_429_rate": 1.0, "retry_after_seconds": 1.5},
        )
        assert cfg_resp.status_code == 200

        rate_resp = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert rate_resp.status_code == 429
        assert rate_resp.headers["Retry-After"] == "1.5"


async def test_25_concurrent_users_under_25s_stall_and_429_recover_cleanly() -> None:
    """In-process 25-user chaos drill proving 0 HTTP 500s, fail-fast fallback, and recovery."""
    now = [100.0]
    fault_active = [True]
    request_counter = [0]

    def clock() -> float:
        return now[0]

    async def no_sleep(_delay: float) -> None:
        return None

    async def chaos_upstream_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        request_counter[0] += 1
        if fault_active[0]:
            # Alternate between a 25-second stall and HTTP 429 rate-limit responses.
            if request_counter[0] % 2 == 1:
                await asyncio.sleep(25.0)
            return httpx.Response(
                429,
                headers={"Retry-After": "0.1"},
                json={"error": "rate_limited"},
            )

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "answer": "Standard cap is $50.00 and VIP cap is $100.00.",
                                    "citations": [
                                        "refund_and_credit_policy#automatic-credit-caps"
                                    ],
                                    "confidence": 0.95,
                                    "needs_human_escalation": False,
                                }
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            },
        )

    transport = httpx.MockTransport(chaos_upstream_handler)
    async with httpx.AsyncClient(transport=transport) as upstream_http:
        llm_client = OpenAICompatibleLLMClient(
            base_url="http://toxiproxy:8474",
            api_key="sk-chaos-test",
            http_client=upstream_http,
        )
        executor = ResilientExecutor(
            config=ResilienceConfig(
                max_retries=2,
                timeout_seconds=0.05,
                total_timeout_seconds=0.15,
                base_backoff_seconds=0.0,
                jitter_ratio=0.0,
                failure_threshold=3,
                recovery_timeout_seconds=5.0,
            ),
            clock=clock,
            sleep_fn=no_sleep,
        )
        agent = CustomerOpsAgent(
            llm_client=llm_client,
            retriever=MarkdownPolicyRetriever(DEFAULT_POLICIES_DIR),
            tool_registry=ToolRegistry(),
            executor=executor,
        )
        api = create_app(agent=agent)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://testserver",
        ) as client:
            # 1. Fire 25 concurrent users under active 25s stall + HTTP 429 faults.
            tasks = [
                client.post(
                    "/v1/agent/query",
                    json={
                        "query": "What are the automatic credit caps for Standard and VIP?",
                        "customer_id": f"chaos-user-{idx}",
                    },
                )
                for idx in range(25)
            ]
            responses = await asyncio.gather(*tasks)

            assert len(responses) == 25
            for resp in responses:
                assert resp.status_code == 200
                assert resp.headers["X-Agent-Status"] == "degraded_fallback"
                parsed = AgentResponse.model_validate(resp.json())
                assert parsed.fallback_triggered is True
                assert parsed.needs_human_escalation is True

            # Circuit breaker must now be OPEN.
            health_open = HealthResponse.model_validate((await client.get("/health")).json())
            assert health_open.circuit_state == "open"
            assert health_open.status == "degraded"

            # 2. Remove chaos fault and advance past recovery window -> HALF_OPEN -> CLOSED.
            fault_active[0] = False
            now[0] += 6.0

            recovered_resp = await client.post(
                "/v1/agent/query",
                json={
                    "query": "What are the automatic credit caps for Standard and VIP?",
                    "customer_id": "chaos-recovery-probe",
                },
            )
            assert recovered_resp.status_code == 200
            recovered = AgentResponse.model_validate(recovered_resp.json())
            assert recovered.status == "ok"
            assert recovered.fallback_triggered is False

            health_closed = HealthResponse.model_validate((await client.get("/health")).json())
            assert health_closed.circuit_state == "closed"
            assert health_closed.status == "ok"
