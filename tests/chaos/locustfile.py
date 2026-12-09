"""Layer 3 Locust load test with automated Toxiproxy fault lifecycle and release-gate checks."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from locust import HttpUser, between, events, task
from locust.env import Environment
from pydantic import ValidationError

from app.schemas import AgentResponse, HealthResponse

logger = logging.getLogger("chaos.locust")

TOXIPROXY_CONFIG_PATH = Path(__file__).resolve().parent / "toxiproxy.json"
TOXIPROXY_ADMIN_URL = os.getenv("TOXIPROXY_ADMIN_URL", "http://localhost:8475").rstrip("/")
MOCK_UPSTREAM_ADMIN_URL = os.getenv("MOCK_UPSTREAM_ADMIN_URL", "http://localhost:9000").rstrip("/")
CHAOS_P95_CEILING_MS = float(os.getenv("CHAOS_P95_CEILING_MS", "8500.0"))
RECOVERY_WAIT_SECONDS = float(os.getenv("RECOVERY_WAIT_SECONDS", "12.0"))
SKIP_PROXY_SETUP = os.getenv("CHAOS_SKIP_PROXY_SETUP", "0") == "1"

SAMPLE_QUERIES: list[dict[str, Any]] = [
    {
        "query": "What are the automatic credit caps for Standard and VIP customers?",
        "customer_id": "chaos-user-1",
    },
    {
        "query": "What are the Standard and Express shipping delivery SLAs?",
        "customer_id": "chaos-user-2",
    },
    {
        "query": "When does a delayed shipment qualify for a goodwill credit?",
        "customer_id": "chaos-user-3",
    },
]


@dataclass
class ChaosGateMetrics:
    """In-run counters used to enforce hard pass/fail chaos release gates."""

    total_queries: int = 0
    ok_responses: int = 0
    fallback_responses: int = 0
    unhandled_5xx: int = 0
    schema_errors: int = 0
    toxics_cleaned_up: bool = False

    def reset(self) -> None:
        self.total_queries = 0
        self.ok_responses = 0
        self.fallback_responses = 0
        self.unhandled_5xx = 0
        self.schema_errors = 0
        self.toxics_cleaned_up = False


GATE_METRICS = ChaosGateMetrics()


def load_toxiproxy_config(path: Path = TOXIPROXY_CONFIG_PATH) -> dict[str, Any]:
    """Load the declarative Toxiproxy & L7 429 chaos configuration."""
    return dict(json.loads(path.read_text(encoding="utf-8")))


def setup_chaos_faults(
    *,
    toxiproxy_admin_url: str = TOXIPROXY_ADMIN_URL,
    mock_admin_url: str = MOCK_UPSTREAM_ADMIN_URL,
    config_path: Path = TOXIPROXY_CONFIG_PATH,
) -> None:
    """Register proxy + 25s latency/packet-drop toxics on Toxiproxy and 429s on mock-llm."""
    cfg = load_toxiproxy_config(config_path)
    proxy = cfg["proxy"]
    proxy_name = str(proxy["name"])
    toxics: list[dict[str, Any]] = list(cfg.get("toxics", []))
    mock_cfg: dict[str, Any] = dict(cfg.get("mock_upstream", {}))

    with httpx.Client(timeout=5.0) as client:
        # Recreate proxy cleanly so repeated runs start from a known state.
        client.delete(f"{toxiproxy_admin_url}/proxies/{proxy_name}")
        create_resp = client.post(f"{toxiproxy_admin_url}/proxies", json=proxy)
        create_resp.raise_for_status()

        for toxic in toxics:
            toxic_resp = client.post(
                f"{toxiproxy_admin_url}/proxies/{proxy_name}/toxics",
                json=toxic,
            )
            toxic_resp.raise_for_status()
            logger.info("Installed Toxiproxy toxic '%s' on '%s'.", toxic["name"], proxy_name)

        if mock_cfg:
            mock_resp = client.post(f"{mock_admin_url}/chaos/config", json=mock_cfg)
            mock_resp.raise_for_status()
            logger.info("Configured mock-llm L7 chaos: %s", mock_cfg)


def teardown_chaos_faults(
    *,
    toxiproxy_admin_url: str = TOXIPROXY_ADMIN_URL,
    mock_admin_url: str = MOCK_UPSTREAM_ADMIN_URL,
    config_path: Path = TOXIPROXY_CONFIG_PATH,
) -> None:
    """Recreate a clean toxic-free proxy on Toxiproxy and reset mock-llm 429 injection to 0%."""
    cfg = load_toxiproxy_config(config_path)
    proxy = cfg["proxy"]
    proxy_name = str(proxy["name"])

    with httpx.Client(timeout=15.0) as client:
        # Deleting and recreating the proxy immediately drops any stalled 25s toxic connections.
        client.delete(f"{toxiproxy_admin_url}/proxies/{proxy_name}")
        recreate_resp = client.post(f"{toxiproxy_admin_url}/proxies", json=proxy)
        if recreate_resp.status_code not in (200, 201):
            logger.warning(
                "Unexpected status %s recreating clean proxy '%s'.",
                recreate_resp.status_code,
                proxy_name,
            )
        reset_resp = client.post(
            f"{mock_admin_url}/chaos/config",
            json={"http_429_rate": 0.0, "retry_after_seconds": 1.0},
        )
        if reset_resp.status_code != 200:
            logger.warning("Unexpected status %s resetting mock-llm.", reset_resp.status_code)


def verify_post_chaos_recovery(
    target_host: str,
    *,
    wait_seconds: float = RECOVERY_WAIT_SECONDS,
) -> bool:
    """Verify HALF_OPEN -> CLOSED circuit recovery once toxics are removed."""
    base = target_host.rstrip("/")
    deadline = time.monotonic() + wait_seconds

    with httpx.Client(timeout=10.0) as client:
        while time.monotonic() < deadline:
            try:
                query_resp = client.post(
                    f"{base}/v1/agent/query",
                    json={
                        "query": "What are the automatic credit caps for Standard and VIP?",
                        "customer_id": "chaos-recovery-probe",
                    },
                )
                health_resp = client.get(f"{base}/health")
            except httpx.HTTPError:
                time.sleep(1.0)
                continue

            if query_resp.status_code == 200 and health_resp.status_code == 200:
                agent_res = AgentResponse.model_validate(query_resp.json())
                health_res = HealthResponse.model_validate(health_resp.json())
                if agent_res.status == "ok" and health_res.circuit_state == "closed":
                    logger.info("Recovery verified: HALF_OPEN -> CLOSED and status=ok.")
                    return True
            time.sleep(1.0)

    logger.error("Recovery probe failed to reach status=ok and circuit_state=closed.")
    return False


@events.test_start.add_listener  # type: ignore[untyped-decorator]
def _on_test_start(environment: Environment, **_kwargs: Any) -> None:
    _ = environment
    GATE_METRICS.reset()
    if SKIP_PROXY_SETUP:
        logger.info("CHAOS_SKIP_PROXY_SETUP=1; skipping Toxiproxy setup.")
        return
    setup_chaos_faults()


@events.test_stop.add_listener  # type: ignore[untyped-decorator]
def _on_test_stop(environment: Environment, **_kwargs: Any) -> None:
    _ = environment
    if SKIP_PROXY_SETUP or GATE_METRICS.toxics_cleaned_up:
        return
    teardown_chaos_faults()
    GATE_METRICS.toxics_cleaned_up = True


@events.quitting.add_listener  # type: ignore[untyped-decorator]
def _on_quitting(environment: Environment, **_kwargs: Any) -> None:
    if not SKIP_PROXY_SETUP and not GATE_METRICS.toxics_cleaned_up:
        try:
            teardown_chaos_faults()
            GATE_METRICS.toxics_cleaned_up = True
        except Exception as exc:  # pragma: no cover - defensive teardown
            logger.error("Failed to clean up Toxiproxy toxics on exit: %s", exc)

    stats = environment.stats.total
    p95_ms = float(stats.get_response_time_percentile(0.95) or 0.0)
    failures: list[str] = []

    if GATE_METRICS.total_queries == 0:
        failures.append("No /v1/agent/query requests were executed during the chaos drill.")
    if GATE_METRICS.unhandled_5xx > 0:
        failures.append(
            f"Unhandled HTTP 5xx responses detected: {GATE_METRICS.unhandled_5xx} (must be 0)."
        )
    if GATE_METRICS.schema_errors > 0:
        failures.append(
            f"Invalid AgentResponse payloads detected: {GATE_METRICS.schema_errors} (must be 0)."
        )
    if p95_ms > CHAOS_P95_CEILING_MS:
        failures.append(
            f"p95 latency {p95_ms:.1f}ms exceeded bounded fallback ceiling "
            f"{CHAOS_P95_CEILING_MS:.1f}ms (circuit breaker did not short-circuit 25s stall)."
        )

    target_host = environment.host or "http://localhost:8000"
    if not SKIP_PROXY_SETUP and not verify_post_chaos_recovery(target_host):
        failures.append(
            "Post-chaos recovery check failed: app did not recover HALF_OPEN -> CLOSED."
        )

    logger.info(
        "Chaos Gate Summary | queries=%d ok=%d fallback=%d 5xx=%d schema_err=%d p95=%.1fms",
        GATE_METRICS.total_queries,
        GATE_METRICS.ok_responses,
        GATE_METRICS.fallback_responses,
        GATE_METRICS.unhandled_5xx,
        GATE_METRICS.schema_errors,
        p95_ms,
    )

    if failures:
        for reason in failures:
            logger.error("CHAOS RELEASE GATE FAILED: %s", reason)
        environment.process_exit_code = 1


class CustomerOpsLoadUser(HttpUser):
    """Simulated concurrent customer-operations client validating graceful chaos degradation."""

    host = "http://localhost:8000"
    wait_time = between(0.2, 0.6)

    @task(5)
    def query_agent(self) -> None:
        payload = SAMPLE_QUERIES[GATE_METRICS.total_queries % len(SAMPLE_QUERIES)]
        GATE_METRICS.total_queries += 1
        with self.client.post(
            "/v1/agent/query",
            json=payload,
            timeout=15.0,
            catch_response=True,
            name="POST /v1/agent/query",
        ) as resp:
            if resp.status_code >= 500:
                GATE_METRICS.unhandled_5xx += 1
                resp.failure(f"Unhandled HTTP {resp.status_code}")
                return
            if resp.status_code != 200:
                resp.failure(f"Unexpected HTTP {resp.status_code}")
                return
            try:
                parsed = AgentResponse.model_validate(resp.json())
            except (ValueError, ValidationError) as exc:
                GATE_METRICS.schema_errors += 1
                resp.failure(f"Schema validation error: {exc}")
                return

            if parsed.fallback_triggered:
                GATE_METRICS.fallback_responses += 1
            else:
                GATE_METRICS.ok_responses += 1
            resp.success()

    @task(1)
    def check_health(self) -> None:
        with self.client.get(
            "/health",
            timeout=5.0,
            catch_response=True,
            name="GET /health",
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"Health endpoint returned HTTP {resp.status_code}")
                return
            try:
                HealthResponse.model_validate(resp.json())
            except (ValueError, ValidationError) as exc:
                GATE_METRICS.schema_errors += 1
                resp.failure(f"Invalid HealthResponse: {exc}")
                return
            resp.success()
