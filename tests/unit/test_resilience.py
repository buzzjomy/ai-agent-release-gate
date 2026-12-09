"""Deterministic unit tests for bounded retries, hard timeouts, and circuit breaker."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from app.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    ResilienceConfig,
    ResilienceExhaustedError,
    ResilientExecutor,
    UpstreamRateLimitError,
    UpstreamTimeoutError,
)

pytestmark = pytest.mark.unit


class FakeClock:
    """Deterministic monotonic clock for instant resilience tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_resilience_config_strictly_caps_retries_and_timeouts() -> None:
    cfg = ResilienceConfig()
    assert cfg.max_retries == 2
    assert cfg.timeout_seconds == 3.0
    assert cfg.total_timeout_seconds == 8.0

    # Retries strictly capped at 2 attempts.
    with pytest.raises(ValidationError):
        ResilienceConfig(max_retries=3)

    with pytest.raises(ValidationError):
        ResilienceConfig(max_retries=-1)

    # Total timeout cannot be smaller than per-attempt timeout.
    with pytest.raises(ValidationError):
        ResilienceConfig(timeout_seconds=5.0, total_timeout_seconds=4.0)

    # Hard upper bounds prevent unbounded waits.
    with pytest.raises(ValidationError):
        ResilienceConfig(total_timeout_seconds=30.0)


async def test_retries_are_strictly_capped_at_max_retries_on_429() -> None:
    clock = FakeClock()
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)
        clock.advance(delay)

    config = ResilienceConfig(
        max_retries=2,
        timeout_seconds=2.0,
        total_timeout_seconds=8.0,
        base_backoff_seconds=0.25,
        max_backoff_seconds=2.0,
        jitter_ratio=0.0,
        failure_threshold=3,
    )
    executor = ResilientExecutor(
        config=config,
        clock=clock,
        sleep_fn=fake_sleep,
    )

    attempts = 0

    async def always_rate_limited() -> str:
        nonlocal attempts
        attempts += 1
        raise UpstreamRateLimitError("HTTP 429")

    with pytest.raises(ResilienceExhaustedError) as exc_info:
        await executor.execute(always_rate_limited)

    assert attempts == 3  # 1 initial + 2 retries
    assert exc_info.value.attempts == 3
    assert isinstance(exc_info.value.last_error, UpstreamRateLimitError)
    assert sleep_calls == [0.25, 0.5]
    assert executor.circuit_breaker.failure_count == 1


async def test_non_retryable_errors_fail_fast_without_retrying() -> None:
    clock = FakeClock()
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    executor = ResilientExecutor(
        config=ResilienceConfig(max_retries=2, jitter_ratio=0.0),
        clock=clock,
        sleep_fn=fake_sleep,
    )

    attempts = 0

    async def bad_request() -> str:
        nonlocal attempts
        attempts += 1
        raise ValueError("HTTP 400 invalid request payload")

    with pytest.raises(ValueError, match="HTTP 400"):
        await executor.execute(bad_request)

    assert attempts == 1
    assert sleep_calls == []
    assert executor.circuit_breaker.failure_count == 0


async def test_per_attempt_timeout_and_hard_total_timeout_prevent_hanging() -> None:
    config = ResilienceConfig(
        max_retries=2,
        timeout_seconds=0.05,
        total_timeout_seconds=0.12,
        base_backoff_seconds=0.01,
        max_backoff_seconds=0.05,
        jitter_ratio=0.0,
    )
    executor = ResilientExecutor(config=config)

    attempts = 0

    async def stalled_upstream() -> str:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(5.0)
        return "never"

    with pytest.raises(ResilienceExhaustedError) as exc_info:
        await executor.execute(stalled_upstream)

    # Hard total_timeout_seconds (0.12s) cuts off before 3 full 0.05s+backoff cycles can hang.
    assert 1 <= attempts <= 3
    assert isinstance(exc_info.value.last_error, UpstreamTimeoutError)
    assert executor.circuit_breaker.failure_count == 1


def _get_state(breaker: CircuitBreaker) -> CircuitState:
    return breaker.state


async def test_circuit_breaker_full_lifecycle_closed_open_half_open_closed() -> None:
    clock = FakeClock(start=1000.0)
    breaker = CircuitBreaker(
        failure_threshold=2,
        recovery_timeout_seconds=15.0,
        clock=clock,
    )

    assert _get_state(breaker) == CircuitState.CLOSED
    await breaker.allow_request()
    await breaker.record_failure()
    assert _get_state(breaker) == CircuitState.CLOSED

    await breaker.allow_request()
    await breaker.record_failure()
    assert _get_state(breaker) == CircuitState.OPEN

    # While open before recovery window, calls fail fast.
    with pytest.raises(CircuitOpenError):
        await breaker.allow_request()

    # Advance past recovery timeout -> HALF_OPEN allows a single probe.
    clock.advance(15.0)
    assert _get_state(breaker) == CircuitState.HALF_OPEN
    await breaker.allow_request()

    # A second concurrent request while probe is in flight is rejected.
    with pytest.raises(CircuitOpenError):
        await breaker.allow_request()

    # Probe failure re-opens the circuit immediately.
    await breaker.record_failure()
    assert _get_state(breaker) == CircuitState.OPEN

    # Advance again -> probe succeeds -> circuit closes.
    clock.advance(15.0)
    await breaker.allow_request()
    await breaker.record_success()
    assert _get_state(breaker) == CircuitState.CLOSED
    assert breaker.failure_count == 0


async def test_half_open_non_retryable_error_releases_probe_slot() -> None:
    clock = FakeClock(start=500.0)
    config = ResilienceConfig(
        max_retries=0,
        failure_threshold=1,
        recovery_timeout_seconds=10.0,
        jitter_ratio=0.0,
    )
    executor = ResilientExecutor(config=config, clock=clock)

    async def transient_fail() -> str:
        raise UpstreamRateLimitError()

    with pytest.raises(ResilienceExhaustedError):
        await executor.execute(transient_fail)
    assert _get_state(executor.circuit_breaker) == CircuitState.OPEN

    clock.advance(10.0)
    assert _get_state(executor.circuit_breaker) == CircuitState.HALF_OPEN

    async def client_bug() -> str:
        raise ValueError("non-retryable client bug")

    with pytest.raises(ValueError, match="non-retryable"):
        await executor.execute(client_bug)

    # Probe slot must be released so a subsequent healthy call can close the circuit.
    async def healthy() -> str:
        return "recovered"

    assert await executor.execute(healthy) == "recovered"
    assert _get_state(executor.circuit_breaker) == CircuitState.CLOSED
