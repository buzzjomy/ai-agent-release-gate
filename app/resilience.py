"""Bounded retry, hard timeout guards, and async circuit breaker primitives."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T")


class CircuitState(StrEnum):
    """Lifecycle states of the upstream circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class ResilienceConfig(BaseModel):
    """Strictly bounded resilience parameters to prevent retry storms and worker stalls."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(
        default=2,
        ge=0,
        le=2,
        description="Strictly capped at 2 retries (at most 3 total attempts).",
    )
    timeout_seconds: float = Field(
        default=3.0,
        gt=0.0,
        le=10.0,
        description="Hard per-attempt timeout in seconds.",
    )
    total_timeout_seconds: float = Field(
        default=8.0,
        gt=0.0,
        le=15.0,
        description="Hard end-to-end wall-clock timeout budget across all attempts and backoffs.",
    )
    base_backoff_seconds: float = Field(default=0.25, ge=0.0, le=2.0)
    max_backoff_seconds: float = Field(default=2.0, gt=0.0, le=5.0)
    jitter_ratio: float = Field(default=0.2, ge=0.0, le=0.5)
    failure_threshold: int = Field(default=3, ge=1, le=20)
    recovery_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ResilienceConfig:
        if self.total_timeout_seconds < self.timeout_seconds:
            raise ValueError("total_timeout_seconds must be >= timeout_seconds")
        if self.max_backoff_seconds < self.base_backoff_seconds:
            raise ValueError("max_backoff_seconds must be >= base_backoff_seconds")
        return self


class ResilienceError(Exception):
    """Base exception for resilience-layer failures."""


class UpstreamTransientError(ResilienceError):
    """Retryable upstream failure (e.g. HTTP 5xx, network reset, timeout)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class UpstreamTimeoutError(UpstreamTransientError):
    """Raised when an upstream attempt or total retry budget times out."""


class UpstreamRateLimitError(UpstreamTransientError):
    """Raised when the upstream returns HTTP 429 Too Many Requests."""

    def __init__(
        self,
        message: str = "Upstream rate limited (HTTP 429)",
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message, status_code=429)
        self.retry_after_seconds = retry_after_seconds


class CircuitOpenError(ResilienceError):
    """Raised immediately when the circuit breaker is open and rejecting requests."""


class ResilienceExhaustedError(ResilienceError):
    """Raised when all retry attempts or the total timeout budget are exhausted."""

    def __init__(self, attempts: int, last_error: Exception) -> None:
        super().__init__(f"Upstream call failed after {attempts} attempt(s): {last_error}")
        self.attempts = attempts
        self.last_error = last_error


class CircuitBreaker:
    """Async-safe circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_seconds <= 0:
            raise ValueError("recovery_timeout_seconds must be > 0")

        self._failure_threshold = failure_threshold
        self._recovery_timeout_seconds = recovery_timeout_seconds
        self._clock = clock
        self._lock = asyncio.Lock()

        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count: int = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight: bool = False

    @property
    def state(self) -> CircuitState:
        """Current circuit breaker state (reflecting recovery timeout expiry)."""
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self._recovery_timeout_seconds
        ):
            return CircuitState.HALF_OPEN
        return self._state

    @property
    def failure_count(self) -> int:
        """Current consecutive failure count."""
        return self._failure_count

    async def allow_request(self) -> None:
        """Admit a request or fail fast with CircuitOpenError."""
        async with self._lock:
            now = self._clock()
            if self._state == CircuitState.OPEN:
                assert self._opened_at is not None
                if (now - self._opened_at) < self._recovery_timeout_seconds:
                    raise CircuitOpenError("Circuit breaker is OPEN; failing fast.")
                self._state = CircuitState.HALF_OPEN
                self._half_open_probe_in_flight = False

            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_probe_in_flight:
                    raise CircuitOpenError(
                        "Circuit breaker is HALF_OPEN with an active probe; failing fast."
                    )
                self._half_open_probe_in_flight = True

    async def record_success(self) -> None:
        """Record a successful upstream call and close the circuit."""
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False

    async def record_failure(self) -> None:
        """Record an upstream failure and open the circuit when threshold is reached."""
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_probe_in_flight = False
                self._failure_count = max(self._failure_count + 1, self._failure_threshold)
                return

            self._failure_count += 1
            if self._failure_count >= self._failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    async def cancel_probe(self) -> None:
        """Release an in-flight half-open probe when a non-retryable error aborts it."""
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_probe_in_flight = False

    async def reset(self) -> None:
        """Reset circuit breaker state back to CLOSED."""
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False


class ResilientExecutor:
    """Runs async upstream operations with bounded retries, hard timeouts, and circuit breaker."""

    def __init__(
        self,
        config: ResilienceConfig | None = None,
        *,
        circuit_breaker: CircuitBreaker | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.config = config or ResilienceConfig()
        self._clock = clock
        self._sleep = sleep_fn
        self._jitter = jitter_fn
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=self.config.failure_threshold,
            recovery_timeout_seconds=self.config.recovery_timeout_seconds,
            clock=clock,
        )

    def _compute_backoff(
        self,
        attempt: int,
        retry_after_seconds: float | None = None,
    ) -> float:
        factor = float(2 ** (attempt - 1))
        base_delay: float = min(
            self.config.max_backoff_seconds,
            self.config.base_backoff_seconds * factor,
        )
        if retry_after_seconds is not None and retry_after_seconds > 0:
            base_delay = min(self.config.max_backoff_seconds, max(base_delay, retry_after_seconds))

        if self.config.jitter_ratio <= 0 or base_delay <= 0:
            return base_delay

        spread = base_delay * self.config.jitter_ratio
        jittered: float = base_delay + self._jitter(-spread, spread)
        return max(0.0, min(self.config.max_backoff_seconds, jittered))

    async def execute(self, operation: Callable[[], Awaitable[T]]) -> T:
        """Run `operation` under circuit breaker, per-attempt timeout, and total timeout guards."""
        await self.circuit_breaker.allow_request()

        try:
            return await asyncio.wait_for(
                self._run_with_retries(operation),
                timeout=self.config.total_timeout_seconds,
            )
        except TimeoutError as exc:
            timeout_err = UpstreamTimeoutError(
                f"Total wall-clock timeout ({self.config.total_timeout_seconds:.2f}s) exceeded."
            )
            await self.circuit_breaker.record_failure()
            raise ResilienceExhaustedError(attempts=1, last_error=timeout_err) from exc

    async def _run_with_retries(self, operation: Callable[[], Awaitable[T]]) -> T:
        max_attempts = 1 + self.config.max_retries
        deadline = self._clock() + self.config.total_timeout_seconds
        attempts_made = 0
        last_error: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                last_error = UpstreamTimeoutError(
                    f"Total timeout budget ({self.config.total_timeout_seconds:.2f}s) exhausted."
                )
                break

            attempts_made = attempt
            attempt_timeout = min(self.config.timeout_seconds, remaining)

            try:
                result = await asyncio.wait_for(operation(), timeout=attempt_timeout)
            except (TimeoutError, httpx.TimeoutException) as exc:
                last_error = UpstreamTimeoutError(
                    f"Upstream attempt {attempt} timed out after {attempt_timeout:.2f}s."
                )
                last_error.__cause__ = exc
            except UpstreamRateLimitError as exc:
                last_error = exc
            except (UpstreamTransientError, httpx.TransportError) as exc:
                last_error = exc
            except Exception:
                # Non-retryable errors (e.g. HTTP 400 validation bugs) fail fast without retrying.
                await self.circuit_breaker.cancel_probe()
                raise
            else:
                await self.circuit_breaker.record_success()
                return result

            if attempt < max_attempts:
                retry_after = (
                    last_error.retry_after_seconds
                    if isinstance(last_error, UpstreamRateLimitError)
                    else None
                )
                delay = self._compute_backoff(attempt, retry_after_seconds=retry_after)
                remaining_after_failure = deadline - self._clock()
                if remaining_after_failure <= 0 or delay >= remaining_after_failure:
                    last_error = UpstreamTimeoutError(
                        "Insufficient remaining timeout budget for retry backoff."
                    )
                    break
                if delay > 0:
                    await self._sleep(delay)

        await self.circuit_breaker.record_failure()
        assert last_error is not None
        raise ResilienceExhaustedError(
            attempts=max(attempts_made, 1),
            last_error=last_error,
        ) from last_error
