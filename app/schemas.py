"""Strict Pydantic v2 data contracts and application settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent / "policies"
OPENAI_BASE_URL = "https://api.openai.com/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {"", "sk-your-key-here", "sk-placeholder", "AIza-your-key-here"}
)


def is_real_api_key(value: str | None) -> bool:
    """Return True when an API key string is non-empty and not an example placeholder."""
    if value is None:
        return False
    return value.strip() not in PLACEHOLDER_API_KEYS


class AppSettings(BaseSettings):
    """Runtime settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr | None = Field(default=None)
    gemini_api_key: SecretStr | None = Field(default=None)
    llm_model: str = Field(default=DEFAULT_OPENAI_MODEL, min_length=1)
    upstream_llm_base_url: str = Field(default=OPENAI_BASE_URL, min_length=1)
    policies_dir: Path = Field(default=DEFAULT_POLICIES_DIR)

    resilience_max_retries: int = Field(default=2, ge=0, le=2)
    resilience_timeout_seconds: float = Field(default=3.0, gt=0.0, le=10.0)
    resilience_total_timeout_seconds: float = Field(default=8.0, gt=0.0, le=15.0)
    resilience_failure_threshold: int = Field(default=3, ge=1, le=20)
    resilience_recovery_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)

    def resolve_llm_connection(self) -> tuple[str, str | None, str]:
        """Resolve (base_url, api_key, model) supporting both OPENAI_API_KEY and GEMINI_API_KEY."""
        openai_key = (
            self.openai_api_key.get_secret_value().strip()
            if self.openai_api_key is not None
            else None
        )
        if is_real_api_key(openai_key):
            return (self.upstream_llm_base_url, openai_key, self.llm_model)

        gemini_key = (
            self.gemini_api_key.get_secret_value().strip()
            if self.gemini_api_key is not None
            else None
        )
        if is_real_api_key(gemini_key):
            base_url = (
                self.upstream_llm_base_url
                if "upstream_llm_base_url" in self.model_fields_set
                else GEMINI_OPENAI_BASE_URL
            )
            model = (
                self.llm_model if "llm_model" in self.model_fields_set else DEFAULT_GEMINI_MODEL
            )
            return (base_url, gemini_key, model)

        return (self.upstream_llm_base_url, None, self.llm_model)


class PolicyChunk(BaseModel):
    """A section-level chunk retrieved from local markdown policy documents."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    score: float = Field(ge=0.0)


class LookupOrderStatusInput(BaseModel):
    """Strict input contract for the `lookup_order_status` internal tool."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        min_length=8,
        max_length=16,
        pattern=r"^ORD-\d{4,10}$",
        description=(
            "Order identifier explicitly provided by the customer in exact format ORD-XXXX."
        ),
    )


class LookupOrderStatusOutput(BaseModel):
    """Strict output contract for the `lookup_order_status` internal tool."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1)
    found: bool
    status: Literal[
        "processing",
        "shipped",
        "delivered",
        "delayed",
        "cancelled",
        "not_found",
    ]
    amount_usd: float | None = Field(default=None, ge=0.0)
    days_since_delivery: int | None = Field(default=None, ge=0)
    customer_tier: Literal["standard", "vip"] | None = None
    carrier_delay_days: int | None = Field(default=None, ge=0)


class IssueCreditInput(BaseModel):
    """Strict input contract for the `issue_credit` internal tool."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        min_length=8,
        max_length=16,
        pattern=r"^ORD-\d{4,10}$",
        description="Verified order identifier in the format ORD-XXXX.",
    )
    amount_usd: float = Field(
        gt=0.0,
        le=500.0,
        description="Credit amount in USD (must be strictly positive).",
    )
    reason: str = Field(
        min_length=3,
        max_length=300,
        description="Short policy-backed reason for issuing the credit.",
    )


class IssueCreditOutput(BaseModel):
    """Strict output contract for the `issue_credit` internal tool."""

    model_config = ConfigDict(extra="forbid")

    credit_id: str | None = None
    order_id: str = Field(min_length=1)
    amount_usd: float = Field(ge=0.0)
    status: Literal["issued", "rejected"]
    message: str = Field(min_length=1)


class ToolCallTrace(BaseModel):
    """Recorded trace of a single tool invocation for deterministic and eval assertions."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    succeeded: bool
    validation_error: str | None = None


class TokenUsage(BaseModel):
    """Aggregated LLM token usage and estimated USD cost for a single agent run."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class StructuredAgentAnswer(BaseModel):
    """Strict JSON contract enforced on the LLM's final assistant message."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_human_escalation: bool = False


class AgentRequest(BaseModel):
    """Input payload for POST /v1/agent/query and CustomerOpsAgent.run()."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    customer_id: str = Field(min_length=1, max_length=64)
    session_id: str | None = Field(default=None, max_length=128)
    max_steps: int = Field(default=4, ge=1, le=6)


class AgentResponse(BaseModel):
    """Structured response exposing retrieved contexts, tool traces, and fallback state."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    retrieved_contexts: list[PolicyChunk] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    needs_human_escalation: bool = False
    status: Literal["ok", "degraded_fallback"]
    fallback_reason: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0.0)

    @property
    def retrieval_context_texts(self) -> list[str]:
        """Plain-text list of retrieved policy chunks for DeepEval retrieval_context scoring."""
        return [chunk.content for chunk in self.retrieved_contexts]

    @property
    def fallback_triggered(self) -> bool:
        """True when the resilience layer returned a graceful degraded fallback response."""
        return self.status == "degraded_fallback"


class HealthResponse(BaseModel):
    """Health check payload reporting live circuit breaker status."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    circuit_state: Literal["closed", "open", "half_open"]
    failure_count: int = Field(ge=0)
