"""Unit tests for strict Pydantic v2 contracts and settings safety."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from app.schemas import (
    AgentRequest,
    AgentResponse,
    AppSettings,
    IssueCreditInput,
    LookupOrderStatusInput,
    PolicyChunk,
    StructuredAgentAnswer,
    TokenUsage,
    ToolCallTrace,
)

pytestmark = pytest.mark.unit


def test_agent_request_rejects_extra_fields_and_invalid_bounds() -> None:
    valid = AgentRequest(query="Where is ORD-1001?", customer_id="cust-1", max_steps=4)
    assert valid.max_steps == 4

    with pytest.raises(ValidationError):
        AgentRequest(
            query="Where is ORD-1001?",
            customer_id="cust-1",
            unexpected="boom",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        AgentRequest(query="Where is ORD-1001?", customer_id="cust-1", max_steps=0)

    with pytest.raises(ValidationError):
        AgentRequest(query="Where is ORD-1001?", customer_id="cust-1", max_steps=7)


def test_tool_inputs_enforce_strict_patterns_and_bounds() -> None:
    valid_lookup = LookupOrderStatusInput(order_id="ORD-1001")
    assert valid_lookup.order_id == "ORD-1001"

    with pytest.raises(ValidationError):
        LookupOrderStatusInput(order_id="1001")

    with pytest.raises(ValidationError):
        LookupOrderStatusInput(order_id="ORD-12")

    valid_credit = IssueCreditInput(
        order_id="ORD-1002",
        amount_usd=25.0,
        reason="Carrier delayed shipment by 4 days",
    )
    assert valid_credit.amount_usd == 25.0

    with pytest.raises(ValidationError):
        IssueCreditInput(order_id="ORD-1002", amount_usd=0.0, reason="Zero credit invalid")

    with pytest.raises(ValidationError):
        IssueCreditInput(order_id="ORD-1002", amount_usd=-10.0, reason="Negative credit invalid")

    with pytest.raises(ValidationError):
        IssueCreditInput(order_id="ORD-1002", amount_usd=25.0, reason="no")


def test_structured_agent_answer_rejects_extra_fields() -> None:
    ans = StructuredAgentAnswer(
        answer="Your order ORD-1001 was delivered 5 days ago.",
        citations=["refund_and_credit_policy#eligibility-windows"],
        confidence=0.95,
        needs_human_escalation=False,
    )
    assert ans.confidence == 0.95

    with pytest.raises(ValidationError):
        StructuredAgentAnswer.model_validate(
            {
                "answer": "ok",
                "citations": [],
                "confidence": 1.0,
                "needs_human_escalation": False,
                "extra_field": "forbidden",
            }
        )


def test_agent_response_exposes_retrieved_contexts_and_tool_calls() -> None:
    chunk = PolicyChunk(
        doc_id="refund_and_credit_policy#automatic-credit-caps",
        source_file="refund_and_credit_policy.md",
        section_title="Automatic Credit Caps",
        content="Standard tier customers are eligible for automatic credits up to $50.00.",
        score=0.85,
    )
    trace = ToolCallTrace(
        tool_name="lookup_order_status",
        arguments={"order_id": "ORD-1001"},
        result={"order_id": "ORD-1001", "found": True, "status": "delivered"},
        succeeded=True,
    )
    response = AgentResponse(
        answer="Verified order ORD-1001.",
        citations=[chunk.doc_id],
        retrieved_contexts=[chunk],
        tool_calls=[trace],
        needs_human_escalation=False,
        status="ok",
        token_usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        latency_ms=42.5,
    )

    assert len(response.retrieved_contexts) == 1
    assert response.retrieval_context_texts == [chunk.content]
    assert response.tool_calls[0].tool_name == "lookup_order_status"
    assert response.tool_calls[0].arguments == {"order_id": "ORD-1001"}


def test_app_settings_masks_api_key_in_repr_and_str() -> None:
    secret_value = "sk-super-secret-test-key-12345"
    gemini_secret = "AIzaSySuperSecretGeminiKey1234567890"
    settings = AppSettings(
        openai_api_key=SecretStr(secret_value),
        gemini_api_key=SecretStr(gemini_secret),
        _env_file=None,
    )
    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)
    assert gemini_secret not in repr(settings)
    assert gemini_secret not in str(settings)
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == secret_value

    # When OPENAI_API_KEY is unset/placeholder, GEMINI_API_KEY resolves Gemini OpenAI defaults.
    gemini_only = AppSettings(
        openai_api_key=SecretStr("sk-your-key-here"),
        gemini_api_key=SecretStr(gemini_secret),
        _env_file=None,
    )
    base_url, api_key, model = gemini_only.resolve_llm_connection()
    assert base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert api_key == gemini_secret
    assert model == "gemini-3.5-flash-lite"
