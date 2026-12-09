"""Zero-cost mock OpenAI-compatible upstream LLM with controllable HTTP 429 injection."""

from __future__ import annotations

import json
import os
import random
from typing import Any

from fastapi import FastAPI, Response
from pydantic import BaseModel, ConfigDict, Field


class ChaosConfigPayload(BaseModel):
    """Runtime fault injection settings for the mock upstream LLM."""

    model_config = ConfigDict(extra="forbid")

    http_429_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    retry_after_seconds: float = Field(default=1.0, ge=0.0, le=30.0)


def create_mock_upstream_app() -> FastAPI:
    """Create a FastAPI mock OpenAI-compatible server placed behind Toxiproxy."""
    state = ChaosConfigPayload(
        http_429_rate=float(os.getenv("MOCK_HTTP_429_RATE", "0.0")),
        retry_after_seconds=float(os.getenv("MOCK_RETRY_AFTER_SECONDS", "1.0")),
    )
    fastapi_app = FastAPI(title="Mock Upstream LLM for Chaos Drills", version="0.1.0")

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "http_429_rate": state.http_429_rate,
            "retry_after_seconds": state.retry_after_seconds,
        }

    @fastapi_app.post("/chaos/config")
    async def update_chaos_config(payload: ChaosConfigPayload) -> dict[str, Any]:
        state.http_429_rate = payload.http_429_rate
        state.retry_after_seconds = payload.retry_after_seconds
        return state.model_dump()

    @fastapi_app.post("/v1/chat/completions")
    async def chat_completions(body: dict[str, Any], response: Response) -> dict[str, Any]:
        if state.http_429_rate > 0.0 and random.random() < state.http_429_rate:
            response.status_code = 429
            response.headers["Retry-After"] = str(state.retry_after_seconds)
            return {
                "error": {
                    "message": "Simulated upstream HTTP 429 rate limit.",
                    "type": "rate_limit_error",
                }
            }

        model_name = str(body.get("model", "gpt-4o-mini"))
        answer_payload = {
            "answer": (
                "Standard tier automatic credits are capped at $50.00 per order and "
                "VIP tier automatic credits are capped at $100.00 per order."
            ),
            "citations": ["refund_and_credit_policy#automatic-credit-caps"],
            "confidence": 0.95,
            "needs_human_escalation": False,
        }
        return {
            "id": "chatcmpl-chaos-mock",
            "object": "chat.completion",
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(answer_payload),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 180,
                "completion_tokens": 42,
                "total_tokens": 222,
            },
        }

    return fastapi_app


app = create_mock_upstream_app()
