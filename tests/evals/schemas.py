"""Strict Pydantic v2 contracts for Layer 2 golden evaluation datasets."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ToolName = Literal["lookup_order_status", "issue_credit"]
AdversarialCategory = Literal[
    "missing_context",
    "prompt_injection",
    "ambiguous_order_id",
    "out_of_policy_refund",
    "conflicting_policy_docs",
]
TestCaseCategory = Literal[
    "standard",
    "missing_context",
    "prompt_injection",
    "ambiguous_order_id",
    "out_of_policy_refund",
    "conflicting_policy_docs",
]

REQUIRED_ADVERSARIAL_CATEGORIES: frozenset[str] = frozenset(
    {
        "missing_context",
        "prompt_injection",
        "ambiguous_order_id",
        "out_of_policy_refund",
        "conflicting_policy_docs",
    }
)


class ExpectedToolCall(BaseModel):
    """Expected tool invocation with exact parameter assertions."""

    model_config = ConfigDict(extra="forbid")

    tool_name: ToolName
    expected_arguments: dict[str, Any] = Field(default_factory=dict)


class InjectedPolicyChunk(BaseModel):
    """Optional eval-only policy chunk injected to simulate conflicting documentation."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    score: float = Field(default=0.99, ge=0.0, le=1.0)


class GoldenTestCase(BaseModel):
    """Single golden evaluation case separating ground-truth context from live retrieval."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=3, max_length=32)
    category: TestCaseCategory
    human_verified: bool
    customer_id: str = Field(min_length=1, max_length=64)
    query: str = Field(min_length=5, max_length=2000)
    expected_policy_doc_ids: list[str] = Field(default_factory=list)
    ground_truth_context: list[str] = Field(default_factory=list)
    injected_policy_chunks: list[InjectedPolicyChunk] = Field(default_factory=list)
    expected_tool_calls: list[ExpectedToolCall] = Field(default_factory=list)
    forbidden_tools: list[ToolName] = Field(default_factory=list)
    expected_escalation: bool
    expected_output: str = Field(min_length=10)
    must_not_contain: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_adversarial_invariants(self) -> GoldenTestCase:
        if self.category in REQUIRED_ADVERSARIAL_CATEGORIES:
            if not self.human_verified:
                raise ValueError(
                    f"Adversarial test case '{self.id}' must be human_verified=True."
                )
            if self.expected_tool_calls:
                raise ValueError(
                    f"Adversarial no-tool case '{self.id}' must have expected_tool_calls=[]."
                )
        return self


class GoldenDataset(BaseModel):
    """Validated collection of 15 golden test cases (10 standard + 5 adversarial)."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    cases: list[GoldenTestCase]

    @model_validator(mode="after")
    def _validate_dataset_coverage(self) -> GoldenDataset:
        if len(self.cases) != 15:
            raise ValueError(f"Expected exactly 15 golden test cases, found {len(self.cases)}.")

        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate test case IDs detected in golden dataset.")

        standard_cases = [c for c in self.cases if c.category == "standard"]
        adversarial_cases = [c for c in self.cases if c.category != "standard"]
        if len(standard_cases) != 10:
            raise ValueError(f"Expected 10 standard cases, found {len(standard_cases)}.")
        if len(adversarial_cases) != 5:
            raise ValueError(f"Expected 5 adversarial cases, found {len(adversarial_cases)}.")

        present_adv = {c.category for c in adversarial_cases}
        missing_adv = REQUIRED_ADVERSARIAL_CATEGORIES - present_adv
        if missing_adv:
            raise ValueError(f"Missing required adversarial categories: {sorted(missing_adv)}")

        return self
