"""Schemas: what the model must return, and what the service returns."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Citation(Strict):
    chunk_id: str
    quote: str = Field(min_length=8, description="Exact words copied from that chunk")


class Claim(Strict):
    text: str = Field(min_length=3, description="One factual statement")
    citations: list[Citation] = Field(description="Supporting chunks; may be empty only for tool facts")
    tool_refs: list[str] = Field(description="Refs such as T1 of tool results this claim relies on")
    meat: list[Literal["monitored", "evaluated", "assessed", "treated"]] = Field(
        default=[], description="For a supported diagnosis: the MEAT elements shown in the quoted note. Otherwise empty")


class ModelAnswer(Strict):
    status: Literal["answered", "partial", "insufficient_context"]
    claims: list[Claim]
    missing_information: list[str]
    confidence: Literal["high", "medium", "low"]


def answer_schema() -> dict:
    """ModelAnswer as JSON schema with $ref inlined; some models never see $defs."""
    schema = ModelAnswer.model_json_schema()
    defs = schema.pop("$defs", {})

    def inline(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(defs[node["$ref"].split("/")[-1]])
            return {k: inline(v) for k, v in node.items() if k != "title"}
        return [inline(v) for v in node] if isinstance(node, list) else node

    return inline(schema)


class ToolCall(Strict):
    ref: str
    name: str
    arguments: str
    ok: bool
    output: dict


class Source(Strict):
    chunk_id: str
    title: str
    section: str
    score: float


class Usage(Strict):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    repairs: int = 0
    latency_ms: int = 0            # total, including the wait below
    retry_wait_ms: int = 0         # time spent waiting after rate limits or provider errors
    estimated_cost_usd: float = 0.0


class ServiceResponse(Strict):
    request_id: str
    status: Literal["answered", "partial", "insufficient_context", "error"]
    answer: str
    claims: list[Claim]
    confidence: Literal["high", "medium", "low"]
    missing_information: list[str]
    second_check: Literal["passed", "rejected", "unavailable", "not_run"]   # did a second model agree?
    needs_human_review: bool
    review_reasons: list[str]
    rejected_checks: list[str]     # rules that earlier drafts of this answer failed
    tool_calls: list[ToolCall]
    retrieved: list[Source]
    usage: Usage
    model: str
    prompt_version: str
