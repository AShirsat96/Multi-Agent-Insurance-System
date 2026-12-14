"""Typed state definitions, Pydantic schemas, and safe JSON parsers."""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import add_messages
from pydantic import BaseModel, Field, ValidationError

AgentRoute = Literal[
    "policy_agent",
    "billing_agent",
    "claims_agent",
    "general_help_agent",
    "human_escalation_agent",
    "clarify",
    "end",
]

VALID_AGENTS = {
    "policy_agent",
    "billing_agent",
    "claims_agent",
    "general_help_agent",
    "human_escalation_agent",
    "clarify",
    "end",
}


class GraphState(TypedDict, total=False):
    """Explicit LangGraph state schema ensuring no keys are dropped between nodes."""

    # Core conversation & LangGraph messages
    messages: Annotated[List[Any], add_messages]
    user_query: str
    next_agent: str
    conversation_history: List[Dict[str, str]]
    n_iteration: int

    # Non-blocking clarification flow
    needs_clarification: bool
    clarification_question: Optional[str]
    user_clarification: Optional[str]

    # Escalation tracking
    requires_human_escalation: bool
    escalation_reason: Optional[str]

    # Retrieval, tool telemetry, and final output
    retrieved_faqs: List[Dict[str, Any]]
    tool_traces: List[Dict[str, Any]]
    final_response: Optional[str]

    # Routing & extracted context metadata
    routing_path: List[str]
    task: Optional[str]
    reasoning: Optional[str]
    specialist_agent: Optional[str]
    specialist_response: Optional[str]
    policy_number: Optional[str]
    customer_id: Optional[str]
    claim_id: Optional[str]
    status: str


class SupervisorDecision(BaseModel):
    """Structured routing decision emitted by the Supervisor Agent."""

    next_agent: AgentRoute = Field(
        default="general_help_agent",
        description="Target specialist agent, 'clarify' to ask a follow-up, or 'end' when resolved.",
    )
    reasoning: str = Field(
        default="",
        description="Short explanation of why this routing decision was made.",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Concise question for the user when next_agent == 'clarify'.",
    )
    escalation_reason: Optional[str] = Field(
        default=None,
        description="Reason for escalation when next_agent == 'human_escalation_agent'.",
    )
    task: Optional[str] = Field(
        default=None,
        description="Concise instruction passed to the selected specialist agent.",
    )


class ToolTrace(BaseModel):
    """Structured telemetry record for a single tool or retrieval execution."""

    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    row_count: int = 0
    summary: str = ""
    records: List[Dict[str, Any]] = Field(default_factory=list)
    ok: bool = True


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _strip_code_fences(raw_text: str) -> str:
    """Strip markdown code fences (e.g. ```json ... ```) from LLM output."""
    text = (raw_text or "").strip()
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract and decode the first JSON object from cleaned text."""
    if not text:
        return None

    try:
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            return None
    return None


def parse_supervisor_json(raw_text: str) -> SupervisorDecision:
    """Parse supervisor JSON safely, stripping markdown fences and normalizing fields."""
    cleaned = _strip_code_fences(raw_text)
    data = _extract_json_object(cleaned)
    if not data:
        return SupervisorDecision(
            next_agent="general_help_agent",
            reasoning="Fallback route: unable to parse structured JSON from supervisor output.",
            task="Assist the user with their general insurance inquiry.",
        )

    # Normalize common alias keys from LLM outputs
    normalized: Dict[str, Any] = dict(data)
    if "reasoning" not in normalized and "justification" in normalized:
        normalized["reasoning"] = normalized["justification"]
    if "next_agent" not in normalized and "agent" in normalized:
        normalized["next_agent"] = normalized["agent"]

    next_agent = str(normalized.get("next_agent", "general_help_agent")).strip().lower()
    if next_agent == "final_answer_agent":
        next_agent = "end"
    elif next_agent not in VALID_AGENTS:
        next_agent = "general_help_agent"
    normalized["next_agent"] = next_agent

    if normalized.get("clarification_question") and next_agent != "clarify":
        normalized["next_agent"] = "clarify"

    try:
        return SupervisorDecision(**normalized)
    except ValidationError:
        return SupervisorDecision(
            next_agent=next_agent if next_agent in VALID_AGENTS else "general_help_agent",
            reasoning=str(normalized.get("reasoning", "Parsed with partial fallback.")),
            clarification_question=normalized.get("clarification_question"),
            escalation_reason=normalized.get("escalation_reason"),
            task=normalized.get("task"),
        )
