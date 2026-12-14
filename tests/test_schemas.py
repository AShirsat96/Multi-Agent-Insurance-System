"""Tests for GraphState completeness, SupervisorDecision parsing, and safe config loading."""

from __future__ import annotations

from pathlib import Path

from src.config import get_settings
from src.schemas import GraphState, SupervisorDecision, parse_supervisor_json


def test_graph_state_declares_all_required_keys() -> None:
    required_keys = {
        "messages",
        "user_query",
        "next_agent",
        "conversation_history",
        "n_iteration",
        "needs_clarification",
        "clarification_question",
        "user_clarification",
        "requires_human_escalation",
        "escalation_reason",
        "retrieved_faqs",
        "tool_traces",
        "final_response",
    }
    declared = set(GraphState.__annotations__.keys())
    assert required_keys.issubset(declared)


def test_parse_supervisor_json_strips_markdown_fences() -> None:
    raw = """Here is my decision:
```json
{
  "next_agent": "billing_agent",
  "justification": "User asked for overdue invoice details on POL000001.",
  "task": "Check overdue invoices for POL000001"
}
```"""
    decision = parse_supervisor_json(raw)
    assert isinstance(decision, SupervisorDecision)
    assert decision.next_agent == "billing_agent"
    assert "overdue" in decision.reasoning.lower()
    assert decision.task == "Check overdue invoices for POL000001"


def test_parse_supervisor_json_handles_malformed_text_gracefully() -> None:
    decision = parse_supervisor_json("not valid json at all")
    assert decision.next_agent == "general_help_agent"
    assert decision.reasoning


def test_config_supports_openai_api_key_and_legacy_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPEN_AI_KEY", "legacy-test-key")
    settings = get_settings(env_file=tmp_path / "nonexistent.env")
    assert settings.openai_api_key == "legacy-test-key"
    assert settings.has_openai_key is True

    monkeypatch.setenv("OPENAI_API_KEY", "standard-test-key")
    settings_primary = get_settings(env_file=tmp_path / "nonexistent.env")
    assert settings_primary.openai_api_key == "standard-test-key"
    assert not (tmp_path / "insurance_agent.log").exists()
