"""End-to-end LangGraph integration tests in Offline Deterministic Mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.config import Settings
from src.database import seed_database
from src.graph import build_support_graph
from src.llm_client import InsuranceLLMClient
from src.retriever import InsuranceFAQRetriever
from src.schemas import SupervisorDecision
from src.tools import InsuranceToolkit
from src.workflow import InsuranceSupportWorkflow


def _make_offline_workflow(tmp_path: Path) -> InsuranceSupportWorkflow:
    db_path = seed_database(tmp_path / "test_insurance.db", seed=42)
    settings = Settings(
        openai_api_key=None,
        openai_model="gpt-4o-mini",
        insurance_db_path=db_path,
        max_iterations=3,
    )
    return InsuranceSupportWorkflow(settings=settings, mode="offline", db_path=db_path)


def test_policy_agent_routing_and_history_update(tmp_path: Path) -> None:
    workflow = _make_offline_workflow(tmp_path)
    result = workflow.run_turn(
        "What are the vehicle details, liability limit, and deductibles for policy POL000002?"
    )

    assert result.status == "resolved"
    assert result.routed_agent == "policy_agent"
    assert result.requires_human_escalation is False
    assert result.routing_path == ["Supervisor", "Policy Agent", "Supervisor", "Final Answer"]
    assert "Honda" in result.final_response
    assert "CR-V" in result.final_response
    assert "300,000" in result.final_response
    assert any(entry["role"] == "policy_agent" for entry in result.conversation_history)
    assert len(result.tool_traces) == 2


def test_billing_agent_overdue_and_payment_history(tmp_path: Path) -> None:
    workflow = _make_offline_workflow(tmp_path)
    result = workflow.run_turn(
        "Show my overdue balance and payment history for policy POL000001."
    )

    assert result.status == "resolved"
    assert result.routed_agent == "billing_agent"
    assert result.routing_path == ["Supervisor", "Billing Agent", "Supervisor", "Final Answer"]
    assert "371.00" in result.final_response
    assert "OVERDUE" in result.final_response
    assert "PENDING" in result.final_response
    assert "PAY000001" in result.final_response
    assert any(t["tool_name"] == "get_billing_info" for t in result.tool_traces)
    assert any(t["tool_name"] == "get_payment_history" for t in result.tool_traces)


def test_claims_agent_routing_and_history_update(tmp_path: Path) -> None:
    workflow = _make_offline_workflow(tmp_path)
    result = workflow.run_turn("What is the current status of claim CLM000001?")

    assert result.status == "resolved"
    assert result.routed_agent == "claims_agent"
    assert result.requires_human_escalation is False
    assert result.routing_path == ["Supervisor", "Claims Agent", "Supervisor", "Final Answer"]
    assert "CLM000001" in result.final_response
    assert "Under Review" in result.final_response
    assert "4,850.00" in result.final_response
    assert any(entry["role"] == "claims_agent" for entry in result.conversation_history)


def test_general_faq_rag_routing(tmp_path: Path) -> None:
    workflow = _make_offline_workflow(tmp_path)
    result = workflow.run_turn(
        "What is the difference between comprehensive and collision coverage?"
    )

    assert result.status == "resolved"
    assert result.routed_agent == "general_help_agent"
    assert result.routing_path == [
        "Supervisor",
        "General Help (FAQ RAG)",
        "Supervisor",
        "Final Answer",
    ]
    assert len(result.retrieved_faqs) == 3
    assert "comprehensive" in result.final_response.lower()
    assert "collision" in result.final_response.lower()


def test_multi_turn_clarification_pause_and_resume(tmp_path: Path) -> None:
    workflow = _make_offline_workflow(tmp_path)

    # Turn 1: Missing policy/customer ID -> pauses cleanly without blocking input()
    turn1 = workflow.run_turn("When is my next payment due and do I have an overdue balance?")
    assert turn1.status == "needs_clarification"
    assert turn1.needs_clarification is True
    assert turn1.clarification_question is not None
    assert turn1.session.awaiting_clarification is True
    assert turn1.routing_path == ["Supervisor"]

    # Turn 2: User supplies policy number -> resumes and resolves via Billing Agent
    turn2 = workflow.run_turn("POL000001", session=turn1.session)
    assert turn2.status == "resolved"
    assert turn2.needs_clarification is False
    assert turn2.session.awaiting_clarification is False
    assert turn2.routed_agent == "billing_agent"
    assert turn2.routing_path == ["Supervisor", "Billing Agent", "Supervisor", "Final Answer"]
    assert "371.00" in turn2.final_response
    assert "BILL000001" in turn2.final_response

    # Turn 3: Unrelated follow-up question in same session routes cleanly to General FAQ
    turn3 = workflow.run_turn("What is subrogation?", session=turn2.session)
    assert turn3.status == "resolved"
    assert turn3.routed_agent == "general_help_agent"
    assert "subrogation" in turn3.final_response.lower()


def test_human_escalation_trigger(tmp_path: Path) -> None:
    workflow = _make_offline_workflow(tmp_path)
    result = workflow.run_turn(
        "I noticed a fraudulent charge and want to speak with a human supervisor immediately."
    )

    assert result.status == "escalated"
    assert result.requires_human_escalation is True
    assert result.routed_agent == "human_escalation_agent"
    assert result.routing_path == ["Supervisor", "Human Escalation"]
    assert result.escalation_reason is not None


def test_iteration_safety_cap_escalates_cleanly(tmp_path: Path) -> None:
    """Verify n_iteration >= 3 safety cap escalates to human without state mutation issues."""
    db_path = seed_database(tmp_path / "loop_cap.db", seed=42)
    toolkit = InsuranceToolkit(db_path)
    retriever = InsuranceFAQRetriever(use_chromadb=False)

    class AlwaysLoopingClient(InsuranceLLMClient):
        def decide_route(self, state: Dict[str, Any]) -> SupervisorDecision:
            return SupervisorDecision(
                next_agent="policy_agent",
                reasoning="Simulated indecisive supervisor loop.",
                task="Check POL000002",
            )

    graph = build_support_graph(
        toolkit=toolkit,
        retriever=retriever,
        llm_client=AlwaysLoopingClient(mode="offline"),
        max_iterations=3,
    )
    final_state = graph.invoke(
        {
            "messages": [("user", "Check policy POL000002")],
            "user_query": "Check policy POL000002",
            "conversation_history": [{"role": "user", "content": "Check policy POL000002"}],
            "n_iteration": 0,
            "needs_clarification": False,
            "requires_human_escalation": False,
            "retrieved_faqs": [],
            "tool_traces": [],
            "routing_path": [],
            "policy_number": "POL000002",
        }
    )

    assert final_state["n_iteration"] == 3
    assert final_state["requires_human_escalation"] is True
    assert final_state["status"] == "escalated"
    assert final_state["routing_path"][-1] == "Human Escalation"
    assert "Maximum routing iterations" in (final_state["escalation_reason"] or "")
