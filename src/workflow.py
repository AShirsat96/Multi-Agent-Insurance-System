"""High-level multi-turn workflow orchestrator wrapping the compiled LangGraph app."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import Settings, get_settings
from src.database import ensure_database
from src.graph import build_support_graph
from src.llm_client import InsuranceLLMClient, LLMMode, extract_entities
from src.retriever import InsuranceFAQRetriever
from src.schemas import GraphState
from src.tools import InsuranceToolkit


@dataclass
class ConversationSession:
    """Persistent multi-turn session state carried across user turns (e.g., in Streamlit)."""

    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    awaiting_clarification: bool = False
    pending_user_query: Optional[str] = None
    clarification_question: Optional[str] = None
    policy_number: Optional[str] = None
    customer_id: Optional[str] = None
    claim_id: Optional[str] = None


@dataclass
class WorkflowResult:
    """Structured result returned after executing a single conversational turn."""

    final_response: str
    routed_agent: str
    routing_path: List[str]
    n_iteration: int
    status: str  # "resolved" | "needs_clarification" | "escalated"
    reasoning: str
    needs_clarification: bool
    clarification_question: Optional[str]
    requires_human_escalation: bool
    escalation_reason: Optional[str]
    retrieved_faqs: List[Dict[str, Any]]
    tool_traces: List[Dict[str, Any]]
    conversation_history: List[Dict[str, str]]
    mode: LLMMode
    session: ConversationSession


class InsuranceSupportWorkflow:
    """Entrypoint for running the multi-agent insurance workflow in Offline or OpenAI mode."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        mode: Optional[LLMMode] = None,
        db_path: Optional[str | Path] = None,
        use_chromadb: Optional[bool] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = Path(db_path) if db_path is not None else self.settings.insurance_db_path
        ensure_database(self.db_path)

        requested_mode: LLMMode = mode or (
            "openai" if self.settings.has_openai_key else "offline"
        )
        self.toolkit = InsuranceToolkit(self.db_path)
        self.retriever = InsuranceFAQRetriever(
            use_chromadb=(
                self.settings.enable_chromadb if use_chromadb is None else use_chromadb
            ),
            chroma_db_path=self.settings.chroma_db_path,
        )
        self.llm_client = InsuranceLLMClient(
            mode=requested_mode,
            api_key=self.settings.openai_api_key,
            model=self.settings.openai_model,
        )
        self.mode: LLMMode = self.llm_client.mode
        self.graph = build_support_graph(
            toolkit=self.toolkit,
            retriever=self.retriever,
            llm_client=self.llm_client,
            max_iterations=self.settings.max_iterations,
        )

    def run_turn(
        self,
        user_message: str,
        session: Optional[ConversationSession] = None,
    ) -> WorkflowResult:
        """Process one user turn, seamlessly resuming if awaiting clarification."""
        active_session = session or ConversationSession()
        cleaned_message = (user_message or "").strip()

        extracted = extract_entities(cleaned_message)

        if active_session.awaiting_clarification:
            effective_query = active_session.pending_user_query or cleaned_message
            user_clarification: Optional[str] = cleaned_message
            policy_number = extracted["policy_number"] or active_session.policy_number
            customer_id = extracted["customer_id"] or active_session.customer_id
            claim_id = extracted["claim_id"] or active_session.claim_id
        else:
            effective_query = cleaned_message
            user_clarification = None
            policy_number = extracted["policy_number"]
            customer_id = extracted["customer_id"]
            claim_id = extracted["claim_id"]

        updated_history = [
            *active_session.conversation_history,
            {"role": "user", "content": cleaned_message},
        ]

        initial_state: GraphState = {
            "messages": [("user", cleaned_message)],
            "user_query": effective_query,
            "next_agent": "supervisor_agent",
            "conversation_history": updated_history,
            "n_iteration": 0,
            "needs_clarification": False,
            "clarification_question": None,
            "user_clarification": user_clarification,
            "requires_human_escalation": False,
            "escalation_reason": None,
            "retrieved_faqs": [],
            "tool_traces": [],
            "final_response": None,
            "routing_path": [],
            "task": None,
            "reasoning": "",
            "specialist_agent": None,
            "specialist_response": None,
            "policy_number": policy_number,
            "customer_id": customer_id,
            "claim_id": claim_id,
            "status": "in_progress",
        }

        final_state: Dict[str, Any] = self.graph.invoke(initial_state)

        needs_clarification = bool(final_state.get("needs_clarification", False))
        requires_escalation = bool(final_state.get("requires_human_escalation", False))

        if needs_clarification:
            status = "needs_clarification"
            routed_agent = "supervisor_agent (clarification)"
        elif requires_escalation:
            status = "escalated"
            routed_agent = "human_escalation_agent"
        else:
            status = final_state.get("status") or "resolved"
            routed_agent = final_state.get("specialist_agent") or "general_help_agent"

        next_session = ConversationSession(
            conversation_history=list(final_state.get("conversation_history", updated_history)),
            awaiting_clarification=needs_clarification,
            pending_user_query=effective_query if needs_clarification else None,
            clarification_question=final_state.get("clarification_question") if needs_clarification else None,
            policy_number=final_state.get("policy_number") or policy_number,
            customer_id=final_state.get("customer_id") or customer_id,
            claim_id=final_state.get("claim_id") or claim_id,
        )

        return WorkflowResult(
            final_response=final_state.get("final_response") or "",
            routed_agent=routed_agent,
            routing_path=list(final_state.get("routing_path", [])),
            n_iteration=int(final_state.get("n_iteration", 0)),
            status=status,
            reasoning=final_state.get("reasoning") or "",
            needs_clarification=needs_clarification,
            clarification_question=final_state.get("clarification_question"),
            requires_human_escalation=requires_escalation,
            escalation_reason=final_state.get("escalation_reason"),
            retrieved_faqs=list(final_state.get("retrieved_faqs", [])),
            tool_traces=list(final_state.get("tool_traces", [])),
            conversation_history=next_session.conversation_history,
            mode=self.mode,
            session=next_session,
        )
