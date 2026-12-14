"""7-node LangGraph StateGraph definition for multi-agent insurance support."""

from __future__ import annotations

from typing import Any, Dict

from langgraph.graph import END, StateGraph

from src.llm_client import InsuranceLLMClient, extract_entities
from src.retriever import InsuranceFAQRetriever
from src.schemas import GraphState
from src.tools import InsuranceToolkit

AGENT_LABELS = {
    "supervisor_agent": "Supervisor",
    "policy_agent": "Policy Agent",
    "billing_agent": "Billing Agent",
    "claims_agent": "Claims Agent",
    "general_help_agent": "General Help (FAQ RAG)",
    "human_escalation_agent": "Human Escalation",
    "final_answer_agent": "Final Answer",
}


def build_support_graph(
    toolkit: InsuranceToolkit,
    retriever: InsuranceFAQRetriever,
    llm_client: InsuranceLLMClient,
    max_iterations: int = 3,
):
    """Build and compile the 7-node LangGraph multi-agent workflow."""

    def supervisor_agent(state: GraphState) -> Dict[str, Any]:
        n_iter = int(state.get("n_iteration", 0)) + 1
        routing_path = [*state.get("routing_path", []), AGENT_LABELS["supervisor_agent"]]
        history = list(state.get("conversation_history", []))

        # Extract any newly mentioned IDs from query or clarification reply
        combined_text = " ".join(
            part
            for part in [state.get("user_query", ""), state.get("user_clarification") or ""]
            if part
        )
        extracted = extract_entities(combined_text)
        policy_number = extracted["policy_number"] or state.get("policy_number")
        customer_id = extracted["customer_id"] or state.get("customer_id")
        claim_id = extracted["claim_id"] or state.get("claim_id")

        # Safety loop cap: escalate cleanly without mutating state in place
        if n_iter >= max_iterations:
            reason = f"Maximum routing iterations ({max_iterations}) reached without full resolution."
            return {
                "n_iteration": n_iter,
                "routing_path": routing_path,
                "next_agent": "human_escalation_agent",
                "requires_human_escalation": True,
                "escalation_reason": reason,
                "reasoning": reason,
                "needs_clarification": False,
                "policy_number": policy_number,
                "customer_id": customer_id,
                "claim_id": claim_id,
                "conversation_history": [
                    *history,
                    {"role": "supervisor_agent", "content": f"Safety cap reached: {reason}"},
                ],
            }

        enriched_state = {
            **state,
            "n_iteration": n_iter,
            "policy_number": policy_number,
            "customer_id": customer_id,
            "claim_id": claim_id,
        }
        decision = llm_client.decide_route(enriched_state)

        # Non-blocking clarification pause: return to caller/UI and resume on next user turn
        if decision.next_agent == "clarify":
            question = (
                decision.clarification_question
                or "Could you please provide your policy number, customer ID, or claim ID?"
            )
            return {
                "n_iteration": n_iter,
                "routing_path": routing_path,
                "next_agent": "clarify",
                "needs_clarification": True,
                "clarification_question": question,
                "reasoning": decision.reasoning,
                "final_response": question,
                "status": "needs_clarification",
                "policy_number": policy_number,
                "customer_id": customer_id,
                "claim_id": claim_id,
                "messages": [("assistant", question)],
                "conversation_history": [
                    *history,
                    {"role": "assistant", "content": question},
                ],
            }

        if decision.next_agent == "human_escalation_agent":
            reason = (
                decision.escalation_reason
                or decision.reasoning
                or "Customer requested human specialist assistance."
            )
            return {
                "n_iteration": n_iter,
                "routing_path": routing_path,
                "next_agent": "human_escalation_agent",
                "requires_human_escalation": True,
                "escalation_reason": reason,
                "reasoning": decision.reasoning,
                "task": decision.task or state.get("user_query", ""),
                "needs_clarification": False,
                "policy_number": policy_number,
                "customer_id": customer_id,
                "claim_id": claim_id,
                "conversation_history": [
                    *history,
                    {"role": "supervisor_agent", "content": f"Escalating to human support: {reason}"},
                ],
            }

        if decision.next_agent == "end":
            return {
                "n_iteration": n_iter,
                "routing_path": routing_path,
                "next_agent": "end",
                "reasoning": decision.reasoning or "Specialist resolved the customer inquiry.",
                "needs_clarification": False,
                "policy_number": policy_number,
                "customer_id": customer_id,
                "claim_id": claim_id,
            }

        return {
            "n_iteration": n_iter,
            "routing_path": routing_path,
            "next_agent": decision.next_agent,
            "task": decision.task or state.get("user_query", ""),
            "reasoning": decision.reasoning,
            "needs_clarification": False,
            "policy_number": policy_number,
            "customer_id": customer_id,
            "claim_id": claim_id,
            "conversation_history": [
                *history,
                {
                    "role": "supervisor_agent",
                    "content": f"Routed to {decision.next_agent}: {decision.reasoning}",
                },
            ],
        }

    def policy_agent_node(state: GraphState) -> Dict[str, Any]:
        toolkit.clear_traces()
        response = llm_client.run_specialist(
            agent_name="policy_agent",
            task=state.get("task") or state.get("user_query", ""),
            state=dict(state),
            tool_schemas=toolkit.get_openai_tool_schemas("policy_agent"),
            tool_functions=toolkit.get_tool_dispatch("policy_agent"),
        )
        new_traces = toolkit.drain_traces()
        return {
            "messages": [("assistant", response)],
            "specialist_agent": "policy_agent",
            "specialist_response": response,
            "routing_path": [*state.get("routing_path", []), AGENT_LABELS["policy_agent"]],
            "tool_traces": [*state.get("tool_traces", []), *new_traces],
            "conversation_history": [
                *state.get("conversation_history", []),
                {"role": "policy_agent", "content": response},
            ],
        }

    def billing_agent_node(state: GraphState) -> Dict[str, Any]:
        toolkit.clear_traces()
        response = llm_client.run_specialist(
            agent_name="billing_agent",
            task=state.get("task") or state.get("user_query", ""),
            state=dict(state),
            tool_schemas=toolkit.get_openai_tool_schemas("billing_agent"),
            tool_functions=toolkit.get_tool_dispatch("billing_agent"),
        )
        new_traces = toolkit.drain_traces()
        return {
            "messages": [("assistant", response)],
            "specialist_agent": "billing_agent",
            "specialist_response": response,
            "routing_path": [*state.get("routing_path", []), AGENT_LABELS["billing_agent"]],
            "tool_traces": [*state.get("tool_traces", []), *new_traces],
            "conversation_history": [
                *state.get("conversation_history", []),
                {"role": "billing_agent", "content": response},
            ],
        }

    def claims_agent_node(state: GraphState) -> Dict[str, Any]:
        toolkit.clear_traces()
        response = llm_client.run_specialist(
            agent_name="claims_agent",
            task=state.get("task") or state.get("user_query", ""),
            state=dict(state),
            tool_schemas=toolkit.get_openai_tool_schemas("claims_agent"),
            tool_functions=toolkit.get_tool_dispatch("claims_agent"),
        )
        new_traces = toolkit.drain_traces()
        return {
            "messages": [("assistant", response)],
            "specialist_agent": "claims_agent",
            "specialist_response": response,
            "routing_path": [*state.get("routing_path", []), AGENT_LABELS["claims_agent"]],
            "tool_traces": [*state.get("tool_traces", []), *new_traces],
            "conversation_history": [
                *state.get("conversation_history", []),
                {"role": "claims_agent", "content": response},
            ],
        }

    def general_help_agent_node(state: GraphState) -> Dict[str, Any]:
        query = state.get("user_query", "")
        faqs = retriever.retrieve(query, top_k=3)
        response = llm_client.generate_general_help(
            user_query=query,
            faqs=faqs,
            history=state.get("conversation_history", []),
        )
        faq_trace = {
            "tool_name": f"faq_retriever ({retriever.backend})",
            "arguments": {"query": query, "top_k": 3},
            "row_count": len(faqs),
            "summary": (
                f"Retrieved {len(faqs)} FAQs (top match: {faqs[0]['id']} @ {faqs[0]['score']:.3f})."
                if faqs
                else "No matching FAQs retrieved."
            ),
            "records": [
                {
                    "id": f["id"],
                    "category": f["category"],
                    "question": f["question"],
                    "score": f["score"],
                }
                for f in faqs
            ],
            "ok": bool(faqs),
        }
        return {
            "messages": [("assistant", response)],
            "specialist_agent": "general_help_agent",
            "specialist_response": response,
            "retrieved_faqs": faqs,
            "routing_path": [*state.get("routing_path", []), AGENT_LABELS["general_help_agent"]],
            "tool_traces": [*state.get("tool_traces", []), faq_trace],
            "conversation_history": [
                *state.get("conversation_history", []),
                {"role": "general_help_agent", "content": response},
            ],
        }

    def human_escalation_agent_node(state: GraphState) -> Dict[str, Any]:
        reason = state.get("escalation_reason") or "Customer requested human specialist assistance."
        response = llm_client.generate_escalation(
            user_query=state.get("user_query", ""),
            reason=reason,
            history=state.get("conversation_history", []),
        )
        return {
            "messages": [("assistant", response)],
            "specialist_agent": "human_escalation_agent",
            "final_response": response,
            "requires_human_escalation": True,
            "escalation_reason": reason,
            "needs_clarification": False,
            "status": "escalated",
            "routing_path": [
                *state.get("routing_path", []),
                AGENT_LABELS["human_escalation_agent"],
            ],
            "conversation_history": [
                *state.get("conversation_history", []),
                {"role": "human_escalation_agent", "content": response},
            ],
        }

    def final_answer_agent_node(state: GraphState) -> Dict[str, Any]:
        specialist_agent = state.get("specialist_agent") or "general_help_agent"
        specialist_response = state.get("specialist_response") or "I could not generate an answer."
        final_response = llm_client.synthesize_final_answer(
            user_query=state.get("user_query", ""),
            specialist_agent=specialist_agent,
            specialist_response=specialist_response,
            history=state.get("conversation_history", []),
        )
        return {
            "messages": [("assistant", final_response)],
            "final_response": final_response,
            "needs_clarification": False,
            "status": "resolved",
            "routing_path": [*state.get("routing_path", []), AGENT_LABELS["final_answer_agent"]],
            "conversation_history": [
                *state.get("conversation_history", []),
                {"role": "assistant", "content": final_response},
            ],
        }

    def route_from_supervisor(state: GraphState) -> str:
        if state.get("needs_clarification") or state.get("next_agent") == "clarify":
            return "clarify"
        if state.get("requires_human_escalation"):
            return "human_escalation_agent"
        return state.get("next_agent") or "general_help_agent"

    workflow = StateGraph(GraphState)
    workflow.add_node("supervisor_agent", supervisor_agent)
    workflow.add_node("policy_agent", policy_agent_node)
    workflow.add_node("billing_agent", billing_agent_node)
    workflow.add_node("claims_agent", claims_agent_node)
    workflow.add_node("general_help_agent", general_help_agent_node)
    workflow.add_node("human_escalation_agent", human_escalation_agent_node)
    workflow.add_node("final_answer_agent", final_answer_agent_node)

    workflow.set_entry_point("supervisor_agent")
    workflow.add_conditional_edges(
        "supervisor_agent",
        route_from_supervisor,
        {
            "clarify": END,
            "policy_agent": "policy_agent",
            "billing_agent": "billing_agent",
            "claims_agent": "claims_agent",
            "general_help_agent": "general_help_agent",
            "human_escalation_agent": "human_escalation_agent",
            "end": "final_answer_agent",
        },
    )

    for specialist in ("policy_agent", "billing_agent", "claims_agent", "general_help_agent"):
        workflow.add_edge(specialist, "supervisor_agent")

    workflow.add_edge("final_answer_agent", END)
    workflow.add_edge("human_escalation_agent", END)

    return workflow.compile()
