"""Dual-mode LLM client: Offline Deterministic Demo Mode + Live OpenAI Mode."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from openai import OpenAI

from src.schemas import SupervisorDecision, parse_supervisor_json

LLMMode = Literal["offline", "openai"]

POLICY_RE = re.compile(r"\bPOL\d{4,8}\b", re.IGNORECASE)
CUSTOMER_RE = re.compile(r"\bCUST\d{3,8}\b", re.IGNORECASE)
CLAIM_RE = re.compile(r"\bCLM\d{4,8}\b", re.IGNORECASE)

ESCALATION_KEYWORDS = (
    "human",
    "representative",
    "supervisor",
    "manager",
    "real person",
    "live agent",
    "speak to someone",
    "talk to someone",
    "complaint",
    "fraud",
    "fraudulent",
    "scam",
    "unauthorized",
    "attorney",
    "lawyer",
    "lawsuit",
    "sue",
    "legal action",
    "furious",
    "unacceptable",
    "escalate",
)

CLAIMS_KEYWORDS = (
    "claim",
    "claims",
    "clm",
    "accident",
    "adjuster",
    "settlement",
    "estimated loss",
    "file a claim",
    "claim status",
)

BILLING_KEYWORDS = (
    "bill",
    "billing",
    "invoice",
    "payment",
    "payments",
    "overdue",
    "balance",
    "due date",
    "next payment",
    "amount due",
    "pay history",
    "payment history",
    "past due",
    "autopay",
)

POLICY_KEYWORDS = (
    "policy",
    "coverage",
    "deductible",
    "vehicle",
    "vin",
    "car",
    "auto policy",
    "liability limit",
    "premium",
    "endorsement",
    "rental car",
    "uninsured motorist",
)

GENERAL_FAQ_PHRASES = (
    "what is ",
    "what are ",
    "what does ",
    "how does ",
    "how do ",
    "explain ",
    "difference between",
    "in general",
    "define ",
    "subrogation",
    "grace period",
    "underwriting",
    "comprehensive vs",
    "term life",
    "whole life",
    "rider",
    "riders",
    "appeal",
    "umbrella",
    "actual cash value",
    "replacement cost",
    "coinsurance",
    "copay",
)

ACCOUNT_PRONOUNS = (
    "my ",
    "mine",
    "our ",
    "for policy",
    "for customer",
    "for claim",
    "on policy",
    "on my",
    "status of",
    "check my",
    "show my",
    "show me my",
)

SUPERVISOR_SYSTEM_PROMPT = """You are the Supervisor Agent for an enterprise insurance support desk.
Review the conversation history and extracted entities, then choose the single best next step.

Available routes for `next_agent`:
- "policy_agent": specific customer policy details, vehicle info, deductibles, limits, or endorsements (requires policy_number or customer_id).
- "billing_agent": specific customer invoices, overdue/pending balances, due dates, or payment history (requires policy_number or customer_id).
- "claims_agent": specific customer claim status, incident details, or loss estimates (requires claim_id, policy_number, or customer_id).
- "general_help_agent": general insurance concepts, FAQs, coverage definitions, or policy terminology (no ID needed).
- "human_escalation_agent": explicit request for a human/supervisor, formal complaints, suspected fraud, or legal threats.
- "clarify": ONLY when the user asks for account-specific policy/billing/claims info and NO relevant ID (policy_number, customer_id, claim_id) appears anywhere in the conversation history. Provide a concise `clarification_question` (<= 20 words).
- "end": when a specialist agent has already answered the user's question in the conversation history.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "next_agent": "<one of the 7 routes above>",
  "reasoning": "<short justification>",
  "task": "<concise task for the specialist, or null>",
  "clarification_question": "<question if next_agent == 'clarify', else null>",
  "escalation_reason": "<reason if next_agent == 'human_escalation_agent', else null>"
}
"""


def extract_entities(text: str) -> Dict[str, Optional[str]]:
    """Extract policy_number, customer_id, and claim_id from text."""
    policy_match = POLICY_RE.search(text or "")
    customer_match = CUSTOMER_RE.search(text or "")
    claim_match = CLAIM_RE.search(text or "")
    return {
        "policy_number": policy_match.group(0).upper() if policy_match else None,
        "customer_id": customer_match.group(0).upper() if customer_match else None,
        "claim_id": claim_match.group(0).upper() if claim_match else None,
    }


def format_history(history: List[Dict[str, str]]) -> str:
    """Render structured conversation history cleanly for LLM prompts."""
    if not history:
        return "(empty)"
    lines = []
    for entry in history:
        role = entry.get("role", "unknown")
        content = entry.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class InsuranceLLMClient:
    """Unified client supporting Offline Deterministic Mode and Live OpenAI Mode."""

    def __init__(
        self,
        mode: LLMMode = "offline",
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
    ) -> None:
        self.model = model
        self.api_key = api_key
        if mode == "openai" and api_key:
            self.mode: LLMMode = "openai"
            self._client: Optional[OpenAI] = OpenAI(api_key=api_key)
        else:
            self.mode = "offline"
            self._client = None

    # ------------------------------------------------------------------
    # Supervisor routing
    # ------------------------------------------------------------------
    def decide_route(self, state: Dict[str, Any]) -> SupervisorDecision:
        """Choose the next agent, clarification pause, escalation, or end."""
        if self.mode == "openai" and self._client is not None:
            return self._decide_route_openai(state)
        return self._decide_route_offline(state)

    def _decide_route_openai(self, state: Dict[str, Any]) -> SupervisorDecision:
        history = state.get("conversation_history", [])
        user_prompt = (
            f"Current User Query: {state.get('user_query', '')}\n"
            f"Extracted Entities: policy_number={state.get('policy_number')}, "
            f"customer_id={state.get('customer_id')}, claim_id={state.get('claim_id')}\n"
            f"Specialist Already Responded This Turn: {bool(state.get('specialist_response'))}\n\n"
            f"Conversation History:\n{format_history(history)}"
        )
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw_content = response.choices[0].message.content or ""
        return parse_supervisor_json(raw_content)

    def _decide_route_offline(self, state: Dict[str, Any]) -> SupervisorDecision:
        """Deterministic rule-based router for zero-key demo & automated testing."""
        # If a specialist already produced an answer during this graph invocation, finish cleanly
        if state.get("specialist_response"):
            specialist = state.get("specialist_agent", "specialist")
            return SupervisorDecision(
                next_agent="end",
                reasoning=f"{specialist} retrieved grounded data and answered the user's request.",
            )

        user_query = (state.get("user_query") or "").strip()
        user_clarification = (state.get("user_clarification") or "").strip()
        history = state.get("conversation_history") or []

        # Combine prior user question ONLY when resuming a clarification pause,
        # so subsequent unrelated turns in the same chat session route cleanly.
        if user_clarification:
            user_turns = [
                entry.get("content", "")
                for entry in history[-4:]
                if entry.get("role") == "user"
            ]
            combined_user_text = " ".join(user_turns) if user_turns else f"{user_query} {user_clarification}"
        else:
            combined_user_text = user_query

        lower_query = user_query.lower()
        lower_combined = combined_user_text.lower()

        policy_number = state.get("policy_number")
        customer_id = state.get("customer_id")
        claim_id = state.get("claim_id")

        # 1. Escalation triggers (complaints, fraud, human/supervisor requests)
        for kw in ESCALATION_KEYWORDS:
            if kw in lower_query:
                return SupervisorDecision(
                    next_agent="human_escalation_agent",
                    reasoning=f"Escalation keyword detected ('{kw}'); routing immediately to human support.",
                    escalation_reason=f"Customer request triggered escalation policy ('{kw}').",
                    task=f"Acknowledge escalation and transfer user request: {user_query}",
                )

        # 2. Detect intent from combined context (preserving intent across clarification turns!)
        has_any_id = bool(policy_number or customer_id or claim_id)
        is_general_faq_phrasing = any(p in lower_query for p in GENERAL_FAQ_PHRASES)
        mentions_account_context = any(p in lower_combined for p in ACCOUNT_PRONOUNS)

        wants_claims = bool(claim_id) or any(kw in lower_combined for kw in CLAIMS_KEYWORDS)
        wants_billing = any(kw in lower_combined for kw in BILLING_KEYWORDS)
        wants_policy = any(kw in lower_combined for kw in POLICY_KEYWORDS)

        # General educational / conceptual FAQ (no account ID and general phrasing, not asking about personal account)
        if not has_any_id and is_general_faq_phrasing and not mentions_account_context:
            return SupervisorDecision(
                next_agent="general_help_agent",
                reasoning="General insurance concept or FAQ question; routing to FAQ RAG specialist.",
                task=f"Retrieve relevant insurance FAQs and answer: {user_query}",
            )

        # Claims intent
        if wants_claims:
            if not (claim_id or policy_number or customer_id):
                return SupervisorDecision(
                    next_agent="clarify",
                    reasoning="Claims inquiry is missing a claim ID, policy number, or customer ID.",
                    clarification_question=(
                        "Could you share your claim ID (e.g., CLM000001) or policy number "
                        "so I can check your claim status?"
                    ),
                )
            return SupervisorDecision(
                next_agent="claims_agent",
                reasoning=f"Routing claims status request using identifier {claim_id or policy_number or customer_id}.",
                task=f"Check claim status and details for {claim_id or policy_number or customer_id}.",
            )

        # Billing / payments intent
        if wants_billing:
            if not (policy_number or customer_id):
                return SupervisorDecision(
                    next_agent="clarify",
                    reasoning="Billing inquiry requires a policy number or customer ID to query invoices.",
                    clarification_question=(
                        "Could you please provide your policy number (e.g., POL000001) "
                        "or customer ID (e.g., CUST0001)?"
                    ),
                )
            return SupervisorDecision(
                next_agent="billing_agent",
                reasoning=f"Routing billing/payment inquiry for {policy_number or customer_id}.",
                task=f"Look up open/overdue invoices and payment history for {policy_number or customer_id}.",
            )

        # Policy / coverage / auto details intent
        if wants_policy:
            if not (policy_number or customer_id):
                return SupervisorDecision(
                    next_agent="clarify",
                    reasoning="Account-specific policy inquiry is missing a policy number or customer ID.",
                    clarification_question=(
                        "Please share your policy number (e.g., POL000002) or customer ID "
                        "so I can look up your policy details."
                    ),
                )
            return SupervisorDecision(
                next_agent="policy_agent",
                reasoning=f"Routing policy and coverage lookup for {policy_number or customer_id}.",
                task=f"Retrieve policy and coverage details for {policy_number or customer_id}.",
            )

        # Fallback: if an ID was provided without specific keywords, default to policy lookup
        if has_any_id:
            if claim_id:
                return SupervisorDecision(
                    next_agent="claims_agent",
                    reasoning=f"Claim identifier {claim_id} detected; routing to Claims Agent.",
                    task=f"Retrieve details for claim {claim_id}.",
                )
            return SupervisorDecision(
                next_agent="policy_agent",
                reasoning=f"Account identifier {policy_number or customer_id} detected; routing to Policy Agent.",
                task=f"Retrieve policy overview for {policy_number or customer_id}.",
            )

        # Default to General Help FAQ retrieval
        return SupervisorDecision(
            next_agent="general_help_agent",
            reasoning="General insurance inquiry routed to FAQ knowledge base specialist.",
            task=f"Answer the general insurance question: {user_query}",
        )

    # ------------------------------------------------------------------
    # Specialist tool execution + response generation
    # ------------------------------------------------------------------
    def run_specialist(
        self,
        agent_name: str,
        task: str,
        state: Dict[str, Any],
        tool_schemas: List[Dict[str, Any]],
        tool_functions: Dict[str, Callable[..., Any]],
    ) -> str:
        """Run a specialist agent with real SQLite tool execution."""
        if self.mode == "openai" and self._client is not None:
            return self._run_specialist_openai(
                agent_name, task, state, tool_schemas, tool_functions
            )
        return self._run_specialist_offline(agent_name, state, tool_functions)

    def _run_specialist_openai(
        self,
        agent_name: str,
        task: str,
        state: Dict[str, Any],
        tool_schemas: List[Dict[str, Any]],
        tool_functions: Dict[str, Callable[..., Any]],
        max_tool_rounds: int = 4,
    ) -> str:
        role_titles = {
            "policy_agent": "Policy Specialist Agent",
            "billing_agent": "Billing Specialist Agent",
            "claims_agent": "Claims Specialist Agent",
        }
        system_msg = (
            f"You are a {role_titles.get(agent_name, 'Insurance Specialist Agent')}.\n"
            "Always call the provided SQLite tools to ground every number, date, and status. "
            "Never fabricate policy numbers, amounts, or statuses.\n"
            f"Assigned Task: {task}"
        )
        user_msg = (
            f"Customer Query: {state.get('user_query', '')}\n"
            f"Known Identifiers: policy_number={state.get('policy_number')}, "
            f"customer_id={state.get('customer_id')}, claim_id={state.get('claim_id')}\n"
            f"Conversation History:\n{format_history(state.get('conversation_history', []))}"
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        for _ in range(max_tool_rounds):
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
                tool_choice="auto" if tool_schemas else None,
            )
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                return (msg.content or "").strip() or "I retrieved your records but could not format a reply."

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                fn_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                fn = tool_functions.get(fn_name)
                if fn is None:
                    result: Any = {"error": f"Tool '{fn_name}' is not available."}
                else:
                    try:
                        result = fn(**args)
                    except Exception as exc:
                        result = {"error": str(exc)}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, default=str),
                    }
                )

        # Final synthesis pass if max tool rounds reached
        final_resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=messages,
        )
        return (final_resp.choices[0].message.content or "").strip()

    def _run_specialist_offline(
        self,
        agent_name: str,
        state: Dict[str, Any],
        tool_functions: Dict[str, Callable[..., Any]],
    ) -> str:
        policy_number = state.get("policy_number")
        customer_id = state.get("customer_id")
        claim_id = state.get("claim_id")

        if agent_name == "policy_agent":
            policy_res = tool_functions["get_policy_details"](
                policy_number=policy_number,
                customer_id=customer_id,
            )
            if policy_res.get("error"):
                return f"I could not locate that policy record: {policy_res['error']}"

            policies = policy_res.get("policies", [])
            lines: List[str] = []
            for pol in policies:
                pnum = pol["policy_number"]
                holder = f"{pol['first_name']} {pol['last_name']} ({pol['customer_id']})"
                lines.append(
                    f"- **Policy {pnum}** ({pol['policy_type'].title()} | Status: **{pol['status']}**)\n"
                    f"  - Policyholder: {holder}, State: {pol['state']}\n"
                    f"  - Premium: **${float(pol['premium_amount']):.2f}** ({pol['billing_frequency']}), "
                    f"Effective since {pol['start_date']}"
                )
                if pol.get("policy_type") == "auto" and "get_auto_policy_details" in tool_functions:
                    auto = tool_functions["get_auto_policy_details"](policy_number=pnum)
                    if not auto.get("error"):
                        um = "Included" if auto.get("uninsured_motorist") else "Not included"
                        rental = "Included" if auto.get("rental_car_coverage") else "Not included"
                        lines.append(
                            f"  - Vehicle: **{auto['vehicle_year']} {auto['vehicle_make']} "
                            f"{auto['vehicle_model']}** (VIN: {auto['vehicle_vin']})\n"
                            f"  - Liability Limit: **${float(auto['liability_limit']):,.0f}** | "
                            f"Collision Deductible: **${float(auto['collision_deductible']):,.0f}** | "
                            f"Comprehensive Deductible: **${float(auto['comprehensive_deductible']):,.0f}**\n"
                            f"  - Uninsured Motorist: {um} | Rental Car Coverage: {rental}"
                        )
            return "Here are the policy details from our system:\n\n" + "\n".join(lines)

        if agent_name == "billing_agent":
            billing_res = tool_functions["get_billing_info"](
                policy_number=policy_number,
                customer_id=customer_id,
            )
            payment_res = tool_functions["get_payment_history"](
                policy_number=policy_number,
                customer_id=customer_id,
            )
            if billing_res.get("error"):
                return f"I could not retrieve billing details: {billing_res['error']}"

            sections: List[str] = []
            invoices = billing_res.get("invoices", [])
            if invoices:
                total_due = float(billing_res.get("total_amount_due", 0.0))
                overdue_amt = float(billing_res.get("overdue_amount", 0.0))
                pending_amt = float(billing_res.get("pending_amount", 0.0))
                header = (
                    f"**Open Billing Summary** — Total Amount Due: **${total_due:.2f}** "
                    f"(Overdue: **${overdue_amt:.2f}**, Pending: **${pending_amt:.2f}**)"
                )
                inv_lines = [
                    f"- **{inv['bill_id']}** (Policy {inv['policy_number']}): "
                    f"**${float(inv['amount_due']):.2f}** — Status: **{inv['status'].upper()}**, "
                    f"Due: {inv['due_date']}"
                    for inv in invoices
                ]
                sections.append(header + "\n" + "\n".join(inv_lines))
            else:
                sections.append(
                    f"There are currently **no overdue or pending invoices** for **{policy_number or customer_id}**."
                )

            payments = payment_res.get("payments", [])
            if payments:
                pay_lines = [
                    f"- **{pay['payment_id']}** on {pay['payment_date']}: "
                    f"**${float(pay['amount']):.2f}** via {pay['payment_method'].replace('_', ' ')} "
                    f"(Status: **{pay['status']}**, Ref: {pay['transaction_id']})"
                    for pay in payments[:5]
                ]
                sections.append("**Recent Payment History:**\n" + "\n".join(pay_lines))
            else:
                sections.append("No recent payment transactions were found on file.")

            return "\n\n".join(sections)

        if agent_name == "claims_agent":
            claim_res = tool_functions["get_claim_status"](
                claim_id=claim_id,
                policy_number=policy_number,
                customer_id=customer_id,
            )
            if claim_res.get("error"):
                return f"I could not locate any matching claim: {claim_res['error']}"

            claims = claim_res.get("claims", [])
            lines = []
            for cl in claims:
                lines.append(
                    f"- **Claim {cl['claim_id']}** (Policy {cl['policy_number']} — {cl['policy_type'].title()})\n"
                    f"  - Status: **{cl['status'].replace('_', ' ').title()}**\n"
                    f"  - Incident Type: {cl['incident_type'].replace('_', ' ').title()} | "
                    f"Filed: {cl['claim_date']} | Estimated Loss: **${float(cl['estimated_loss']):,.2f}**\n"
                    f"  - Adjuster Notes: {cl['description']}"
                )
            return "Here is the current claim status from our records:\n\n" + "\n".join(lines)

        return "I am unable to process this specialist request."

    # ------------------------------------------------------------------
    # General Help (FAQ RAG), Escalation, and Final Synthesis
    # ------------------------------------------------------------------
    def generate_general_help(
        self,
        user_query: str,
        faqs: List[Dict[str, Any]],
        history: List[Dict[str, str]],
    ) -> str:
        if self.mode == "openai" and self._client is not None:
            faq_context = "\n\n".join(
                f"[{f['id']}] ({f['category']}, score={f['score']:.3f})\nQ: {f['question']}\nA: {f['answer']}"
                for f in faqs
            ) or "No relevant FAQs found."
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a General Help Insurance Agent. Answer accurately using ONLY the "
                            "retrieved FAQ knowledge base below. Keep the answer clear, concise, and "
                            "friendly for customers.\n\n"
                            f"Retrieved FAQs:\n{faq_context}"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {user_query}\nHistory:\n{format_history(history)}",
                    },
                ],
            )
            return (resp.choices[0].message.content or "").strip()

        # Offline grounded synthesis from retrieved FAQs
        relevant = [f for f in faqs if float(f.get("score", 0.0)) > 0.05]
        if not relevant and faqs:
            relevant = faqs[:1]
        if not relevant:
            return (
                "I couldn't find a direct match in our insurance FAQ knowledge base for that question. "
                "Could you rephrase or share a policy/claim number if this is about your account?"
            )

        blocks = []
        for idx, faq in enumerate(relevant[:2], start=1):
            blocks.append(
                f"**{idx}. {faq['question']}** *({faq['category']})*\n"
                f"{faq['answer']}"
            )
        return "\n\n".join(blocks)

    def generate_escalation(
        self,
        user_query: str,
        reason: str,
        history: List[Dict[str, str]],
    ) -> str:
        if self.mode == "openai" and self._client is not None:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a Customer Escalation Specialist. Respond empathetically, "
                            "acknowledge the escalation to a live human insurance supervisor, "
                            "and confirm the conversation context has been attached. Do not ask "
                            "additional troubleshooting questions."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"User Message: {user_query}\n"
                            f"Escalation Reason: {reason}\n"
                            f"History:\n{format_history(history)}"
                        ),
                    },
                ],
            )
            return (resp.choices[0].message.content or "").strip()

        return (
            "I understand how important this is, and I am escalating your case to a **live human "
            "insurance supervisor** right now.\n\n"
            f"- **Escalation Reason:** {reason}\n"
            "- **Next Step:** A specialist will join shortly with your full conversation transcript "
            "and account context already attached so you will not need to repeat yourself."
        )

    def synthesize_final_answer(
        self,
        user_query: str,
        specialist_agent: str,
        specialist_response: str,
        history: List[Dict[str, str]],
    ) -> str:
        if self.mode == "openai" and self._client is not None:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Create a clean, polite, accurate customer-facing final answer based "
                            "strictly on the specialist's findings. Keep every exact dollar amount, "
                            "date, policy/claim ID, and status intact. Do not expose internal tool names."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Original Question: {user_query}\n"
                            f"Specialist ({specialist_agent}) Findings:\n{specialist_response}"
                        ),
                    },
                ],
            )
            return (resp.choices[0].message.content or "").strip()

        closing = "\n\nPlease let me know if there is anything else I can help you with!"
        if specialist_response.endswith(closing.strip()):
            return specialist_response
        return f"{specialist_response}{closing}"
