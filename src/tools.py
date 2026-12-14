"""SQLite operational tools with input validation and structured telemetry traces."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.schemas import ToolTrace


def _clean_id(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip().upper()
    return cleaned or None


def _rows_to_dicts(cursor: sqlite3.Cursor, rows: List[tuple]) -> List[Dict[str, Any]]:
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in rows]


class InsuranceToolkit:
    """Dependency-injected SQLite tool suite with execution trace recording."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._traces: List[Dict[str, Any]] = []

    def clear_traces(self) -> None:
        """Reset recorded tool traces for a new run."""
        self._traces = []

    def drain_traces(self) -> List[Dict[str, Any]]:
        """Return and clear accumulated traces since last drain."""
        drained = list(self._traces)
        self._traces.clear()
        return drained

    def _record_trace(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        records: List[Dict[str, Any]],
        summary: str,
        ok: bool = True,
    ) -> None:
        trace = ToolTrace(
            tool_name=tool_name,
            arguments={k: v for k, v in arguments.items() if v is not None},
            row_count=len(records),
            summary=summary,
            records=records[:10],
            ok=ok,
        )
        self._traces.append(trace.model_dump())

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def get_policy_details(
        self,
        policy_number: Optional[str] = None,
        customer_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch policy and customer details by policy_number or customer_id."""
        pnum = _clean_id(policy_number)
        cid = _clean_id(customer_id)
        args = {"policy_number": pnum, "customer_id": cid}

        if not pnum and not cid:
            msg = "Either policy_number or customer_id is required to look up policy details."
            self._record_trace("get_policy_details", args, [], msg, ok=False)
            return {"error": msg, "policies": []}

        with self._connect() as conn:
            cursor = conn.cursor()
            if pnum:
                cursor.execute(
                    """
                    SELECT p.*, c.first_name, c.last_name, c.email, c.phone, c.state
                    FROM policies p
                    JOIN customers c ON p.customer_id = c.customer_id
                    WHERE p.policy_number = ?
                    """,
                    (pnum,),
                )
            else:
                cursor.execute(
                    """
                    SELECT p.*, c.first_name, c.last_name, c.email, c.phone, c.state
                    FROM policies p
                    JOIN customers c ON p.customer_id = c.customer_id
                    WHERE p.customer_id = ?
                    ORDER BY p.policy_number ASC
                    """,
                    (cid,),
                )
            rows = _rows_to_dicts(cursor, cursor.fetchall())

        if not rows:
            msg = f"No policy found for {pnum or cid}."
            self._record_trace("get_policy_details", args, [], msg, ok=False)
            return {"error": msg, "policies": []}

        summary = f"Found {len(rows)} policy record(s) for {pnum or cid}."
        self._record_trace("get_policy_details", args, rows, summary, ok=True)
        return {"policies": rows, "policy": rows[0]}

    def get_auto_policy_details(self, policy_number: Optional[str] = None) -> Dict[str, Any]:
        """Fetch auto-specific vehicle details, liability limits, and deductibles."""
        pnum = _clean_id(policy_number)
        args = {"policy_number": pnum}

        if not pnum:
            msg = "policy_number is required to look up auto policy details."
            self._record_trace("get_auto_policy_details", args, [], msg, ok=False)
            return {"error": msg}

        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT apd.*, p.policy_type, p.premium_amount, p.billing_frequency, p.status
                FROM auto_policy_details apd
                JOIN policies p ON apd.policy_number = p.policy_number
                WHERE apd.policy_number = ?
                """,
                (pnum,),
            )
            rows = _rows_to_dicts(cursor, cursor.fetchall())

        if not rows:
            msg = f"No auto policy details found for {pnum}."
            self._record_trace("get_auto_policy_details", args, [], msg, ok=False)
            return {"error": msg}

        record = rows[0]
        record["uninsured_motorist"] = bool(record.get("uninsured_motorist"))
        record["rental_car_coverage"] = bool(record.get("rental_car_coverage"))
        summary = (
            f"Auto coverage for {pnum}: {record['vehicle_year']} "
            f"{record['vehicle_make']} {record['vehicle_model']}."
        )
        self._record_trace("get_auto_policy_details", args, [record], summary, ok=True)
        return record

    def get_billing_info(
        self,
        policy_number: Optional[str] = None,
        customer_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return both 'overdue' and 'pending' invoices for a policy or customer."""
        pnum = _clean_id(policy_number)
        cid = _clean_id(customer_id)
        args = {"policy_number": pnum, "customer_id": cid}

        if not pnum and not cid:
            msg = "Either policy_number or customer_id is required to retrieve billing information."
            self._record_trace("get_billing_info", args, [], msg, ok=False)
            return {"error": msg, "invoices": [], "total_amount_due": 0.0}

        with self._connect() as conn:
            cursor = conn.cursor()
            if pnum:
                cursor.execute(
                    """
                    SELECT b.bill_id, b.policy_number, b.billing_date, b.due_date,
                           b.amount_due, b.status, p.premium_amount, p.billing_frequency,
                           p.customer_id
                    FROM billing b
                    JOIN policies p ON b.policy_number = p.policy_number
                    WHERE b.policy_number = ?
                      AND b.status IN ('overdue', 'pending')
                    ORDER BY CASE WHEN b.status = 'overdue' THEN 0 ELSE 1 END,
                             b.due_date ASC
                    """,
                    (pnum,),
                )
            else:
                cursor.execute(
                    """
                    SELECT b.bill_id, b.policy_number, b.billing_date, b.due_date,
                           b.amount_due, b.status, p.premium_amount, p.billing_frequency,
                           p.customer_id
                    FROM billing b
                    JOIN policies p ON b.policy_number = p.policy_number
                    WHERE p.customer_id = ?
                      AND b.status IN ('overdue', 'pending')
                    ORDER BY CASE WHEN b.status = 'overdue' THEN 0 ELSE 1 END,
                             b.due_date ASC
                    """,
                    (cid,),
                )
            rows = _rows_to_dicts(cursor, cursor.fetchall())

        if not rows:
            msg = f"No pending or overdue invoices found for {pnum or cid}."
            self._record_trace("get_billing_info", args, [], msg, ok=True)
            return {
                "invoices": [],
                "overdue_count": 0,
                "pending_count": 0,
                "overdue_amount": 0.0,
                "pending_amount": 0.0,
                "total_amount_due": 0.0,
                "message": msg,
            }

        overdue_rows = [r for r in rows if r["status"] == "overdue"]
        pending_rows = [r for r in rows if r["status"] == "pending"]
        overdue_amt = round(sum(float(r["amount_due"]) for r in overdue_rows), 2)
        pending_amt = round(sum(float(r["amount_due"]) for r in pending_rows), 2)
        total_amt = round(overdue_amt + pending_amt, 2)

        summary = (
            f"Found {len(rows)} open invoice(s) ({len(overdue_rows)} overdue, "
            f"{len(pending_rows)} pending), total due ${total_amt:.2f}."
        )
        self._record_trace("get_billing_info", args, rows, summary, ok=True)
        return {
            "invoices": rows,
            "overdue_count": len(overdue_rows),
            "pending_count": len(pending_rows),
            "overdue_amount": overdue_amt,
            "pending_amount": pending_amt,
            "total_amount_due": total_amt,
        }

    def get_payment_history(
        self,
        policy_number: Optional[str] = None,
        customer_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch recent payment transactions for a policy or customer."""
        pnum = _clean_id(policy_number)
        cid = _clean_id(customer_id)
        args = {"policy_number": pnum, "customer_id": cid}

        if not pnum and not cid:
            msg = "Either policy_number or customer_id is required to retrieve payment history."
            self._record_trace("get_payment_history", args, [], msg, ok=False)
            return {"error": msg, "payments": []}

        with self._connect() as conn:
            cursor = conn.cursor()
            if pnum:
                cursor.execute(
                    """
                    SELECT pay.payment_id, pay.bill_id, b.policy_number,
                           pay.payment_date, pay.amount, pay.payment_method,
                           pay.transaction_id, pay.status
                    FROM payments pay
                    JOIN billing b ON pay.bill_id = b.bill_id
                    WHERE b.policy_number = ?
                    ORDER BY pay.payment_date DESC
                    LIMIT 10
                    """,
                    (pnum,),
                )
            else:
                cursor.execute(
                    """
                    SELECT pay.payment_id, pay.bill_id, b.policy_number,
                           pay.payment_date, pay.amount, pay.payment_method,
                           pay.transaction_id, pay.status
                    FROM payments pay
                    JOIN billing b ON pay.bill_id = b.bill_id
                    JOIN policies p ON b.policy_number = p.policy_number
                    WHERE p.customer_id = ?
                    ORDER BY pay.payment_date DESC
                    LIMIT 10
                    """,
                    (cid,),
                )
            rows = _rows_to_dicts(cursor, cursor.fetchall())

        summary = f"Retrieved {len(rows)} payment record(s) for {pnum or cid}."
        self._record_trace("get_payment_history", args, rows, summary, ok=True)
        return {"payments": rows}

    def get_claim_status(
        self,
        claim_id: Optional[str] = None,
        policy_number: Optional[str] = None,
        customer_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch claim status and details by claim_id, policy_number, or customer_id."""
        clm = _clean_id(claim_id)
        pnum = _clean_id(policy_number)
        cid = _clean_id(customer_id)
        args = {"claim_id": clm, "policy_number": pnum, "customer_id": cid}

        if not clm and not pnum and not cid:
            msg = "At least one of claim_id, policy_number, or customer_id is required to check claim status."
            self._record_trace("get_claim_status", args, [], msg, ok=False)
            return {"error": msg, "claims": []}

        with self._connect() as conn:
            cursor = conn.cursor()
            if clm:
                cursor.execute(
                    """
                    SELECT cl.*, p.policy_type, p.customer_id
                    FROM claims cl
                    JOIN policies p ON cl.policy_number = p.policy_number
                    WHERE cl.claim_id = ?
                    """,
                    (clm,),
                )
            elif pnum:
                cursor.execute(
                    """
                    SELECT cl.*, p.policy_type, p.customer_id
                    FROM claims cl
                    JOIN policies p ON cl.policy_number = p.policy_number
                    WHERE cl.policy_number = ?
                    ORDER BY cl.claim_date DESC
                    LIMIT 5
                    """,
                    (pnum,),
                )
            else:
                cursor.execute(
                    """
                    SELECT cl.*, p.policy_type, p.customer_id
                    FROM claims cl
                    JOIN policies p ON cl.policy_number = p.policy_number
                    WHERE p.customer_id = ?
                    ORDER BY cl.claim_date DESC
                    LIMIT 5
                    """,
                    (cid,),
                )
            rows = _rows_to_dicts(cursor, cursor.fetchall())

        if not rows:
            msg = f"No claims found for {clm or pnum or cid}."
            self._record_trace("get_claim_status", args, [], msg, ok=False)
            return {"error": msg, "claims": []}

        summary = f"Found {len(rows)} claim record(s) for {clm or pnum or cid}."
        self._record_trace("get_claim_status", args, rows, summary, ok=True)
        return {"claims": rows}

    def get_openai_tool_schemas(self, agent_name: str) -> List[Dict[str, Any]]:
        """Return OpenAI function-calling tool definitions for a specialist agent."""
        if agent_name == "policy_agent":
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "get_policy_details",
                        "description": "Retrieve customer policy details by policy_number or customer_id.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "policy_number": {"type": "string"},
                                "customer_id": {"type": "string"},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_auto_policy_details",
                        "description": "Retrieve auto vehicle VIN, make/model/year, liability limit, and deductibles.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "policy_number": {"type": "string"},
                            },
                            "required": ["policy_number"],
                        },
                    },
                },
            ]
        if agent_name == "billing_agent":
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "get_billing_info",
                        "description": "Retrieve both overdue and pending invoices and total balance due.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "policy_number": {"type": "string"},
                                "customer_id": {"type": "string"},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_payment_history",
                        "description": "Retrieve recent payment transactions for a policy or customer.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "policy_number": {"type": "string"},
                                "customer_id": {"type": "string"},
                            },
                        },
                    },
                },
            ]
        if agent_name == "claims_agent":
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "get_claim_status",
                        "description": "Retrieve claim status, incident type, estimated loss, and adjuster notes.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "claim_id": {"type": "string"},
                                "policy_number": {"type": "string"},
                                "customer_id": {"type": "string"},
                            },
                        },
                    },
                }
            ]
        return []

    def get_tool_dispatch(self, agent_name: str) -> Dict[str, Any]:
        """Return callable mapping for a specialist agent."""
        if agent_name == "policy_agent":
            return {
                "get_policy_details": self.get_policy_details,
                "get_auto_policy_details": self.get_auto_policy_details,
            }
        if agent_name == "billing_agent":
            return {
                "get_billing_info": self.get_billing_info,
                "get_payment_history": self.get_payment_history,
            }
        if agent_name == "claims_agent":
            return {
                "get_claim_status": self.get_claim_status,
            }
        return {}


# Convenience functional wrappers for direct unit tests or scripting
def get_policy_details(
    db_path: str | Path,
    policy_number: Optional[str] = None,
    customer_id: Optional[str] = None,
) -> Dict[str, Any]:
    return InsuranceToolkit(db_path).get_policy_details(policy_number, customer_id)


def get_auto_policy_details(
    db_path: str | Path,
    policy_number: Optional[str] = None,
) -> Dict[str, Any]:
    return InsuranceToolkit(db_path).get_auto_policy_details(policy_number)


def get_billing_info(
    db_path: str | Path,
    policy_number: Optional[str] = None,
    customer_id: Optional[str] = None,
) -> Dict[str, Any]:
    return InsuranceToolkit(db_path).get_billing_info(policy_number, customer_id)


def get_payment_history(
    db_path: str | Path,
    policy_number: Optional[str] = None,
    customer_id: Optional[str] = None,
) -> Dict[str, Any]:
    return InsuranceToolkit(db_path).get_payment_history(policy_number, customer_id)


def get_claim_status(
    db_path: str | Path,
    claim_id: Optional[str] = None,
    policy_number: Optional[str] = None,
    customer_id: Optional[str] = None,
) -> Dict[str, Any]:
    return InsuranceToolkit(db_path).get_claim_status(claim_id, policy_number, customer_id)
