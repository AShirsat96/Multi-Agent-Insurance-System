"""Tests for SQLite operational tools, None guards, and structured tool traces."""

from __future__ import annotations

from pathlib import Path

from src.database import seed_database
from src.tools import InsuranceToolkit


def test_get_billing_info_returns_both_overdue_and_pending(tmp_path: Path) -> None:
    db_path = seed_database(tmp_path / "billing.db", seed=42)
    toolkit = InsuranceToolkit(db_path)

    res = toolkit.get_billing_info(policy_number="POL000001")
    statuses = [inv["status"] for inv in res["invoices"]]

    assert "overdue" in statuses
    assert "pending" in statuses
    assert statuses[0] == "overdue"  # Overdue invoices prioritized first
    assert res["overdue_count"] == 1
    assert res["pending_count"] == 1
    assert res["overdue_amount"] == 185.50
    assert res["pending_amount"] == 185.50
    assert res["total_amount_due"] == 371.00

    traces = toolkit.drain_traces()
    assert len(traces) == 1
    assert traces[0]["tool_name"] == "get_billing_info"
    assert traces[0]["arguments"] == {"policy_number": "POL000001"}
    assert traces[0]["row_count"] == 2
    assert traces[0]["ok"] is True


def test_tools_guard_against_none_inputs_safely(tmp_path: Path) -> None:
    db_path = seed_database(tmp_path / "guards.db", seed=42)
    toolkit = InsuranceToolkit(db_path)

    billing_err = toolkit.get_billing_info(policy_number=None, customer_id=None)
    assert "error" in billing_err
    assert billing_err["invoices"] == []

    claim_err = toolkit.get_claim_status(claim_id=None, policy_number=None, customer_id=None)
    assert "error" in claim_err
    assert claim_err["claims"] == []

    policy_err = toolkit.get_policy_details(policy_number=None, customer_id=None)
    assert "error" in policy_err
    assert policy_err["policies"] == []

    auto_err = toolkit.get_auto_policy_details(policy_number=None)
    assert "error" in auto_err

    payment_err = toolkit.get_payment_history(policy_number=None, customer_id=None)
    assert "error" in payment_err
    assert payment_err["payments"] == []

    traces = toolkit.drain_traces()
    assert len(traces) == 5
    assert all(t["ok"] is False and t["row_count"] == 0 for t in traces)


def test_policy_auto_payment_and_claim_lookups(tmp_path: Path) -> None:
    db_path = seed_database(tmp_path / "lookups.db", seed=42)
    toolkit = InsuranceToolkit(db_path)

    pol = toolkit.get_policy_details(policy_number="pol000002")  # Case-insensitive normalization
    assert pol["policy"]["customer_id"] == "CUST0002"
    assert pol["policy"]["policy_type"] == "auto"

    auto = toolkit.get_auto_policy_details(policy_number="POL000002")
    assert auto["vehicle_make"] == "Honda"
    assert auto["vehicle_model"] == "CR-V"
    assert auto["liability_limit"] == 300000.0

    payments = toolkit.get_payment_history(policy_number="POL000001")
    assert len(payments["payments"]) >= 2

    claim = toolkit.get_claim_status(claim_id="CLM000001")
    assert len(claim["claims"]) == 1
    assert claim["claims"][0]["status"] == "under_review"
    assert claim["claims"][0]["estimated_loss"] == 4850.0
