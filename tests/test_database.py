"""Tests for deterministic SQLite seeding and showcase customer profiles."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.database import ensure_database, get_showcase_directory, seed_database


def test_deterministic_database_seeding(tmp_path: Path) -> None:
    db_a = seed_database(tmp_path / "a.db", seed=42)
    db_b = seed_database(tmp_path / "b.db", seed=42)

    tables = ["customers", "policies", "auto_policy_details", "billing", "payments", "claims"]
    with sqlite3.connect(db_a) as conn_a, sqlite3.connect(db_b) as conn_b:
        for table in tables:
            rows_a = conn_a.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            rows_b = conn_b.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            assert len(rows_a) > 0
            assert rows_a == rows_b


def test_showcase_profiles_and_statuses_exist(tmp_path: Path) -> None:
    db_path = ensure_database(tmp_path / "showcase.db")

    with sqlite3.connect(db_path) as conn:
        # All 4 policy types present
        policy_types = {
            row[0] for row in conn.execute("SELECT DISTINCT policy_type FROM policies").fetchall()
        }
        assert {"auto", "home", "life", "health"}.issubset(policy_types)

        # All 3 billing statuses present
        billing_statuses = {
            row[0] for row in conn.execute("SELECT DISTINCT status FROM billing").fetchall()
        }
        assert {"paid", "pending", "overdue"}.issubset(billing_statuses)

        # CUST0001 / POL000001 has both overdue and pending invoices
        pol1_statuses = {
            row[0]
            for row in conn.execute(
                "SELECT status FROM billing WHERE policy_number = 'POL000001'"
            ).fetchall()
        }
        assert {"overdue", "pending", "paid"}.issubset(pol1_statuses)

        # CUST0002 / POL000002 has auto details and open claim CLM000001
        claim1 = conn.execute(
            "SELECT policy_number, incident_type, status FROM claims WHERE claim_id = 'CLM000001'"
        ).fetchone()
        assert claim1 == ("POL000002", "collision", "under_review")

    directory = get_showcase_directory(db_path)
    assert set(directory["Customer ID"].tolist()) == {"CUST0001", "CUST0002", "CUST0003", "CUST0004"}
    assert "POL000001" in directory["Policy Number"].tolist()
    assert "POL000002" in directory["Policy Number"].tolist()
