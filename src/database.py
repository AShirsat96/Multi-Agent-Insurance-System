"""Deterministic SQLite schema creation and synthetic insurance data seeding."""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(20) PRIMARY KEY,
    first_name VARCHAR(50) NOT NULL,
    last_name VARCHAR(50) NOT NULL,
    email VARCHAR(100) NOT NULL,
    phone VARCHAR(20) NOT NULL,
    date_of_birth DATE NOT NULL,
    state VARCHAR(20) NOT NULL
);

CREATE TABLE IF NOT EXISTS policies (
    policy_number VARCHAR(20) PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL,
    policy_type VARCHAR(50) NOT NULL,
    start_date DATE NOT NULL,
    premium_amount DECIMAL(10, 2) NOT NULL,
    billing_frequency VARCHAR(20) NOT NULL,
    status VARCHAR(20) NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS auto_policy_details (
    policy_number VARCHAR(20) PRIMARY KEY,
    vehicle_vin VARCHAR(50) NOT NULL,
    vehicle_make VARCHAR(50) NOT NULL,
    vehicle_model VARCHAR(50) NOT NULL,
    vehicle_year INTEGER NOT NULL,
    liability_limit DECIMAL(10, 2) NOT NULL,
    collision_deductible DECIMAL(10, 2) NOT NULL,
    comprehensive_deductible DECIMAL(10, 2) NOT NULL,
    uninsured_motorist BOOLEAN NOT NULL,
    rental_car_coverage BOOLEAN NOT NULL,
    FOREIGN KEY (policy_number) REFERENCES policies(policy_number)
);

CREATE TABLE IF NOT EXISTS billing (
    bill_id VARCHAR(20) PRIMARY KEY,
    policy_number VARCHAR(20) NOT NULL,
    billing_date DATE NOT NULL,
    due_date DATE NOT NULL,
    amount_due DECIMAL(10, 2) NOT NULL,
    status VARCHAR(20) NOT NULL,
    FOREIGN KEY (policy_number) REFERENCES policies(policy_number)
);

CREATE TABLE IF NOT EXISTS payments (
    payment_id VARCHAR(20) PRIMARY KEY,
    bill_id VARCHAR(20) NOT NULL,
    payment_date DATE NOT NULL,
    amount DECIMAL(10, 2) NOT NULL,
    payment_method VARCHAR(50) NOT NULL,
    transaction_id VARCHAR(100) NOT NULL,
    status VARCHAR(20) NOT NULL,
    FOREIGN KEY (bill_id) REFERENCES billing(bill_id)
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id VARCHAR(20) PRIMARY KEY,
    policy_number VARCHAR(20) NOT NULL,
    claim_date DATE NOT NULL,
    incident_type VARCHAR(100) NOT NULL,
    estimated_loss DECIMAL(10, 2) NOT NULL,
    status VARCHAR(20) NOT NULL,
    description TEXT NOT NULL,
    FOREIGN KEY (policy_number) REFERENCES policies(policy_number)
);
"""

DROP_SQL = """
DROP TABLE IF EXISTS claims;
DROP TABLE IF EXISTS payments;
DROP TABLE IF EXISTS billing;
DROP TABLE IF EXISTS auto_policy_details;
DROP TABLE IF EXISTS policies;
DROP TABLE IF EXISTS customers;
"""


def _build_showcase_records() -> Dict[str, List[Dict[str, Any]]]:
    """Return 4 deterministic showcase customer profiles for reliable demos & tests."""
    customers = [
        {
            "customer_id": "CUST0001",
            "first_name": "Sarah",
            "last_name": "Jenkins",
            "email": "sarah.jenkins@example.com",
            "phone": "555-201-4410",
            "date_of_birth": "1988-04-12",
            "state": "CA",
        },
        {
            "customer_id": "CUST0002",
            "first_name": "Marcus",
            "last_name": "Vance",
            "email": "marcus.vance@example.com",
            "phone": "555-309-8821",
            "date_of_birth": "1983-09-27",
            "state": "NY",
        },
        {
            "customer_id": "CUST0003",
            "first_name": "Elena",
            "last_name": "Rostova",
            "email": "elena.rostova@example.com",
            "phone": "555-412-7730",
            "date_of_birth": "1979-11-05",
            "state": "TX",
        },
        {
            "customer_id": "CUST0004",
            "first_name": "David",
            "last_name": "Kim",
            "email": "david.kim@example.com",
            "phone": "555-618-3349",
            "date_of_birth": "1991-02-19",
            "state": "FL",
        },
    ]

    policies = [
        {
            "policy_number": "POL000001",
            "customer_id": "CUST0001",
            "policy_type": "auto",
            "start_date": "2024-01-15",
            "premium_amount": 185.50,
            "billing_frequency": "monthly",
            "status": "active",
        },
        {
            "policy_number": "POL000002",
            "customer_id": "CUST0002",
            "policy_type": "auto",
            "start_date": "2024-03-01",
            "premium_amount": 224.00,
            "billing_frequency": "monthly",
            "status": "active",
        },
        {
            "policy_number": "POL000003",
            "customer_id": "CUST0003",
            "policy_type": "home",
            "start_date": "2023-07-10",
            "premium_amount": 410.00,
            "billing_frequency": "quarterly",
            "status": "active",
        },
        {
            "policy_number": "POL000004",
            "customer_id": "CUST0004",
            "policy_type": "life",
            "start_date": "2023-11-01",
            "premium_amount": 92.75,
            "billing_frequency": "monthly",
            "status": "active",
        },
        {
            "policy_number": "POL000005",
            "customer_id": "CUST0004",
            "policy_type": "health",
            "start_date": "2024-01-01",
            "premium_amount": 315.00,
            "billing_frequency": "monthly",
            "status": "active",
        },
    ]

    auto_policy_details = [
        {
            "policy_number": "POL000001",
            "vehicle_vin": "1HGCM82633A004352",
            "vehicle_make": "Toyota",
            "vehicle_model": "Camry",
            "vehicle_year": 2022,
            "liability_limit": 300000.00,
            "collision_deductible": 500.00,
            "comprehensive_deductible": 250.00,
            "uninsured_motorist": 1,
            "rental_car_coverage": 1,
        },
        {
            "policy_number": "POL000002",
            "vehicle_vin": "2HKRW2H50PH612948",
            "vehicle_make": "Honda",
            "vehicle_model": "CR-V",
            "vehicle_year": 2023,
            "liability_limit": 300000.00,
            "collision_deductible": 500.00,
            "comprehensive_deductible": 500.00,
            "uninsured_motorist": 1,
            "rental_car_coverage": 1,
        },
    ]

    billing = [
        # CUST0001 / POL000001: has BOTH an overdue bill and a pending bill + paid history
        {
            "bill_id": "BILL000001",
            "policy_number": "POL000001",
            "billing_date": "2025-10-01",
            "due_date": "2025-10-15",
            "amount_due": 185.50,
            "status": "overdue",
        },
        {
            "bill_id": "BILL000002",
            "policy_number": "POL000001",
            "billing_date": "2025-11-01",
            "due_date": "2025-11-15",
            "amount_due": 185.50,
            "status": "pending",
        },
        {
            "bill_id": "BILL000003",
            "policy_number": "POL000001",
            "billing_date": "2025-09-01",
            "due_date": "2025-09-15",
            "amount_due": 185.50,
            "status": "paid",
        },
        # CUST0002 / POL000002: current pending + prior paid
        {
            "bill_id": "BILL000004",
            "policy_number": "POL000002",
            "billing_date": "2025-11-01",
            "due_date": "2025-11-20",
            "amount_due": 224.00,
            "status": "pending",
        },
        {
            "bill_id": "BILL000005",
            "policy_number": "POL000002",
            "billing_date": "2025-10-01",
            "due_date": "2025-10-20",
            "amount_due": 224.00,
            "status": "paid",
        },
        # CUST0003 / POL000003: quarterly home policy
        {
            "bill_id": "BILL000006",
            "policy_number": "POL000003",
            "billing_date": "2025-10-01",
            "due_date": "2025-10-25",
            "amount_due": 410.00,
            "status": "paid",
        },
        {
            "bill_id": "BILL000007",
            "policy_number": "POL000003",
            "billing_date": "2026-01-01",
            "due_date": "2026-01-25",
            "amount_due": 410.00,
            "status": "pending",
        },
        # CUST0004 / POL000004 (life - overdue) & POL000005 (health - pending)
        {
            "bill_id": "BILL000008",
            "policy_number": "POL000004",
            "billing_date": "2025-10-05",
            "due_date": "2025-10-20",
            "amount_due": 92.75,
            "status": "overdue",
        },
        {
            "bill_id": "BILL000009",
            "policy_number": "POL000005",
            "billing_date": "2025-11-05",
            "due_date": "2025-11-25",
            "amount_due": 315.00,
            "status": "pending",
        },
    ]

    payments = [
        {
            "payment_id": "PAY000001",
            "bill_id": "BILL000003",
            "payment_date": "2025-09-12",
            "amount": 185.50,
            "payment_method": "credit_card",
            "transaction_id": "TXN900101",
            "status": "completed",
        },
        {
            "payment_id": "PAY000002",
            "bill_id": "BILL000001",
            "payment_date": "2025-10-16",
            "amount": 185.50,
            "payment_method": "debit_card",
            "transaction_id": "TXN900102",
            "status": "failed",
        },
        {
            "payment_id": "PAY000003",
            "bill_id": "BILL000005",
            "payment_date": "2025-10-18",
            "amount": 224.00,
            "payment_method": "bank_transfer",
            "transaction_id": "TXN900103",
            "status": "completed",
        },
        {
            "payment_id": "PAY000004",
            "bill_id": "BILL000006",
            "payment_date": "2025-10-14",
            "amount": 410.00,
            "payment_method": "credit_card",
            "transaction_id": "TXN900104",
            "status": "completed",
        },
        {
            "payment_id": "PAY000005",
            "bill_id": "BILL000009",
            "payment_date": "2025-10-22",
            "amount": 315.00,
            "payment_method": "bank_transfer",
            "transaction_id": "TXN900105",
            "status": "completed",
        },
    ]

    claims = [
        {
            "claim_id": "CLM000001",
            "policy_number": "POL000002",
            "claim_date": "2025-10-28",
            "incident_type": "collision",
            "estimated_loss": 4850.00,
            "status": "under_review",
            "description": "Rear-end collision at highway exit; adjuster inspecting bumper and tailgate damage.",
        },
        {
            "claim_id": "CLM000002",
            "policy_number": "POL000003",
            "claim_date": "2025-09-19",
            "incident_type": "property_damage",
            "estimated_loss": 12400.00,
            "status": "approved",
            "description": "Severe hailstorm roof shingle replacement approved minus deductible.",
        },
        {
            "claim_id": "CLM000003",
            "policy_number": "POL000005",
            "claim_date": "2025-11-04",
            "incident_type": "medical",
            "estimated_loss": 1620.00,
            "status": "submitted",
            "description": "Outpatient MRI diagnostic imaging claim awaiting in-network verification.",
        },
    ]

    return {
        "customers": customers,
        "policies": policies,
        "auto_policy_details": auto_policy_details,
        "billing": billing,
        "payments": payments,
        "claims": claims,
    }


def generate_synthetic_data(seed: int = 42, extra_customers: int = 60) -> Dict[str, pd.DataFrame]:
    """Generate deterministic showcase + synthetic insurance records."""
    rng = random.Random(seed)
    tables = _build_showcase_records()

    first_names = [
        "Liam", "Noah", "Olivia", "Emma", "Ava", "Sophia", "Isabella", "Mia",
        "Lucas", "Mason", "Ethan", "Logan", "Charlotte", "Amelia", "Harper", "Evelyn",
        "James", "Benjamin", "Henry", "Alexander", "Grace", "Chloe", "Victoria", "Hannah",
        "Daniel", "Matthew", "Samuel", "Aria", "Nora", "Zoe",
    ]
    last_names = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
        "Rodriguez", "Martinez", "Hernandez", "Lopez", "Wilson", "Anderson", "Thomas", "Taylor",
        "Moore", "Jackson", "Martin", "Lee", "Thompson", "White", "Harris", "Clark",
        "Lewis", "Robinson", "Walker", "Young", "Allen", "King",
    ]
    states = ["CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "WA", "CO"]
    policy_types = ["auto", "home", "life", "health"]
    makes_models = [
        ("Toyota", "RAV4"), ("Honda", "Accord"), ("Ford", "F-150"),
        ("Subaru", "Outback"), ("Chevrolet", "Equinox"), ("Hyundai", "Tucson"),
    ]
    incident_descriptions = {
        "collision": "Multi-vehicle intersection collision reported with police report attached.",
        "theft": "Vehicle break-in and stolen personal electronics documented.",
        "property_damage": "Water pipe leak caused flooring and drywall damage.",
        "medical": "Emergency urgent care visit and diagnostic lab work.",
        "liability": "Third-party property damage claim under liability review.",
    }

    customer_ids = [c["customer_id"] for c in tables["customers"]]
    for idx in range(5, 5 + extra_customers):
        cid = f"CUST{idx:04d}"
        fn = rng.choice(first_names)
        ln = rng.choice(last_names)
        dob = date(1965, 1, 1) + timedelta(days=rng.randint(0, 13500))
        tables["customers"].append(
            {
                "customer_id": cid,
                "first_name": fn,
                "last_name": ln,
                "email": f"{fn.lower()}.{ln.lower()}.{idx}@example.com",
                "phone": f"555-{rng.randint(200, 999):03d}-{rng.randint(1000, 9999):04d}",
                "date_of_birth": dob.isoformat(),
                "state": rng.choice(states),
            }
        )
        customer_ids.append(cid)

    policy_numbers = [p["policy_number"] for p in tables["policies"]]
    for p_idx in range(6, 101):
        pnum = f"POL{p_idx:06d}"
        cid = rng.choice(customer_ids[4:])
        ptype = rng.choice(policy_types)
        start = date(2023, 1, 1) + timedelta(days=rng.randint(0, 650))
        premium = round(rng.uniform(75.0, 480.0), 2)
        freq = rng.choice(["monthly", "quarterly", "annual"])
        status = rng.choice(["active", "active", "active", "cancelled"])

        tables["policies"].append(
            {
                "policy_number": pnum,
                "customer_id": cid,
                "policy_type": ptype,
                "start_date": start.isoformat(),
                "premium_amount": premium,
                "billing_frequency": freq,
                "status": status,
            }
        )
        policy_numbers.append(pnum)

        if ptype == "auto":
            make, model = rng.choice(makes_models)
            tables["auto_policy_details"].append(
                {
                    "policy_number": pnum,
                    "vehicle_vin": f"VIN{rng.randint(10**13, 10**14 - 1)}",
                    "vehicle_make": make,
                    "vehicle_model": model,
                    "vehicle_year": rng.randint(2017, 2025),
                    "liability_limit": float(rng.choice([50000, 100000, 300000])),
                    "collision_deductible": float(rng.choice([250, 500, 1000])),
                    "comprehensive_deductible": float(rng.choice([250, 500, 1000])),
                    "uninsured_motorist": rng.choice([0, 1]),
                    "rental_car_coverage": rng.choice([0, 1]),
                }
            )

    bill_counter = len(tables["billing"]) + 1
    pay_counter = len(tables["payments"]) + 1
    for pnum in policy_numbers[5:]:
        for offset, b_status in [(0, "paid"), (30, rng.choice(["pending", "overdue", "paid"]))]:
            bid = f"BILL{bill_counter:06d}"
            bill_counter += 1
            b_date = date(2025, 9, 1) + timedelta(days=offset + rng.randint(0, 10))
            due_date = b_date + timedelta(days=15)
            amt = round(rng.uniform(90.0, 520.0), 2)
            tables["billing"].append(
                {
                    "bill_id": bid,
                    "policy_number": pnum,
                    "billing_date": b_date.isoformat(),
                    "due_date": due_date.isoformat(),
                    "amount_due": amt,
                    "status": b_status,
                }
            )
            if b_status == "paid":
                tables["payments"].append(
                    {
                        "payment_id": f"PAY{pay_counter:06d}",
                        "bill_id": bid,
                        "payment_date": (b_date + timedelta(days=rng.randint(1, 12))).isoformat(),
                        "amount": amt,
                        "payment_method": rng.choice(["credit_card", "debit_card", "bank_transfer"]),
                        "transaction_id": f"TXN{rng.randint(100000, 999999)}",
                        "status": "completed",
                    }
                )
                pay_counter += 1

    incident_types = list(incident_descriptions.keys())
    claim_statuses = ["submitted", "under_review", "approved", "paid", "denied"]
    for c_idx in range(4, 44):
        itype = rng.choice(incident_types)
        cdate = date(2025, 7, 1) + timedelta(days=rng.randint(0, 130))
        tables["claims"].append(
            {
                "claim_id": f"CLM{c_idx:06d}",
                "policy_number": rng.choice(policy_numbers[5:]),
                "claim_date": cdate.isoformat(),
                "incident_type": itype,
                "estimated_loss": round(rng.uniform(600.0, 18500.0), 2),
                "status": rng.choice(claim_statuses),
                "description": incident_descriptions[itype],
            }
        )

    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


def seed_database(db_path: str | Path, seed: int = 42) -> Path:
    """Create (or reset) the SQLite database and populate deterministic records."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = generate_synthetic_data(seed=seed)
    with sqlite3.connect(path) as conn:
        conn.executescript(DROP_SQL)
        conn.executescript(SCHEMA_SQL)
        for table_name, df in data.items():
            df.to_sql(table_name, conn, if_exists="append", index=False)
        conn.commit()
    return path


def ensure_database(db_path: str | Path, force: bool = False, seed: int = 42) -> Path:
    """Ensure the SQLite database exists and is populated with tables."""
    path = Path(db_path)
    if force or not path.exists() or path.stat().st_size == 0:
        return seed_database(path, seed=seed)

    with sqlite3.connect(path) as conn:
        cur = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='policies'"
        )
        has_schema = cur.fetchone()[0] > 0
        if not has_schema:
            return seed_database(path, seed=seed)

        cur = conn.execute("SELECT COUNT(*) FROM policies")
        if cur.fetchone()[0] == 0:
            return seed_database(path, seed=seed)

    return path


def get_showcase_directory(db_path: str | Path) -> pd.DataFrame:
    """Return a concise showcase customer/policy/billing/claim summary for the UI."""
    ensure_database(db_path)
    query = """
        SELECT
            c.customer_id AS "Customer ID",
            c.first_name || ' ' || c.last_name AS "Customer Name",
            c.state AS "State",
            p.policy_number AS "Policy Number",
            UPPER(p.policy_type) AS "Type",
            printf('$%.2f/%s', p.premium_amount, p.billing_frequency) AS "Premium",
            COALESCE(
                (SELECT GROUP_CONCAT(b.status || ' ($' || printf('%.2f', b.amount_due) || ')', ', ')
                 FROM billing b
                 WHERE b.policy_number = p.policy_number AND b.status IN ('overdue', 'pending')),
                'All Paid'
            ) AS "Open Billing",
            COALESCE(
                (SELECT GROUP_CONCAT(cl.claim_id || ' (' || cl.status || ')', ', ')
                 FROM claims cl
                 WHERE cl.policy_number = p.policy_number),
                'None'
            ) AS "Claims"
        FROM customers c
        JOIN policies p ON c.customer_id = p.customer_id
        WHERE c.customer_id IN ('CUST0001', 'CUST0002', 'CUST0003', 'CUST0004')
        ORDER BY c.customer_id, p.policy_number
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn)
