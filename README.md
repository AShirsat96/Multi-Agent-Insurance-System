# Multi-Agent Insurance Support System

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![LangGraph 1.0](https://img.shields.io/badge/LangGraph-1.0-1C3C3C?style=flat&logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36+-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![OpenAI GPT-4o-mini](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=flat&logo=openai&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Operational%20DB-003B57?style=flat&logo=sqlite&logoColor=white)
![ChromaDB / TF-IDF](https://img.shields.io/badge/Retrieval-ChromaDB%20%2F%20TF--IDF-0F766E?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat)

An enterprise-style multi-agent insurance customer support system built on **LangGraph**. Plain-English policyholder queries are classified by a `supervisor_agent` that extracts policy, customer, and claim identifiers, triggers non-blocking multi-turn clarification when required IDs are missing, and conditionally routes requests to specialized **Policy**, **Billing**, **Claims**, **FAQ**, or **Human Escalation** agents. Specialist agents ground every dollar amount, due date, deductible, and status against a deterministically seeded **SQLite** operational database and a curated **TF-IDF / optional ChromaDB** insurance knowledge base before returning clean, conversational answers in a **Streamlit** chat interface. The application runs completely offline out-of-the-box in deterministic mode and automatically switches to **OpenAI (`gpt-4o-mini`)** when `OPENAI_API_KEY` is configured in `.env`.

---

## Application Demo

### Demo 1 — Billing Balance & Payment History Lookup

**Prompt:** `Show overdue balance and payment history for POL000001`

The supervisor routes the request to `billing_agent`, which queries both `overdue` and `pending` invoices (`BILL000001`, `BILL000002`) alongside recent payment transactions (`PAY000001`, `PAY000002`) from SQLite and returns a grounded breakdown (`$371.00` total due).

![Billing Support Demo](assets/Billing_Support_Demo.png)

---

### Demo 2 — Claims Status & Coverage Verification

**Prompt:** `What is the current status of claim CLM000001?`

The supervisor routes the request to `claims_agent`, which retrieves claim `CLM000001` on auto policy `POL000002` (`Under Review`, `$4,850.00` estimated collision loss, and adjuster notes) and follows up with the remaining suggested questions.

![Claims and Coverage Demo](assets/Claims_Coverage_Demo.png)

---

## Architecture

```mermaid
flowchart TD
    UI["User (Streamlit UI - app.py)"] --> WF["Workflow Orchestrator (src/workflow.py)"]
    WF --> SUP["supervisor_agent (Intent, ID Extraction & Loop Guard)"]

    SUP -->|Missing ID| CLARIFY["Non-Blocking Clarification Pause -> END"]
    SUP -->|Policy & Auto Details| POL["policy_agent"]
    SUP -->|Invoices & Payments| BILL["billing_agent"]
    SUP -->|Claim Tracking| CLM["claims_agent"]
    SUP -->|General Insurance FAQ| FAQ["general_help_agent (FAQ RAG)"]
    SUP -->|Human / Fraud / Loop Cap| ESC["human_escalation_agent"]
    SUP -->|Resolved| FINAL["final_answer_agent"]

    POL --> SQL[("SQLite Operational DB (src/tools.py)")]
    BILL --> SQL
    CLM --> SQL
    FAQ --> RET[("FAQ Retriever: TF-IDF / ChromaDB (src/retriever.py)")]

    SQL --> SUP
    RET --> SUP

    FINAL --> RESP["Grounded Conversational Response"]
    ESC --> RESP
    RESP --> UI
```

### System Architecture Overview

![System Architecture Diagram](assets/insurance_agent_architecture_diagram.jpg)

### Module Breakdown

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| **UI** | `app.py` | Clean Streamlit chat interface (`820px` centered column), rounded conversation bubbles, standard suggested-question buttons with stateful tracking, minimal `+ New Chat` sidebar, and auto-detected OpenAI mode. |
| **Orchestration** | `src/workflow.py` | `InsuranceSupportWorkflow` and `ConversationSession` managing multi-turn history, seamless resume after non-blocking clarification pauses, and structured `WorkflowResult` telemetry. |
| **Graph & Nodes** | `src/graph.py` | 7-node LangGraph `StateGraph` (`supervisor_agent`, `policy_agent`, `billing_agent`, `claims_agent`, `general_help_agent`, `human_escalation_agent`, `final_answer_agent`) with `n_iteration >= 3` safety escalation. |
| **Database** | `src/database.py` | Deterministic SQLite seeding (`seed=42`) creating 6 relational tables (`customers`, `policies`, `auto_policy_details`, `billing`, `payments`, `claims`) with 4 showcase profiles (`CUST0001`–`CUST0004`) plus synthetic records. |
| **Retrieval** | `src/retriever.py` | Bundled 28-item curated insurance FAQ knowledge base ranked via `scikit-learn` TF-IDF cosine similarity offline, with optional idempotent ChromaDB (`upsert`) support. |
| **Tools & Schemas** | `src/tools.py`, `src/schemas.py` | Parameterized SQLite lookup tools (`overdue` + `pending` billing retrieval, `None`-input guards, structured `tool_traces`), explicit `GraphState(TypedDict)`, Pydantic `SupervisorDecision`, and fenced-JSON parser (`parse_supervisor_json`). |
| **LLM Client** | `src/llm_client.py` | Dual-mode execution engine supporting Offline Deterministic Mode (zero API key) and Live OpenAI Mode (`gpt-4o-mini`) with safe multi-round tool-calling loops. |
| **Config** | `src/config.py` | Safe `.env` loading via `Settings` / `get_settings()` without import-time logging side effects; supports `OPENAI_API_KEY` with fallback to `OPEN_AI_KEY`. |

---

## Sample queries

Use any of the deterministically seeded showcase profiles (`CUST0001`, `POL000001`, `POL000002`, `CLM000001`) or test multi-turn clarification and escalation flows:

| Scenario | Sample Query | Routed Agent |
| :--- | :--- | :--- |
| **Billing & Overdue Balance** | `Show overdue balance and payment history for POL000001` | `billing_agent` |
| **Auto Policy & Deductibles** | `Check coverage limits and deductibles for policy POL000002` | `policy_agent` |
| **Customer Overview** | `Show all policies and billing summary for CUST0001` | `policy_agent` / `billing_agent` |
| **Claim Status Tracking** | `What is the current status of claim CLM000001?` | `claims_agent` |
| **Multi-Turn Clarification** | Turn 1: `Check my balance` → Turn 2: `POL000001` | `supervisor_agent` (pause) → `billing_agent` |
| **General Insurance FAQ** | `What is the difference between collision and comprehensive coverage?` | `general_help_agent` |
| **Human Escalation** | `I noticed an unauthorized charge and want to speak with a human supervisor` | `human_escalation_agent` |

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/AShirsat96/Multi-Agent-Insurance-System.git
cd Multi-Agent-Insurance-System

python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit application

```bash
streamlit run app.py
```

The SQLite database (`data/insurance_support.db`) seeds automatically on first launch. Leave `OPENAI_API_KEY` blank to run immediately in Offline Deterministic Mode, or set it in `.env` to activate Live OpenAI Mode.

### 4. Run the test suite (26 tests)

```bash
python -m pytest -v
```

---

## Repository structure

```text
Multi-Agent-Insurance-System/
├── .env.example
├── .gitignore
├── README.md
├── app.py
├── pyproject.toml
├── requirements.txt
├── assets/
│   ├── Billing_Support_Demo.png
│   ├── Claims_Coverage_Demo.png
│   └── insurance_agent_architecture_diagram.jpg
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── graph.py
│   ├── llm_client.py
│   ├── retriever.py
│   ├── schemas.py
│   ├── tools.py
│   └── workflow.py
└── tests/
    ├── __init__.py
    ├── test_database.py
    ├── test_retriever.py
    ├── test_schemas.py
    ├── test_tools.py
    └── test_workflow.py
```

---

## Configuration

Copy `.env.example` to `.env` to customize runtime settings:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | *(unset)* | OpenAI API key for Live OpenAI Mode (also checks legacy `OPEN_AI_KEY`). When unset, the app runs in Offline Deterministic Mode. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat completion model used across Supervisor and Specialist agents in Live OpenAI Mode. |
| `INSURANCE_DB_PATH` | `data/insurance_support.db` | Path to the SQLite database file (created and deterministically seeded automatically if missing). |
| `CHROMA_DB_PATH` | `data/chroma_db` | Persistent directory used when optional ChromaDB retrieval is enabled. |
| `ENABLE_CHROMADB` | `false` | Set to `true` (with `chromadb` installed) to use ChromaDB vector search instead of the default offline TF-IDF retriever. |
| `MAX_ITERATIONS` | `3` | Maximum supervisor routing iterations per turn before escalating cleanly to `human_escalation_agent`. |

---

## About the Author

**Aniket Shirsat** - AI Engineer | Data Scientist | Generative AI

🌐 [https://aniketdshirsat.com](https://aniketdshirsat.com) · 💼 [https://www.linkedin.com/in/aniketshirsatsg/](https://www.linkedin.com/in/aniketshirsatsg/)

---

## License

This project is licensed under the **MIT License**.
