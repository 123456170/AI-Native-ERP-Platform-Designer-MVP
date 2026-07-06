import json
import datetime as dt
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional
import random
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# AI-Native ERP Platform Prototype (No API key required)
# Modules: Finance, Procurement, Inventory, HR-lite
# Features: Ledger integrity, approvals, policy engine,
# anomaly alerts, forecasting agents, roadmap + schema,
# MVP code blueprint + migration strategy
# ============================================================

st.set_page_config(
    page_title="AI-Native ERP Platform",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Data Models
# -----------------------------
@dataclass
class LedgerEntry:
    id: int
    timestamp: str
    module: str
    debit_account: str
    credit_account: str
    amount: float
    description: str
    prev_hash: str
    hash: str

@dataclass
class ApprovalStep:
    level: int
    role: str
    approved: bool
    approver: Optional[str]
    approved_at: Optional[str]

@dataclass
class WorkflowRecord:
    id: int
    type: str
    requester: str
    amount: float
    status: str
    steps: List[Dict[str, Any]]
    created_at: str

@dataclass
class PolicyRule:
    id: int
    name: str
    expression: str
    severity: str
    active: bool
    action: str


# -----------------------------
# Helpers
# -----------------------------
def simple_hash(payload: str) -> str:
    # Deterministic lightweight hash (not cryptographic, just demo)
    return str(abs(hash(payload)))[:16]

def chain_hash(prev_hash: str, item_payload: Dict[str, Any]) -> str:
    data = json.dumps(item_payload, sort_keys=True) + "|" + prev_hash
    return simple_hash(data)

def now_iso() -> str:
    return dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

def default_chart_theme():
    return "plotly_white"

def init_state():
    if "ledger" not in st.session_state:
        st.session_state.ledger = []
    if "workflows" not in st.session_state:
        st.session_state.workflows = []
    if "policies" not in st.session_state:
        st.session_state.policies = [
            PolicyRule(
                id=1,
                name="PO Threshold Approval",
                expression="module == 'procurement' and amount > 10000",
                severity="high",
                active=True,
                action="require_cfo_approval",
            ),
            PolicyRule(
                id=2,
                name="Suspicious Vendor Spike",
                expression="module == 'procurement' and amount > historical_avg * 2",
                severity="medium",
                active=True,
                action="flag_anomaly",
            ),
            PolicyRule(
                id=3,
                name="Negative Inventory Prevention",
                expression="module == 'inventory' and projected_qty < 0",
                severity="high",
                active=True,
                action="block_transaction",
            ),
        ]
    if "roadmap_df" not in st.session_state:
        st.session_state.roadmap_df = pd.DataFrame(
            [
                {"Phase": "0-2 months", "Milestone": "Core Ledger + Event Bus + NL Command Router", "Outcome": "Audit-safe transactions & unified command layer"},
                {"Phase": "2-4 months", "Milestone": "Procurement + Approval Chains + Policy Engine", "Outcome": "Controlled spend automation"},
                {"Phase": "4-6 months", "Milestone": "Inventory + Anomaly Detection + Forecasting Agent v1", "Outcome": "Stock risk reduction"},
                {"Phase": "6-9 months", "Milestone": "HR-lite + Plugin Marketplace + Agent Orchestration", "Outcome": "Extensible operations platform"},
                {"Phase": "9-12 months", "Milestone": "Multi-entity finance + Predictive close + Compliance packs", "Outcome": "Enterprise readiness"},
            ]
        )

def add_ledger_entry(module: str, debit: str, credit: str, amount: float, description: str):
    ledger: List[LedgerEntry] = st.session_state.ledger
    prev_hash = ledger[-1].hash if ledger else "GENESIS"
    entry_id = len(ledger) + 1
    payload = {
        "id": entry_id,
        "timestamp": now_iso(),
        "module": module,
        "debit_account": debit,
        "credit_account": credit,
        "amount": amount,
        "description": description,
    }
    h = chain_hash(prev_hash, payload)
    entry = LedgerEntry(prev_hash=prev_hash, hash=h, **payload)
    ledger.append(entry)

def verify_ledger_chain() -> Dict[str, Any]:
    ledger: List[LedgerEntry] = st.session_state.ledger
    if not ledger:
        return {"ok": True, "checked": 0, "message": "Ledger is empty but valid."}

    prev = "GENESIS"
    for i, e in enumerate(ledger, start=1):
        payload = {
            "id": e.id,
            "timestamp": e.timestamp,
            "module": e.module,
            "debit_account": e.debit_account,
            "credit_account": e.credit_account,
            "amount": e.amount,
            "description": e.description,
        }
        expected = chain_hash(prev, payload)
        if e.prev_hash != prev or e.hash != expected:
            return {
                "ok": False,
                "checked": i,
                "message": f"Chain break at entry #{e.id}",
                "entry": asdict(e),
                "expected_hash": expected,
                "expected_prev_hash": prev,
            }
        prev = e.hash

    return {"ok": True, "checked": len(ledger), "message": "Ledger chain verified."}

def parse_nl_command(command: str) -> Dict[str, Any]:
    """
    Very lightweight natural-language parser.
    Supported patterns (examples):
      - "create po 15000 for laptops"
      - "record expense 1200 travel"
      - "receive inventory 80 units"
      - "hire employee"
    """
    cmd = command.lower().strip()
    out = {"intent": "unknown", "raw": command}

    tokens = cmd.replace(",", " ").split()
    amount = None
    for t in tokens:
        t_clean = t.replace("$", "")
        if t_clean.replace(".", "", 1).isdigit():
            amount = float(t_clean)
            break

    if "create po" in cmd or ("po" in tokens and "create" in tokens):
        out.update({"intent": "create_po", "amount": amount or 0.0, "description": command})
    elif "record expense" in cmd or "expense" in tokens:
        out.update({"intent": "record_expense", "amount": amount or 0.0, "description": command})
    elif "receive inventory" in cmd or ("inventory" in tokens and "receive" in tokens):
        out.update({"intent": "receive_inventory", "amount": amount or 0.0, "description": command})
    elif "hire" in tokens or "employee" in tokens:
        out.update({"intent": "hire_employee", "amount": amount or 0.0, "description": command})
    return out

def create_approval_workflow(work_type: str, requester: str, amount: float) -> WorkflowRecord:
    levels = [
        ApprovalStep(level=1, role="Manager", approved=False, approver=None, approved_at=None),
    ]
    if amount > 5000:
        levels.append(ApprovalStep(level=2, role="Finance Controller", approved=False, approver=None, approved_at=None))
    if amount > 10000:
        levels.append(ApprovalStep(level=3, role="CFO", approved=False, approver=None, approved_at=None))

    wf = WorkflowRecord(
        id=len(st.session_state.workflows) + 1,
        type=work_type,
        requester=requester,
        amount=amount,
        status="pending",
        steps=[asdict(s) for s in levels],
        created_at=now_iso(),
    )
    st.session_state.workflows.append(wf)
    return wf

def approve_step(workflow_id: int, role: str, approver: str):
    for wf in st.session_state.workflows:
        if wf.id == workflow_id:
            # find first unapproved step
            for s in wf.steps:
                if not s["approved"]:
                    if s["role"] != role:
                        return f"Next required role is {s['role']}, not {role}"
                    s["approved"] = True
                    s["approver"] = approver
                    s["approved_at"] = now_iso()
                    if all(x["approved"] for x in wf.steps):
                        wf.status = "approved"
                    return f"Approved step {s['level']} ({role})"
            return "Workflow already fully approved."
    return "Workflow not found."

def evaluate_policy(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Very simple rule evaluator for demo purposes.
    """
    alerts = []
    historical_avg = context.get("historical_avg", 1000.0)
    projected_qty = context.get("projected_qty", 10)

    for r in st.session_state.policies:
        if not r.active:
            continue
        try:
            expr_env = dict(context)
            expr_env["historical_avg"] = historical_avg
            expr_env["projected_qty"] = projected_qty
            hit = eval(r.expression, {"__builtins__": {}}, expr_env)
            if hit:
                alerts.append({
                    "rule_id": r.id,
                    "rule_name": r.name,
                    "severity": r.severity,
                    "action": r.action,
                    "timestamp": now_iso(),
                })
        except Exception as e:
            alerts.append({
                "rule_id": r.id,
                "rule_name": r.name,
                "severity": "error",
                "action": f"rule_eval_error: {e}",
                "timestamp": now_iso(),
            })
    return alerts

def generate_forecast_df(periods: int = 12, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)
    base = 10000
    trend = np.linspace(0, 3500, periods)
    season = 1200 * np.sin(np.linspace(0, 3*np.pi, periods))
    noise = np.random.normal(0, 500, periods)
    actual = base + trend + season + noise
    forecast = pd.Series(actual).rolling(3, min_periods=1).mean().values + np.random.normal(0, 250, periods)

    months = pd.date_range(pd.Timestamp.today().normalize(), periods=periods, freq="MS")
    return pd.DataFrame({
        "month": months,
        "actual_revenue": np.round(actual, 2),
        "forecast_revenue": np.round(forecast, 2),
    })

def architecture_markdown() -> str:
    return """
### AI-Native ERP Reference Architecture

**1) Experience Layer**
- Streamlit / Web UI
- Natural language command box
- Task timeline, alerts, approvals, dashboards

**2) Orchestration Layer**
- NL Command Router (intent + entity extraction)
- Workflow Engine (state machine)
- Agent Runtime (forecasting, anomaly, policy copilot)

**3) Domain Microservices**
- Finance Service (GL, AP/AR-lite, journal posting)
- Procurement Service (vendors, POs, approvals)
- Inventory Service (stock movements, reorder points)
- HR-lite Service (employees, org units, leave basics)

**4) Trust & Control**
- Immutable Ledger Chain (hash linked)
- Policy Engine (declarative rules)
- Approval Chain Engine (multi-level)
- Audit Trail + Explainability log

**5) Data & Integration**
- Event Bus (Kafka/NATS style topics)
- OLTP store per service + analytical warehouse
- Plugin Marketplace (signed connectors/workers)
- External connectors (ERP legacy, payroll, banking, BI)
"""

def schema_sql() -> str:
    return """-- Core schema (MVP)
CREATE TABLE ledger_entries (
  id BIGSERIAL PRIMARY KEY,
  ts TIMESTAMP NOT NULL,
  module VARCHAR(50) NOT NULL,
  debit_account VARCHAR(100) NOT NULL,
  credit_account VARCHAR(100) NOT NULL,
  amount NUMERIC(18,2) NOT NULL,
  description TEXT,
  prev_hash VARCHAR(128) NOT NULL,
  hash VARCHAR(128) NOT NULL
);

CREATE TABLE workflows (
  id BIGSERIAL PRIMARY KEY,
  type VARCHAR(50) NOT NULL,
  requester VARCHAR(120) NOT NULL,
  amount NUMERIC(18,2) NOT NULL,
  status VARCHAR(20) NOT NULL,
  created_at TIMESTAMP NOT NULL
);

CREATE TABLE workflow_steps (
  id BIGSERIAL PRIMARY KEY,
  workflow_id BIGINT REFERENCES workflows(id),
  level INT NOT NULL,
  role VARCHAR(100) NOT NULL,
  approved BOOLEAN DEFAULT FALSE,
  approver VARCHAR(120),
  approved_at TIMESTAMP
);

CREATE TABLE policy_rules (
  id BIGSERIAL PRIMARY KEY,
  name VARCHAR(120) NOT NULL,
  expression TEXT NOT NULL,
  severity VARCHAR(20) NOT NULL,
  active BOOLEAN DEFAULT TRUE,
  action VARCHAR(120) NOT NULL
);

CREATE TABLE anomaly_alerts (
  id BIGSERIAL PRIMARY KEY,
  rule_id BIGINT REFERENCES policy_rules(id),
  severity VARCHAR(20),
  details JSONB,
  created_at TIMESTAMP NOT NULL
);

CREATE TABLE events (
  id BIGSERIAL PRIMARY KEY,
  topic VARCHAR(120) NOT NULL,
  payload JSONB NOT NULL,
  created_at TIMESTAMP NOT NULL
);

CREATE TABLE plugins (
  id BIGSERIAL PRIMARY KEY,
  name VARCHAR(120) NOT NULL,
  version VARCHAR(30) NOT NULL,
  signature VARCHAR(255) NOT NULL,
  permissions JSONB NOT NULL,
  active BOOLEAN DEFAULT TRUE
);
"""

def migration_strategy_md() -> str:
    return """
### Migration Strategy (Legacy ERP -> AI-Native ERP)

1. **Strangler pattern by capability**
   - Start with procurement approvals and ledger mirror posting.
   - Keep legacy ERP as system-of-record initially.

2. **Dual-write + reconciliation**
   - Write transactions to new ledger and legacy adapter.
   - Reconcile nightly using control totals and hash checkpoints.

3. **Event-first integration**
   - Publish domain events from legacy CDC + new services.
   - Normalize events with canonical schema contracts.

4. **Progressive cutover**
   - Phase A: Read-only analytics + anomaly alerts.
   - Phase B: New approvals + policy decisions in production.
   - Phase C: Journal posting ownership moved to new finance service.
   - Phase D: Decommission old module endpoints.

5. **Risk controls**
   - Feature flags, canary orgs, replayable event logs.
   - Immutable audit journal, rollback through compensating events.
"""

def mvp_code_blueprint() -> str:
    return """
# MVP Microservice Blueprint (Pseudo-Structure)

services/
  finance/
    app.py
    domain/journal.py
    adapters/postgres.py
    events/publisher.py
  procurement/
    app.py
    domain/purchase_order.py
    domain/approval.py
  inventory/
    app.py
    domain/stock.py
  hr_lite/
    app.py
    domain/employee.py
  policy_engine/
    app.py
    rules/
  agent_runtime/
    app.py
    agents/forecast_agent.py
    agents/anomaly_agent.py
platform/
  event_bus/
  plugin_marketplace/
  observability/
"""

# -----------------------------
# App UI
# -----------------------------
init_state()

st.title("🏢 AI-Native ERP Platform Designer & MVP")
st.caption("Finance • Procurement • Inventory • HR-lite | Natural Language + Autonomous Workflows")

with st.sidebar:
    st.header("⚙️ Controls")
    st.write("No API key required. Everything runs locally in-session.")
    if st.button("Seed demo transactions"):
        add_ledger_entry("finance", "Cash", "Revenue", 5400, "Monthly subscription receipts")
        add_ledger_entry("procurement", "Office Equipment", "Accounts Payable", 12500, "PO for developer laptops")
        add_ledger_entry("inventory", "Inventory Asset", "Goods Received Not Invoiced", 3200, "Receive 80 units SKU-A")
        st.success("Demo transactions seeded.")

    if st.button("Reset session data"):
        for k in ["ledger", "workflows", "policies", "roadmap_df"]:
            if k in st.session_state:
                del st.session_state[k]
        init_state()
        st.success("Session reset complete.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Natural Language Ops",
    "Ledger Integrity",
    "Approvals & Policy",
    "Anomaly + Forecasting Agents",
    "Architecture + Schema",
    "Roadmap + Migration",
])

with tab1:
    st.subheader("Natural Language Command Center")
    user_cmd = st.text_input("Try commands like: 'create po 15000 for laptops', 'record expense 1200 travel'")
    requester = st.text_input("Requester", value="alex@company.com")

    if st.button("Run Command"):
        parsed = parse_nl_command(user_cmd)
        st.json(parsed)

        intent = parsed.get("intent")
        amt = float(parsed.get("amount", 0.0))
        desc = parsed.get("description", user_cmd)

        if intent == "create_po":
            wf = create_approval_workflow("purchase_order", requester, amt)
            add_ledger_entry("procurement", "Expense Clearing", "Accounts Payable", amt, desc)
            st.success(f"PO workflow #{wf.id} created with {len(wf.steps)} approval step(s).")
        elif intent == "record_expense":
            add_ledger_entry("finance", "Operating Expense", "Cash", amt, desc)
            st.success("Expense recorded into ledger.")
        elif intent == "receive_inventory":
            add_ledger_entry("inventory", "Inventory Asset", "GRNI", max(amt, 1.0), desc)
            st.success("Inventory receipt posted.")
        elif intent == "hire_employee":
            wf = create_approval_workflow("hire_request", requester, max(amt, 1000))
            st.success(f"Hire workflow #{wf.id} created.")
        else:
            st.warning("Intent not recognized. Try a clearer command.")

with tab2:
    st.subheader("Ledger with Hash-Chain Integrity")
    result = verify_ledger_chain()
    if result["ok"]:
        st.success(f"✅ {result['message']} (entries checked: {result['checked']})")
    else:
        st.error(f"❌ {result['message']}")
        st.json(result)

    ledger_rows = [asdict(x) for x in st.session_state.ledger]
    if ledger_rows:
        df = pd.DataFrame(ledger_rows)
        st.dataframe(df, use_container_width=True)

        fig = px.bar(df, x="module", y="amount", color="module", title="Posted Amount by Module", template=default_chart_theme())
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No ledger entries yet. Add some via Natural Language Ops.")

with tab3:
    st.subheader("Approval Chains + Policy Engine")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Workflows")
        if st.session_state.workflows:
            wf_df = pd.DataFrame([asdict(w) for w in st.session_state.workflows])
            st.dataframe(wf_df[["id", "type", "requester", "amount", "status", "created_at"]], use_container_width=True)
        else:
            st.info("No workflows yet.")

    with col2:
        st.markdown("#### Approve Next Step")
        wf_id = st.number_input("Workflow ID", min_value=1, step=1, value=1)
        role = st.selectbox("Role", ["Manager", "Finance Controller", "CFO"])
        approver = st.text_input("Approver Name", value="Approver User")
        if st.button("Approve"):
            msg = approve_step(int(wf_id), role, approver)
            st.success(msg)

    st.markdown("#### Policy Rules")
    pol_df = pd.DataFrame([asdict(p) for p in st.session_state.policies])
    st.dataframe(pol_df, use_container_width=True)

    st.markdown("#### Evaluate Policy on Sample Context")
    module = st.selectbox("Module", ["procurement", "inventory", "finance"])
    amount = st.number_input("Amount", min_value=0.0, value=12000.0, step=100.0)
    historical_avg = st.number_input("Historical Avg", min_value=1.0, value=5000.0, step=100.0)
    projected_qty = st.number_input("Projected Qty", value=-5, step=1)

    if st.button("Run Policy Evaluation"):
        ctx = {
            "module": module,
            "amount": float(amount),
            "historical_avg": float(historical_avg),
            "projected_qty": int(projected_qty),
        }
        alerts = evaluate_policy(ctx)
        if alerts:
            st.warning(f"{len(alerts)} alert(s) generated.")
            st.dataframe(pd.DataFrame(alerts), use_container_width=True)
        else:
            st.success("No policy alerts.")

with tab4:
    st.subheader("Anomaly Alerts + Forecasting Agent")
    st.markdown("Simple statistical signals for MVP demonstration.")

    df_fc = generate_forecast_df(periods=12, seed=42)
    df_fc["error"] = (df_fc["actual_revenue"] - df_fc["forecast_revenue"]).abs()
    threshold = df_fc["error"].mean() + 1.5 * df_fc["error"].std()
    df_fc["anomaly"] = df_fc["error"] > threshold

    fig = px.line(
        df_fc,
        x="month",
        y=["actual_revenue", "forecast_revenue"],
        title="Revenue: Actual vs Forecast (Agent v1)",
        template=default_chart_theme(),
    )
    st.plotly_chart(fig, use_container_width=True)

    anoms = df_fc[df_fc["anomaly"]]
    if not anoms.empty:
        st.error(f"Detected {len(anoms)} anomaly month(s).")
        st.dataframe(anoms[["month", "actual_revenue", "forecast_revenue", "error"]], use_container_width=True)
    else:
        st.success("No anomalies detected.")

with tab5:
    st.subheader("Modular Microservices + Event Bus + Plugin Marketplace")
    st.markdown(architecture_markdown())

    st.markdown("### SQL Schema (MVP)")
    st.code(schema_sql(), language="sql")

    st.markdown("### MVP Code Structure")
    st.code(mvp_code_blueprint(), language="text")

with tab6:
    st.subheader("Roadmap + Migration Strategy")
    st.dataframe(st.session_state.roadmap_df, use_container_width=True)

    fig = px.timeline(
        st.session_state.roadmap_df.assign(
            Start=pd.to_datetime(["2026-07-01", "2026-09-01", "2026-11-01", "2027-01-01", "2027-04-01"]),
            Finish=pd.to_datetime(["2026-08-31", "2026-10-31", "2026-12-31", "2027-03-31", "2027-06-30"]),
        ),
        x_start="Start",
        x_end="Finish",
        y="Milestone",
        color="Phase",
        title="Delivery Roadmap",
        template=default_chart_theme(),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(migration_strategy_md())

st.divider()
st.caption("Prototype only. For production: replace eval-based rules, add cryptographic hash/signatures, RBAC, idempotency, retries, and secure event contracts.")