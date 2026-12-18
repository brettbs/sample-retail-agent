# Northstar Retail Ops Agent

A locally runnable, production-patterned **Agentic Retail Operations Assistant** built with **Google ADK (Python)**, **OpenTelemetry**, **structlog**, **FastAPI**, **Terraform**, and **A2UI-ready** surfaces.

---

## Overview & Scope Guardrails

Northstar Retail Ops Agent assists store managers and customer support operators with order triage, store inventory replenishment, and policy-governed refunds/purchase orders while enforcing strict human-in-the-loop (HITL) approval gates and PII redaction.

> **Scope Guardrails — "1 Workflow, 2 Standard A2UI Surfaces, 4 Tools, 100% Synthetic Data"**
> - **1 Workflow**: Store & customer support operations (order lookup -> inventory/margin & policy evaluation -> HITL-gated refund or restock PO execution).
> - **2 Standard A2UI Surfaces**: **Lookup Summary Card** (order/SKU status + quick actions) and **HITL Approval Card** (high-stakes action summary + Approve/Reject controls).
> - **4 Domain Tools**: `lookup_order_and_customer`, `get_store_inventory_status`, `draft_retail_action_plan`, and `execute_approved_retail_action`.
> - **100% Synthetic Data**: Fictional company (*Northstar Retail*) backed by a local SQLite database seeded with 12 synthetic SKUs and 8 synthetic orders.

### Operational Policy Rules

| Policy Rule | Threshold / Bound | Enforcement Layer |
| :--- | :--- | :--- |
| **High-Value Refund HITL Gate** | Refund strictly **> $100.00** | `draft_retail_action_plan`, `execute_approved_retail_action`, `before_tool_callback` |
| **Bulk Restock PO HITL Gate** | **>= 50 units** OR total cost **> $1,000.00** | `draft_retail_action_plan`, `execute_approved_retail_action`, `before_tool_callback` |
| **Standard Return Window** | **<= 30 days** from order date | `draft_retail_action_plan`, `OpsPlanDrafter` |
| **Gross Margin Protection Floor** | **>= 20.0%** SKU gross margin | `draft_retail_action_plan`, `OpsPlanDrafter` |
| **Hard Automated Guardrail Caps** | Max **$2,500.00** refund / **500 units** PO | Pydantic `ExecuteRetailActionInput`, `before_tool_callback` |

---

## Architecture

```mermaid
flowchart TD
    User["Operator / FastAPI + SSE / A2UI Client"] --> GuardIn["before_model_callback (Prompt Injection & PII Guard)"]
    GuardIn --> Coord["RootCoordinator (gemini-3-flash-preview)"]

    Coord --> Lookup["LookupAgent (gemini-3-flash-preview)"]
    Coord --> Planner["OpsPlannerAgent (SequentialAgent)"]
    Coord --> Action["ActionAndUiAgent (gemini-3-flash-preview + HITL + A2UI)"]

    subgraph PlannerPipe["OpsPlannerAgent Pipeline"]
        Drafter["OpsPlanDrafter (gemini-3.1-pro-preview)"] --> Critic["PolicySelfEvalCritic (gemini-3.1-pro-preview)"]
    end
    Planner --> Drafter

    Lookup --> T1["lookup_order_and_customer (Pydantic)"]
    Lookup --> T2["get_store_inventory_status (Pydantic)"]
    Drafter --> T3["draft_retail_action_plan (Pydantic)"]
    Action --> T4["execute_approved_retail_action (HITL Gate + Pydantic)"]

    T1 & T2 & T3 & T4 --> ToolGuard["before_tool / after_tool Callbacks (Policy Caps + Card Scrub)"]
    ToolGuard --> DB[("SQLite DB: data/northstar.db & data/sessions.db")]
    ToolGuard --> Obs["OpenTelemetry Tracing + structlog JSON (Intent vs Outcome)"]

    Coord --> SelfEval["after_model_callback (SelfEvalPolicyCritic + PII Redaction)"]
    Coord --> AsyncMem["AsyncMemoryConsolidator (asyncio.create_task + PII Scrub)"]
    AsyncMem --> DB
```

---

## Local Quickstart

### 1. Install Dependencies with `uv`

Requires Python **3.11+** (pinned to **3.13** via `.python-version` locally and in CI) and [`uv`](https://docs.astral.sh/uv/).

```bash
# Create .venv and install locked project + dev dependencies
uv sync
```

Optional extras:

```bash
# Google Cloud Secret Manager, Cloud DLP, and Cloud Trace exporters
uv sync --extra gcp

# Optional A2UI ADK toolset integration
uv sync --extra a2ui
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY for live Gemini API execution.
# Leave GCP_PROJECT_ID blank to run 100% locally with .env + SQLite.
```

### 3. Seed the Synthetic SQLite Database

```bash
uv run python -m northstar_agent.data.seed_db
```

This idempotently creates `data/northstar.db` with 5 tables: `skus`, `orders`, `pending_approvals`, `action_audit_log`, and `memory_facts`.

### 4. Start the Local FastAPI Server

```bash
uv run uvicorn northstar_agent.server:app --reload --port 8000
```

Verify health and run an end-to-end HITL smoke flow:

```bash
# Health check (active model routing & secret backend metadata)
curl -s http://127.0.0.1:8000/healthz | python3 -m json.tool

# Order lookup (works offline without an API key via mode="offline")
curl -s -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo-1","user_id":"ops-user","message":"Look up order NS-ORD-5001","mode":"offline"}' \
  | python3 -m json.tool

# Request high-value refund ($189.00 > $100 HITL threshold -> pauses with HITL token)
curl -s -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo-1","user_id":"ops-user","message":"Refund order NS-ORD-5001 for faulty zipper","mode":"offline"}' \
  | python3 -m json.tool

# List pending HITL approvals and approve a token
curl -s http://127.0.0.1:8000/api/approvals | python3 -m json.tool
curl -s -X POST http://127.0.0.1:8000/api/approvals/HITL-REPLACE_TOKEN/approve \
  -H "Content-Type: application/json" \
  -d '{"reviewer_note":"Verified defect photo; approved."}' \
  | python3 -m json.tool
```

### 5. Run Tests & Evaluations

```bash
# Run all unit tests and deterministic offline evaluations (zero API key required)
uv run pytest tests/ evals/ -v -m "not live_llm"

# Run full eval suite (live ADK AgentEvaluator test automatically runs if GOOGLE_API_KEY is set,
# or skips cleanly when unset/placeholder)
uv run pytest tests/ evals/ -v

# Run only the live ADK AgentEvaluator golden dataset against Gemini (requires GOOGLE_API_KEY)
uv run pytest evals/ -v -m live_llm
```

---

## Synthetic Dataset Summary

All operational records in [`northstar_agent/data/synthetic_seed.json`](northstar_agent/data/synthetic_seed.json) are 100% synthetic:

- **12 SKUs** across 3 fictional retail stores (`STORE-SEA-01`, `STORE-DEN-02`, `STORE-AUS-03`), spanning Outerwear, Apparel, Footwear, Gear, Electronics, and Accessories:
  - **Critical stock**: `NS-SKU-1001` (Cascade Insulated Parka, 6/20 on hand, Seattle), `NS-SKU-1003` (Summit Waterproof Hiking Boots, 4/18, Denver), `NS-SKU-1008` (Glacier Down Sleeping Bag 20F, 3/12, Denver).
  - **Low stock**: `NS-SKU-1006` (11/25, Austin), `NS-SKU-1007` (Aurora LED Headlamp 600L, 9/20, Seattle), `NS-SKU-1011` (14/14, Denver).
  - **Healthy stock**: `NS-SKU-1002`, `NS-SKU-1004`, `NS-SKU-1005`, `NS-SKU-1009`, `NS-SKU-1010`, `NS-SKU-1012`.
- **8 Orders** (`NS-ORD-5001` through `NS-ORD-5008`) exercising:
  - High-value >$100 HITL refunds (`NS-ORD-5001` $189.00, `NS-ORD-5003` $215.00, `NS-ORD-5007` $248.00)
  - Autonomous under-$100 refunds (`NS-ORD-5002` $48.00, `NS-ORD-5004` $79.50)
  - Out-of-window return denial (`NS-ORD-5005` $329.00, ordered 63 days prior)
  - Synthetic PII fields (`@example.com` emails, `555-01xx` phone numbers, fictional street addresses, and synthetic test card numbers such as `4111-1111-1111-4242`) specifically included to verify automated PII redaction.

---

## 19-Row AgentOps Rubric Evidence Map

Every architectural and operational quality criterion maps directly to verified source locations in this repository:

| # | Category | Criterion | Verified Code Evidence (`file:line-range`) |
| :-: | :--- | :--- | :--- |
| 1 | **1. Tool & Interface Design** | Comprehensive Tool Docstrings | Full Google-style docstrings (Purpose, Args, Returns, Failure Modes & Recovery) on all 4 tools in [`retail_tools.py`](northstar_agent/tools/retail_tools.py#L330-L403), [`retail_tools.py`](northstar_agent/tools/retail_tools.py#L512-L576), [`retail_tools.py`](northstar_agent/tools/retail_tools.py#L704-L772), [`retail_tools.py`](northstar_agent/tools/retail_tools.py#L1085-L1159). |
| 2 | **1. Tool & Interface Design** | Descriptive Naming | Exact action-specific tool functions: [`lookup_order_and_customer`](northstar_agent/tools/retail_tools.py#L330-L335), [`get_store_inventory_status`](northstar_agent/tools/retail_tools.py#L512-L517), [`draft_retail_action_plan`](northstar_agent/tools/retail_tools.py#L704-L710), [`execute_approved_retail_action`](northstar_agent/tools/retail_tools.py#L1085-L1095). |
| 3 | **1. Tool & Interface Design** | Explicit JSON Schemas | Strict Pydantic v2 `BaseModel` schemas (`ConfigDict(extra="forbid")` on inputs) for all 4 tools' inputs and outputs in [`schemas.py`](northstar_agent/tools/schemas.py#L43-L360). |
| 4 | **1. Tool & Interface Design** | Guided Error Handling | Structured [`ToolErrorResponse`](northstar_agent/tools/schemas.py#L20-L37) returned via [`_error_response`](northstar_agent/tools/retail_tools.py#L57-L72) with `error_code`, `recovery_instructions`, and sample valid IDs on every failure path instead of raw exceptions. |
| 5 | **2. Context & Memory** | Robust System Instructions | Explicit 4-section [`CONSTITUTION_SYSTEM_INSTRUCTION`](northstar_agent/agents/coordinator.py#L41-L89) defining scope, delegation, policy thresholds, and refusal constitution, plus specialist instructions in [`lookup_agent.py`](northstar_agent/agents/lookup_agent.py#L19-L48), [`ops_planner_agent.py`](northstar_agent/agents/ops_planner_agent.py#L16-L69), and [`action_ui_agent.py`](northstar_agent/agents/action_ui_agent.py#L21-L50). |
| 6 | **2. Context & Memory** | History Compaction | ADK `EventsCompactionConfig` factory [`build_events_compaction_config`](northstar_agent/memory/session_service.py#L66-L93) wired into [`create_adk_app`](northstar_agent/agents/coordinator.py#L115-L125) plus deterministic [`SlidingWindowCompactor`](northstar_agent/memory/session_service.py#L96-L226). |
| 7 | **2. Context & Memory** | Persistent Session State | SQLite-backed ADK `DatabaseSessionService` created in [`create_session_service`](northstar_agent/memory/session_service.py#L38-L63) and wired into the ADK `Runner` in [`create_runner`](northstar_agent/agents/coordinator.py#L128-L158). |
| 8 | **2. Context & Memory** | Async Memory Operations | Non-blocking `asyncio.create_task` memory consolidation in [`AsyncMemoryConsolidator.schedule_consolidation`](northstar_agent/memory/async_memory.py#L137-L168) writing PII-scrubbed facts asynchronously via `aiosqlite` in [`_consolidate_and_persist`](northstar_agent/memory/async_memory.py#L97-L135), triggered after each turn in [`run_agent_turn`](northstar_agent/agents/coordinator.py#L292-L300). |
| 9 | **3. Orchestration & Logic** | Multi-Agent Patterns | Specialist ADK hierarchy: [`build_root_coordinator`](northstar_agent/agents/coordinator.py#L92-L112) delegating to [`LookupAgent`](northstar_agent/agents/lookup_agent.py#L51-L66), [`OpsPlannerAgent` (`SequentialAgent`)](northstar_agent/agents/ops_planner_agent.py#L110-L119) (`OpsPlanDrafter` -> `PolicySelfEvalCritic`), and [`ActionAndUiAgent`](northstar_agent/agents/action_ui_agent.py#L674-L698). |
| 10 | **3. Orchestration & Logic** | Strategic Model Routing | [`MODEL_ROUTING_POLICY`](northstar_agent/config/models.py#L46-L77) and [`select_model_for_task`](northstar_agent/config/models.py#L80-L92) route triage/lookups/UI to `gemini-3-flash-preview` and policy/margin planning & self-eval critique to `gemini-3.1-pro-preview`. |
| 11 | **3. Orchestration & Logic** | Guardrails & Policy Plugins | ADK callbacks [`before_model_callback`](northstar_agent/guardrails/callbacks.py#L455-L513) (prompt-injection blocking), [`before_tool_callback`](northstar_agent/guardrails/callbacks.py#L516-L691) (hard caps & token checks), [`SelfEvalPolicyCritic`](northstar_agent/guardrails/callbacks.py#L327-L449), and [`after_model_callback`](northstar_agent/guardrails/callbacks.py#L780-L832). |
| 12 | **3. Orchestration & Logic** | Human-in-the-Loop Hooks | [`execute_approved_retail_action`](northstar_agent/tools/retail_tools.py#L1269-L1501) enforces ADK `ToolContext.request_confirmation()` + persisted SQLite `pending_approvals` tokens for refunds >$100 and bulk POs (>=50 units / >$1,000), paired with human-only [`approve_pending_action`](northstar_agent/tools/retail_tools.py#L1526-L1614) / [`reject_pending_action`](northstar_agent/tools/retail_tools.py#L1617-L1739) and FastAPI HITL endpoints in [`server.py`](northstar_agent/server.py#L906-L1034). |
| 13 | **4. Observability & Tracing** | Structured JSON Logging | `structlog` JSON pipeline with ISO-8601 UTC timestamps, PII processor, and stdlib `ProcessorFormatter` in [`build_json_formatter` / `configure_logging`](northstar_agent/observability/logging.py#L44-L90) (zero `print()` calls enforced by CI in [`.github/workflows/ci.yml`](.github/workflows/ci.yml#L35-L56)). |
| 14 | **4. Observability & Tracing** | Intent vs. Outcome Capture | [`log_tool_intent`](northstar_agent/observability/logging.py#L100-L143) invoked in [`before_tool_callback`](northstar_agent/guardrails/callbacks.py#L560-L566) and [`log_tool_outcome`](northstar_agent/observability/logging.py#L146-L198) invoked with latency in [`after_tool_callback`](northstar_agent/guardrails/callbacks.py#L751-L759). |
| 15 | **4. Observability & Tracing** | Distributed Tracing | OpenTelemetry `TracerProvider` in [`configure_tracing`](northstar_agent/observability/tracing.py#L33-L108) (InMemory, Console, OTLP HTTP, and optional Cloud Trace) producing nested spans across [`coordinator.turn` / `coordinator.adk_runner`](northstar_agent/agents/coordinator.py#L224-L273) and [`tool.<name>`](northstar_agent/guardrails/callbacks.py#L536-L543). |
| 16 | **4. Observability & Tracing** | PII Redaction | Multi-pattern redactor [`redact_text`](northstar_agent/observability/pii.py#L124-L141), recursive [`redact_payload`](northstar_agent/observability/pii.py#L144-L182), and optional [`CloudDlpRedactor`](northstar_agent/observability/pii.py#L185-L314) applied across logs, tool card scrubbing, `SelfEvalPolicyCritic`, and `AsyncMemoryConsolidator`. |
| 17 | **5. Infrastructure & CI/CD** | Automated Evaluation Suites | ADK `EvalSet`-validated [`golden_dataset.evalset.json`](evals/golden_dataset.evalset.json#L1-L248), offline regression + live ADK `AgentEvaluator` harness in [`test_agent_evals.py`](evals/test_agent_evals.py#L183-L564), and automated GitHub Actions CI in [`ci.yml`](.github/workflows/ci.yml#L13-L139). |
| 18 | **5. Infrastructure & CI/CD** | Infrastructure as Code | Terraform definitions for Cloud Run v2, Secret Manager, Artifact Registry, least-privilege IAM, and Agent Engine staging bucket in [`infra/main.tf`](infra/main.tf#L1-L250), [`infra/variables.tf`](infra/variables.tf#L1-L72), and [`infra/outputs.tf`](infra/outputs.tf#L1-L24), validated in [`ci.yml`](.github/workflows/ci.yml#L121-L139) + Agent Engine deploy commands below. |
| 19 | **5. Infrastructure & CI/CD** | Secure Secret Management | [`SecretManagerLoader`](northstar_agent/config/secrets.py#L34-L174) fetches secrets from Google Cloud Secret Manager when `GCP_PROJECT_ID` is set and falls back to local `.env` without hardcoding keys; Terraform mounts `GOOGLE_API_KEY` via `secret_key_ref` in [`infra/main.tf`](infra/main.tf#L97-L183). |

---

## Deployment Guide

### Option A: Terraform + Cloud Run & Secret Manager

The `infra/` directory provisions required Google Cloud APIs, an Artifact Registry Docker repository, a least-privilege service account (`northstar-agent-sa`), a Secret Manager secret resource (`GOOGLE_API_KEY`, with no secret material in VCS/state), a Cloud Run v2 service with `/healthz` probes, and a Vertex AI Agent Engine staging bucket.

```bash
# 1. Validate formatting and HCL configuration locally (no GCP credentials required)
terraform -chdir=infra fmt -check -recursive
terraform -chdir=infra init -backend=false
terraform -chdir=infra validate

# 2. Initialize, preview, and apply against your GCP project
terraform -chdir=infra init
terraform -chdir=infra plan \
  -var="project_id=YOUR_GCP_PROJECT_ID" \
  -var="region=us-central1" \
  -var="environment=prod"

terraform -chdir=infra apply \
  -var="project_id=YOUR_GCP_PROJECT_ID" \
  -var="region=us-central1" \
  -var="environment=prod"
```

Populate the `GOOGLE_API_KEY` secret version out-of-band (never commit keys to Git or Terraform state):

```bash
printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add GOOGLE_API_KEY \
  --project="YOUR_GCP_PROJECT_ID" \
  --data-file=-
```

Build and push the container image to the provisioned Artifact Registry repository, then update the Cloud Run revision:

```bash
export AR_REPO="$(terraform -chdir=infra output -raw artifact_registry_repository)"
gcloud builds submit --project="YOUR_GCP_PROJECT_ID" \
  --tag "${AR_REPO}/northstar-retail-agent:latest"

terraform -chdir=infra apply \
  -var="project_id=YOUR_GCP_PROJECT_ID" \
  -var="image_tag=latest"
```

### Option B: Vertex AI Agent Engine (`adk deploy agent_engine` / `agents-cli`)

`northstar_agent/agent.py` exposes the module-level `root_agent` and `app` expected by Google ADK CLI and `agents-cli` for managed **Vertex AI Agent Engine** deployments. Use the staging bucket and least-privilege service account created by Terraform:

```bash
export PROJECT_ID="YOUR_GCP_PROJECT_ID"
export REGION="us-central1"
export STAGING_BUCKET="gs://${PROJECT_ID}-northstar-retail-agent-staging-prod"
export SERVICE_ACCOUNT="northstar-agent-sa@${PROJECT_ID}.iam.gserviceaccount.com"

# Deploy directly using Google ADK CLI (recommended)
adk deploy agent_engine \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --staging_bucket="${STAGING_BUCKET}" \
  --display_name="northstar-retail-ops-agent" \
  northstar_agent

# Equivalent agents-cli deployment using the same Terraform outputs
agents-cli deploy \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --staging-bucket="${STAGING_BUCKET}" \
  --service-account="${SERVICE_ACCOUNT}" \
  --agent-module="northstar_agent.agent" \
  --display-name="northstar-retail-ops-agent"
```

When running on Google Cloud with `GCP_PROJECT_ID` set, the runtime automatically resolves secrets from Google Cloud Secret Manager and can export traces to Cloud Trace (`enable_cloud_trace=True`) and route PII redaction through Cloud DLP (`CLOUD_DLP_INSPECT_TEMPLATE`).

---

## Security & Privacy

- **100% Synthetic Data**: Every product SKU, order, customer name, email, phone number, street address, and payment card reference in this repository is fictional synthetic test data for *Northstar Retail*.
- **Defense-in-Depth PII Redaction**: Emails, phone numbers, street addresses, and 13–19 digit payment card patterns are scrubbed via `northstar_agent/observability/pii.py` (with optional Google Cloud DLP integration) before entering JSON logs, tool outputs, final model responses, or persistent `memory_facts` records.
- **Mandatory HITL Gates**: Refunds > $100.00 and bulk restock POs (>= 50 units or > $1,000.00) cannot execute without explicit human sign-off via ADK `ToolConfirmation` or a verified `pending_approvals` token, enforced independently at the tool layer, `before_tool_callback`, and `SelfEvalPolicyCritic`.
- **Zero Hardcoded Secrets**: API keys are loaded at runtime via Google Cloud Secret Manager (`GCP_PROJECT_ID`) or local `.env` (git-ignored). CI scans tracked files on every push and pull request for accidental secret leaks, tracked database files, or forbidden `print()` calls.
