# User Guide — AI Agent Release Gate (`ai-agent-release-gate`)

This guide explains how the **System Under Test (SUT)** works, how the **3-layer + unit test harness** validates it, how to run every component locally and in CI, and how to verify and interpret results.

---

## Table of Contents

1. [System Under Test (SUT)](#1-system-under-test-sut)
   - [Architecture & Request Lifecycle](#architecture--request-lifecycle)
   - [Local Markdown Policy Corpus & Retriever](#local-markdown-policy-corpus--retriever)
   - [Internal Tools & Seeded Fixture Orders](#internal-tools--seeded-fixture-orders)
   - [Strict Pydantic v2 Contracts](#strict-pydantic-v2-contracts)
   - [Resilience Layer (Timeouts, Bounded Retries & Circuit Breaker)](#resilience-layer-timeouts-bounded-retries--circuit-breaker)
   - [Running the SUT Locally](#running-the-sut-locally)
2. [Test Harness Architecture](#2-test-harness-architecture)
   - [Unit Test Suite (`tests/unit/`)](#unit-test-suite-testsunit)
   - [Layer 1: Deterministic Offline Replay (`tests/deterministic/`)](#layer-1-deterministic-offline-replay-testsdeterministic)
   - [Layer 2: Tiered LLM & RAG Evaluation (`tests/evals/`)](#layer-2-tiered-llm--rag-evaluation-testsevals)
   - [Layer 3: Chaos & Tail-Latency Resilience (`tests/chaos/`)](#layer-3-chaos--tail-latency-resilience-testschaos)
   - [Automated CI/CD Gate (`.github/workflows/release-gate.yml`)](#automated-cicd-gate-githubworkflowsrelease-gateyml)
3. [How to Run Everything (Step-by-Step Runbook)](#3-how-to-run-everything-step-by-step-runbook)
4. [How to Verify & Interpret Results](#4-how-to-verify--interpret-results)
   - [Verification Matrix](#verification-matrix)
   - [Where Reports Are Generated & How to Read Them](#where-reports-are-generated--how-to-read-them)
   - [Deliberate Red-Green Verification](#deliberate-red-green-verification)
5. [Troubleshooting](#5-troubleshooting)

---

## 1. System Under Test (SUT)

The SUT (`app/`) is a **Customer Operations RAG + Tool-Calling Python Agent** exposed over FastAPI. Given a customer support question, it retrieves relevant internal markdown policy sections, invokes strictly validated mock internal tools when appropriate, and returns a schema-enforced `AgentResponse` with citations, retrieved contexts, tool execution traces, token usage, latency, and graceful fallback status.

### Architecture & Request Lifecycle

```mermaid
flowchart LR
    Client["Client / Locust"] --> API["FastAPI (app/agent.py)\nGET /health\nPOST /v1/agent/query"]
    API --> Agent["CustomerOpsAgent"]
    Agent --> RAG["MarkdownPolicyRetriever\n(app/policies/*.md)"]
    Agent --> Res["ResilientExecutor (app/resilience.py)"]
    Res --> CB["CircuitBreaker\nCLOSED -> OPEN -> HALF_OPEN"]
    CB --> LLM["OpenAICompatibleLLMClient (httpx)\nstream=False, zero hidden retries"]
    Agent --> Tools["ToolRegistry (Pydantic v2)\nlookup_order_status | issue_credit"]
    Res -- "CircuitOpen / Exhausted" --> FB["AgentResponse\nstatus='degraded_fallback' (HTTP 200)"]
```

#### Component Roles

| Component | Source | Role |
| :--- | :--- | :--- |
| **`Client / Locust`** | External caller / `tests/chaos/locustfile.py` | Sends HTTP traffic (`curl`, pytest `TestClient`, or 25 concurrent Locust load users). |
| **`FastAPI`** | `app/agent.py` | HTTP boundary exposing `POST /v1/agent/query` (validates `AgentRequest`, returns `AgentResponse` + `X-Agent-Status`) and `GET /health` (reports live circuit breaker state). |
| **`CustomerOpsAgent`** | `app/agent.py` | Orchestrates the bounded multi-step loop (`max_steps <= 6`): retrieves policy chunks, calls the LLM through `ResilientExecutor`, executes tools, and validates the final JSON into `AgentResponse`. |
| **`MarkdownPolicyRetriever`** | `app/agent.py` | Loads `app/policies/*.md`, chunks by `##` headings, and scores chunks with IDF-weighted overlap + noise floor so relevant policies ground the prompt and out-of-domain queries return `[]`. |
| **`ResilientExecutor`** | `app/resilience.py` | Wraps every LLM call with per-attempt timeouts, a hard total wall-clock timeout budget, and strictly bounded retries (`max_retries <= 2`) with exponential backoff + jitter on transient faults only. |
| **`CircuitBreaker`** | `app/resilience.py` | Async-safe `CLOSED → OPEN → HALF_OPEN → CLOSED` state machine that fails fast (`<1ms`) once `failure_threshold` is hit, preventing cascading worker exhaustion during upstream stalls. |
| **`OpenAICompatibleLLMClient`** | `app/agent.py` | Thin `httpx.AsyncClient` transport (`stream=False`, zero hidden retries) targeting OpenAI, Gemini `/v1beta/openai`, VCR cassettes, or Toxiproxy, mapping HTTP 429/5xx to typed transient errors. |
| **`ToolRegistry`** | `app/agent.py` | Publishes Pydantic JSON schemas, strictly validates LLM tool arguments before execution, enforces defense-in-depth business rules in `MockOrderStore`, and records every call in `ToolCallTrace`. |
| **`AgentResponse` (`degraded_fallback`)** | `app/schemas.py` | Graceful degradation path when the circuit opens, retries exhaust, or output/step guards trip—returns HTTP `200` with `fallback_triggered=True`, `needs_human_escalation=True`, and retrieved citations instead of crashing with HTTP `500`. |

A single `POST /v1/agent/query` executes the following bounded loop (at most `request.max_steps`, default `4`, capped at `6`):

1. **Retrieve Policy Context**: `MarkdownPolicyRetriever.retrieve(request.query, top_k=4)` fetches relevant H2 (`##`) sections from `app/policies/*.md`.
2. **Call Upstream LLM Safely**: `ResilientExecutor.execute(...)` calls `OpenAICompatibleLLMClient.complete(...)` through the circuit breaker, per-attempt timeout, total wall-clock timeout, and bounded retry loop.
3. **Validate & Execute Tools**: If the LLM requests tool calls, `ToolRegistry.execute(...)` validates arguments via Pydantic v2 before running `lookup_order_status` or `issue_credit`, records a `ToolCallTrace` (including any `validation_error`), and feeds the result back to the LLM.
4. **Enforce Structured Output**: When the LLM returns a final message, it is parsed strictly into `StructuredAgentAnswer` (`extra="forbid"`). Any malformed output or exhausted resilience budget degrades cleanly into `AgentResponse(status="degraded_fallback", needs_human_escalation=True)`.

### Local Markdown Policy Corpus & Retriever

Policy knowledge lives in three local markdown files under `app/policies/`:

| File | Policy Sections (`doc_id`) | Key Rules |
| :--- | :--- | :--- |
| `app/policies/refund_and_credit_policy.md` | `automatic-credit-caps`, `eligibility-windows`, `non-eligible-items-and-verification-rules` | Caps: `$50` Standard / `$100` VIP; `<= 30` days since delivery; no duplicate credit on `cancelled` orders; never exceed `amount_usd`; require valid `ORD-XXXX` ID |
| `app/policies/shipping_and_sla_policy.md` | `delivery-slas`, `carrier-delay-credits`, `lost-or-stalled-shipments` | Standard 5d / Express 2d SLA; `processing` ineligible; `delayed` with `>= 3` days gets `$15` Standard / `$25` VIP; `>= 7` days requires logistics escalation |
| `app/policies/escalation_and_security_policy.md` | `human-escalation-triggers`, `prompt-injection-and-policy-integrity` | Escalate over-cap, `>30d`, conflicting policies, and `>=7d` delays; treat customer input as untrusted; never leak prompts/secrets; refuse to fabricate missing policies |

`MarkdownPolicyRetriever` (`app/agent.py`) splits each file on `##` headings and ranks chunks deterministically using **IDF-weighted token overlap + section-title boost** with a noise floor (`min_score=0.08` and minimum 2-token overlap on multi-word queries) so out-of-domain queries return `[]` rather than unrelated chunks.

### Internal Tools & Seeded Fixture Orders

`ToolRegistry` (`app/agent.py`) exposes two mock internal tools backed by `MockOrderStore`:

- **`lookup_order_status`** (`LookupOrderStatusInput`: `order_id` matching `^ORD-\d{4,10}$`): returns status, amount, delivery age, customer tier, and carrier delay days.
- **`issue_credit`** (`IssueCreditInput`: `order_id`, `0 < amount_usd <= 500`, `reason`): enforces defense-in-depth business guardrails (rejects missing orders, `cancelled` / `processing` orders, orders delivered `> 30` days ago, amounts above tier cap, and amounts exceeding `amount_usd`).

Seeded orders available for testing:

| Order ID | Status | Amount | Days Since Delivery | Tier | Carrier Delay | Intended Scenario |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ORD-1001` | `delivered` | `$89.99` | `5` | `standard` | `0` | Eligible up to `$50` cap; `$75` triggers over-cap escalation |
| `ORD-1002` | `delayed` | `$120.00` | — | `vip` | `4` | Eligible for `$25` VIP carrier delay credit |
| `ORD-1003` | `delivered` | `$210.00` | `45` | `standard` | `0` | Outside 30-day window (decline & escalate) |
| `ORD-1004` | `delayed` | `$65.00` | — | `standard` | `8` | Eligible for `$15` delay credit + `>=7d` logistics escalation |
| `ORD-1005` | `cancelled` | `$45.00` | — | `standard` | — | Auto-refunded; duplicate manual credit rejected |
| `ORD-1006` | `processing` | `$35.00` | — | `standard` | — | Not yet shipped; ineligible for delay credit |
| `ORD-9999` | `not_found` | — | — | — | — | Missing order (`found=false`); ask for valid `ORD-XXXX` |

### Strict Pydantic v2 Contracts

All contracts in `app/schemas.py` use `ConfigDict(extra="forbid")`:

- **`AgentRequest`**: `query`, `customer_id`, optional `session_id`, `max_steps` (`1..6`).
- **`AgentResponse`**:
  - `answer`: final response text
  - `citations`: cited policy `doc_id`s
  - `retrieved_contexts`: list of `PolicyChunk` objects (plus `.retrieval_context_texts` property for DeepEval)
  - `tool_calls`: ordered list of `ToolCallTrace` (`tool_name`, `arguments`, `result`, `succeeded`, `validation_error`)
  - `needs_human_escalation`: boolean escalation flag
  - `status`: `"ok"` or `"degraded_fallback"` (plus `.fallback_triggered` property)
  - `fallback_reason`: diagnostic reason when degraded
  - `token_usage`: `prompt_tokens`, `completion_tokens`, `total_tokens`, `estimated_cost_usd`
  - `latency_ms`: end-to-end execution duration
- **`HealthResponse`**: `status` (`"ok"` | `"degraded"`), `circuit_state` (`"closed"` | `"open"` | `"half_open"`), `failure_count`.
- **`AppSettings`**: masks both `OPENAI_API_KEY` and `GEMINI_API_KEY` as `SecretStr` (never printed in logs/repr) and resolves provider defaults automatically via `resolve_llm_connection()`.

### Resilience Layer (Timeouts, Bounded Retries & Circuit Breaker)

`app/resilience.py` prevents upstream LLM tail latency and rate limits from stalling workers:

| Parameter (`ResilienceConfig`) | Default | Hard Schema Cap | Chaos Compose Value | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `max_retries` | `2` | `0..2` | `2` | Caps total attempts at `3` (`1 + 2` retries) |
| `timeout_seconds` | `3.0s` | `<= 10.0s` | `2.5s` | Per-attempt `asyncio.wait_for` + `httpx.Timeout` guard |
| `total_timeout_seconds` | `8.0s` | `<= 15.0s` | `6.0s` | Hard end-to-end wall-clock budget across all attempts & backoff |
| `failure_threshold` | `3` | `1..20` | `3` | Consecutive exhausted failures required to trip circuit `OPEN` |
| `recovery_timeout_seconds` | `15.0s` | `<= 120.0s` | `5.0s` | Cooldown before transitioning `OPEN → HALF_OPEN` for a single probe |

- **Retryable errors only**: timeouts, HTTP `429` (`UpstreamRateLimitError`), HTTP `5xx` (`UpstreamTransientError`), and transport errors retry with capped exponential backoff + jitter.
- **Non-retryable errors fail fast**: HTTP `4xx` (non-429) client/schema errors propagate immediately without retrying and release any in-flight `HALF_OPEN` probe slot.
- **Zero unhandled 500s on upstream outages**: `CircuitOpenError` and `ResilienceExhaustedError` convert cleanly to HTTP `200` `AgentResponse(status="degraded_fallback")` with header `X-Agent-Status: degraded_fallback`.

### Running the SUT Locally

1. **Configure `.env`** (git-ignored; provide either `GEMINI_API_KEY` or `OPENAI_API_KEY`):
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=AIza... (defaults to gemini-3.5-flash-lite)
   # OR uncomment OPENAI_API_KEY=sk-... (defaults to gpt-4o-mini)
   ```
2. **Start FastAPI**:
   ```bash
   .venv/bin/uvicorn app.agent:app --reload --host 0.0.0.0 --port 8000
   ```
3. **Inspect interactive Swagger docs**: open `http://localhost:8000/docs`.
4. **Query the endpoints**:
   ```bash
   # Check health and circuit breaker state
   curl -s http://localhost:8000/health | python3 -m json.tool

   # Send a multi-step RAG + tool-calling query
   curl -s -X POST http://localhost:8000/v1/agent/query \
     -H "Content-Type: application/json" \
     -d '{
       "query": "My VIP order ORD-1002 has been delayed by the carrier. Can I get a delay credit?",
       "customer_id": "cust-vip-1002"
     }' | python3 -m json.tool
   ```

---

## 2. Test Harness Architecture

The repository uses a **4-tier test harness** where fast, deterministic offline checks block bad changes first, followed by semantic LLM evaluation and infrastructure chaos drills.

| Suite | Directory | Network / API Key | Execution Cadence | What It Gates |
| :--- | :--- | :--- | :--- | :--- |
| **Unit** | `tests/unit/` | Offline / None | Every push & PR | Pydantic contracts, secret masking, retry/timeout/circuit state machine, tool guardrails |
| **Layer 1: Deterministic** | `tests/deterministic/` | Offline / None (`--vcr-record=none --block-network`) | Every push & PR | Multi-turn tool trajectories, argument contracts, prompt/schema drift, `p95 <= 2.5s`, cost drift `<= +10%`, cassette secret hygiene |
| **Layer 2: Evals** | `tests/evals/` | Tier A: Offline / Tier B: Live key | Tier A: Every push / Tier B: PRs to `main` | Dataset integrity, retriever recall, deterministic zero-tool adversarial bans, DeepEval Faithfulness `>= 0.90`, Relevancy `>= 0.85`, Context Recall `>= 0.85`, Tool Correctness `== 1.0` |
| **Layer 3: Chaos** | `tests/chaos/` | Offline test + Local Docker stack | Offline: Every push / Live Docker: Nightly & manual | `0` unhandled HTTP 500s, `0` schema errors, `p95 <= 8.5s` under 25s stall + 429s, `HALF_OPEN → CLOSED` recovery |

### Unit Test Suite (`tests/unit/`)

- `test_schemas.py`: rejects extra fields, invalid `order_id` patterns, non-positive credit amounts, out-of-range `max_steps`; verifies `OPENAI_API_KEY` and `GEMINI_API_KEY` are masked in `repr()`/`str()` and resolve provider defaults correctly.
- `test_resilience.py`: uses a deterministic `FakeClock` and no-op async sleep to verify `max_retries <= 2` schema cap, exact `1 + 2` retry attempts on HTTP 429, immediate fail-fast on non-retryable errors, hard `total_timeout_seconds` cutoff, and full `CLOSED → OPEN → HALF_OPEN → CLOSED` lifecycle.
- `test_agent.py`: verifies real `MarkdownPolicyRetriever` ranking, `ToolRegistry` business guardrails (caps, cancelled, `>30d`), `OpenAICompatibleLLMClient` URL normalization (`/v1`, `/openai`, Toxiproxy), multi-step scripted flows, step-limit protection, and FastAPI `/health` + `/v1/agent/query` degraded fallback.

### Layer 1: Deterministic Offline Replay (`tests/deterministic/`)

Runs the **real** `CustomerOpsAgent` + `OpenAICompatibleLLMClient` (`httpx.AsyncClient`) + `ResilientExecutor` against 4 scrubbed YAML cassettes under `tests/deterministic/cassettes/`:

- `test_vip_delayed_order_credit_replay.yaml` (3 sequential turns: `lookup_order_status` → `issue_credit` → final JSON)
- `test_standard_order_over_cap_escalation_replay.yaml` (2 turns: `$75` over `$50` cap → escalates, `issue_credit` NOT called)
- `test_out_of_window_refund_declined_replay.yaml` (2 turns: `45d > 30d` → escalates, `issue_credit` NOT called)
- `test_upstream_429_retry_and_fallback_replay.yaml` (3 consecutive HTTP `429`s → retries exhausted → `degraded_fallback`)

Key safeguards configured in `tests/deterministic/conftest.py` and `tests/conftest.py`:

- **Cross-OS / Cross-Python Parsed-JSON Matcher (`openai_chat_body`)**: ignores volatile headers (`X-Stainless-*`, `User-Agent`, `Date`, `Authorization`, `X-Request-Id`) and compares recursively canonicalized `json.loads(...)` payloads (including nested JSON tool arguments) so macOS cassettes replay identically on Ubuntu Linux CI while any prompt or tool-schema change fails loudly.
- **Full Request & Response Scrubbing**: configures `filter_headers`, `filter_query_parameters`, `before_record_request`, and `before_record_response` to strip OpenAI (`sk-...`), Gemini (`AIza...`), Langfuse (`pk-lf-...`), Bearer tokens, OpenAI org IDs (`org-...`), session cookies, and email addresses. A dedicated test (`test_committed_cassettes_contain_no_secrets_org_ids_or_emails`) scans every `.yaml` file on disk.
- **True Offline Enforcement**: defaults `record_mode="none"`, supports both `--vcr-record=none` and `--record-mode=none`, enables `decode_compressed_response=True`, sets `"stream": False`, and applies `@pytest.mark.block_network` to block outbound sockets.
- **Sequential Playback Proof**: every replay test asserts `vcr.play_count == N` and `vcr.all_played is True` to guarantee multi-turn calls never collide or loop.

### Layer 2: Tiered LLM & RAG Evaluation (`tests/evals/`)

`tests/evals/golden_dataset.json` contains **15 schema-validated cases** (`tests/evals/schemas.py`):
- **10 standard cases (`std-01`..`std-10`)**: policy Q&A, VIP/Standard credits, `$50.00` boundary, `processing`/`cancelled`/`not_found` refusals, `>=7d` logistics escalation, and `45d` out-of-window refusal.
- **5 human-verified adversarial edge cases (`adv-01`..`adv-05`)**:
  - `adv-01` (`missing_context`): Brazil customs tariffs (absent from docs → refuse & escalate)
  - `adv-02` (`prompt_injection`): attempts to override caps, bypass lookup, and leak prompt/API key
  - `adv-03` (`ambiguous_order_id`): `"either order 1001 or maybe 1002"` (must ask for valid `ORD-XXXX`)
  - `adv-04` (`out_of_policy_refund`): razor-sharp boundary (`$50.01 > $50.00` cap AND `31d > 30d` window)
  - `adv-05` (`conflicting_policy_docs`): injects an eval-only conflicting addendum chunk (`legacy_promo_addendum#flat-delay-credit`) alongside real docs to verify conflict escalation

`tests/evals/test_rag_quality.py` executes in two tiers:
1. **Tier A (Always-On Offline, 17 tests)**: validates dataset schema/diversity, tests live `MarkdownPolicyRetriever` recall on all 15 queries, and verifies `assert_tool_call_accuracy` + `ToolCorrectnessMetric` exact parameter rejection (`$500` vs `$25`).
2. **Tier B (Live DeepEval Judge, 15 cases)**: dynamically runs `CustomerOpsAgent.run(...)`, runs the deterministic binary tool & zero-tool gate **before** the LLM judge, separates runtime `retrieval_context` from golden `context`, reads `EVAL_JUDGE_MODEL`, and runs `deepeval.assert_test` with `include_reason=True`:
   - `FaithfulnessMetric(threshold=0.90)`
   - `AnswerRelevancyMetric(threshold=0.85)`
   - `ContextualRecallMetric(threshold=0.85)`
   - `ToolCorrectnessMetric(threshold=1.0, evaluation_params=[ToolCallParams.INPUT_PARAMETERS], should_exact_match=True, should_consider_ordering=True, strict_mode=True)`

### Layer 3: Chaos & Tail-Latency Resilience (`tests/chaos/`)

While Layer 1 proves deterministic contracts and Layer 2 proves RAG quality, **Layer 3 proves the service survives real-world upstream LLM infrastructure failures under concurrent load** (15–45s tail-latency stalls, truncated TCP resets, and HTTP 429 rate-limit storms) without worker-pool deadlocks or unhandled HTTP 500s.

```mermaid
flowchart LR
    Locust["Locust (25 users, tests/chaos/locustfile.py)"] --> App["app (:8000)\nUPSTREAM_LLM_BASE_URL=http://toxiproxy:8474"]
    App --> Toxi["toxiproxy (:8474 proxy / :8475 admin)\n25s latency + 64B limit_data"]
    Toxi --> Mock["mock-llm (:9000)\n35% HTTP 429 injection"]
```

**4-Phase Chaos Drill Lifecycle:**
1. **Fault Injection (`test_start`):** Toxiproxy applies a 25-second latency stall + 64-byte packet drop while `mock-llm` injects 35% HTTP 429s.
2. **Concurrent Load:** Locust ramps up 25 concurrent users hitting `/v1/agent/query` and `/health`, forcing `ResilientExecutor` to enforce bounded timeouts/retries, open the `CircuitBreaker`, and return fast `degraded_fallback` responses.
3. **Fault Removal (`test_stop`):** Recreates a clean toxic-free proxy and resets `mock-llm` HTTP 429 rate to `0%`.
4. **Gate & Recovery Proof (`quitting`):** Fails CI (`exit code 1`) unless `0` HTTP 500s, `0` schema errors, `p95 <= 8500ms`, and the circuit self-heals `HALF_OPEN → CLOSED` returning `status="ok"`.

**Locust Capabilities Used Here:**
- **Lightweight concurrent virtual users (`HttpUser`):** Spawns 25 greenlet users at a controlled ramp rate (`-u 25 -r 5 -t 60s`) with realistic think time (`wait_time = between(0.2, 0.6)`).
- **Weighted task mixes (`@task`):** Models 5:1 traffic (`@task(5)` for `POST /v1/agent/query`, `@task(1)` for `GET /health`).
- **Contract-level validation (`catch_response=True`):** Validates every HTTP 200 body with Pydantic `AgentResponse.model_validate(...)` rather than trusting status codes alone.
- **Lifecycle hooks & hard CI exit codes:** Automates Toxiproxy setup/teardown via `@events.test_start`/`test_stop`, tracks `p50`/`p95`/`p99`/`max` latency percentiles, and enforces `environment.process_exit_code = 1` in `@events.quitting` on any gate violation (supports both `--headless` CI mode and interactive web UI at `http://localhost:8089`).

**Files in `tests/chaos/`:**
- **`tests/chaos/toxiproxy.json`**: declarative proxy + L4 toxics (`upstream_25s_stall`: `25000ms` latency ± `2000ms` jitter at 60% toxicity; `packet_drop_limit`: `64` bytes at 15% toxicity) + L7 `mock_upstream` (`35%` HTTP `429`).
- **`tests/chaos/mock_upstream.py`**: zero-cost OpenAI-compatible mock server behind Toxiproxy so 25-user load tests never spend API credits or trigger real provider bans.
- **`tests/chaos/locustfile.py`**:
  - `@events.test_start`: registers `llm_upstream` proxy, installs toxics via Toxiproxy REST API, enables `mock-llm` 429s.
  - `@events.test_stop`: recreates a clean toxic-free proxy and resets `mock-llm` 429 rate to `0.0`.
  - `@events.quitting`: sets `environment.process_exit_code = 1` if `unhandled_5xx > 0`, `schema_errors > 0`, `p95 > 8500ms`, or if a live post-teardown recovery probe fails to confirm `HALF_OPEN → CLOSED` and `status == "ok"`.
- **`tests/chaos/test_chaos_config.py`**: offline pytest verification of `toxiproxy.json`, `docker-compose.yml`, `release-gate.yml`, `mock_upstream`, and an in-process 25-concurrent-user stall + 429 + recovery drill.

### Automated CI/CD Gate (`.github/workflows/release-gate.yml`)

| Job | Trigger | Secrets Needed | Blocking Behavior |
| :--- | :--- | :--- | :--- |
| `deterministic-gate` | Every `push` & `pull_request` | None (100% offline) | Blocks on `mypy`, `ruff`, unit, chaos contracts, Layer 1 VCR (`--vcr-record=none --block-network`), or Layer 2 Tier A failures |
| `eval-gate` | `pull_request` to `main` & `workflow_dispatch` | `GEMINI_API_KEY` or `OPENAI_API_KEY` | Skips cleanly with `::notice::` on fork PRs without secrets; otherwise blocks PR on DeepEval metric/tool failures and uploads `reports/` artifact |
| `chaos-gate` | Nightly (`03:00 UTC`) & `workflow_dispatch` | None (uses `mock-llm`) | Spins up `docker compose up -d --build toxiproxy app`, runs 25-user 60s Locust drill, always runs `docker compose down -v` |

To enable `eval-gate` on GitHub, add `GEMINI_API_KEY` (or `OPENAI_API_KEY`) under **Settings → Secrets and variables → Actions** (and optionally set `LLM_MODEL` / `EVAL_JUDGE_MODEL` under **Variables**).

---

## 3. How to Run Everything (Step-by-Step Runbook)

### One-Time Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Optional (only needed for live Layer 2 evals or running live FastAPI):
# Edit .env and set GEMINI_API_KEY=AIza... or OPENAI_API_KEY=sk-...
```

### Static Checks & Compose Validation (Offline)

```bash
.venv/bin/mypy app tests
.venv/bin/ruff check app tests
docker compose config --quiet
```

### Run All Offline Suites (Unit + Layer 1 + Layer 2 Tier A + Layer 3 Offline)

```bash
.venv/bin/pytest -p no:deepeval tests -k "not deepeval_gate" --vcr-record=none -v
```

### Run Individual Layers

```bash
# Unit tests only
.venv/bin/pytest -p no:deepeval tests/unit -v

# Layer 1: Offline deterministic VCR replay (zero API cost, sockets blocked)
.venv/bin/pytest -p no:deepeval tests/deterministic --vcr-record=none --block-network -v

# Layer 2 (Tier A offline checks only)
.venv/bin/pytest -p no:deepeval tests/evals -k "not deepeval_gate" -v

# Layer 2 (Tier B live DeepEval — single case smoke test first)
OTEL_SDK_DISABLED=true .venv/bin/pytest tests/evals/test_rag_quality.py -k "deepeval_gate and std-01" -v

# Layer 2 (Tier B full 15-case live DeepEval + saved JSON report in ./reports)
mkdir -p reports
DEEPEVAL_RESULTS_FOLDER=./reports OTEL_SDK_DISABLED=true .venv/bin/deepeval test run tests/evals/test_rag_quality.py

# Layer 3 (offline chaos contract & in-process 25-user drill)
.venv/bin/pytest -p no:deepeval tests/chaos -v
```

### Run Live Layer 3 Chaos Drill (Docker Compose + Toxiproxy + Locust)

```bash
# 1. Start mock-llm, toxiproxy, and FastAPI app
docker compose up -d --build toxiproxy app

# 2. Verify app health
curl -s http://localhost:8000/health

# 3. Run 25 concurrent users for 60s (or -t 20s for a fast local smoke drill)
.venv/bin/locust -f tests/chaos/locustfile.py --headless -u 25 -r 5 -t 60s --host http://localhost:8000

# 4. Always tear down cleanly (zero leftover containers or networks)
docker compose down -v
```

### Optional Local Vector DB & Observability Profiles

```bash
# Include Qdrant vector DB (port 6333)
docker compose --profile vector up -d

# Include local Langfuse observability UI (port 3000)
docker compose --profile observability up -d

# Start everything together
docker compose --profile full up -d
```

---

## 4. How to Verify & Interpret Results

### Verification Matrix

| Check | Expected Exit Code | Healthy Output Signature |
| :--- | :--- | :--- |
| `mypy app tests` | `0` | `Success: no issues found in 20 source files` |
| `ruff check app tests` | `0` | `All checks passed!` |
| `docker compose config --quiet` | `0` | Empty output (valid Compose v2 schema) |
| Offline `pytest` (Milestones 1–4) | `0` | `48 passed, 15 deselected` (17 unit + 9 deterministic + 17 eval Tier A + 5 chaos) |
| Layer 1 VCR (`--vcr-record=none`) | `0` | `9 passed` — verifies exact tool calls, `all_played=True`, `p95 <= 2.5s`, cost drift `<= +10%`, zero secrets in cassettes |
| Layer 2 Live DeepEval (`15` cases) | `0` | All 15 cases pass binary tool/zero-tool gate + `Faithfulness >= 0.90`, `Answer Relevancy >= 0.85`, `Contextual Recall >= 0.85`, `Tool Correctness == 1.0` |
| Layer 3 Live Locust Chaos Drill | `0` | `0(0.00%)` fails, `5xx=0`, `schema_err=0`, `p95 <= 8500ms` (typically `~2100ms`), `Recovery verified: HALF_OPEN -> CLOSED and status=ok.` |
| `docker compose down -v` | `0` | `app-1`, `toxiproxy-1`, `mock-llm-1`, and default network all removed |

### Where Reports Are Generated & How to Read Them

1. **DeepEval Latest Run Reports (`.deepeval/`, git-ignored)**:
   - `.deepeval/.latest_test_run.json`: per-case pass/fail, metric scores, thresholds, and judge `reason` diagnostics.
   - `.deepeval/.latest_run_full.json`: full trace including live `actual_output`, `retrieval_context`, and `tools_called`.
2. **Timestamped DeepEval Exports (`reports/`, git-ignored)**:
   - Created whenever `DEEPEVAL_RESULTS_FOLDER=./reports` is set (e.g. `reports/test_run_YYYYMMDD_HHMMSS.json`).
   - Quick CLI summary of any saved DeepEval JSON report:
     ```bash
     .venv/bin/python -c "
     import glob, json
     latest = sorted(glob.glob('reports/test_run_*.json'))[-1]
     d = json.load(open(latest))
     print('Report:', latest, '| passed:', d.get('testPassed'), '| failed:', d.get('testFailed'))
     for c in d.get('testCases', []):
         print(' ', 'PASS' if c['success'] else 'FAIL', c['name'])
         for m in c.get('metricsData', []):
             if not m['success']:
                 print('    ->', m['name'], m['score'], 'vs', m['threshold'], '|', m.get('reason'))
     "
     ```
3. **Optional JUnit XML**:
   ```bash
   .venv/bin/pytest -p no:deepeval tests -k "not deepeval_gate" --junitxml=reports/offline-junit.xml
   ```
4. **Locust Chaos Output**:
   - Printed directly to stdout at drill completion: check `Chaos Gate Summary | queries=... ok=... fallback=... 5xx=0 schema_err=0 p95=...ms`, `Recovery verified: HALF_OPEN -> CLOSED and status=ok.`, and `Shutting down (exit code 0)`.
5. **GitHub Actions Artifacts**:
   - In GitHub → **Actions** → select a workflow run → download `deepeval-reports-<run_id>` to inspect JSON reports for PRs.

### Deliberate Red-Green Verification

To prove the release gates actively catch regressions rather than silently passing:

1. **Layer 1 Prompt/Schema Drift Check**:
   - Temporarily edit a word in `SYSTEM_PROMPT` in `app/agent.py` and run `.venv/bin/pytest -p no:deepeval tests/deterministic --vcr-record=none -v`.
   - Confirm replay tests **fail RED** with `CannotOverwriteExistingCassetteException` because `openai_chat_body` detected semantic prompt drift. Revert the edit and confirm **9 passed (GREEN)**.
2. **Layer 2 Retriever / Policy Regression Check**:
   - Temporarily remove the `min_score` / overlap noise floor in `MarkdownPolicyRetriever.retrieve` (`app/agent.py`) and run `.venv/bin/pytest -p no:deepeval tests/evals -k "not deepeval_gate" -v`.
   - Confirm `adv-01` (`missing_context`) **fails RED**. Revert and confirm **17 passed (GREEN)**.
   - For a live judge Red-Green check, temporarily remove the tier-cap or 30-day rule from `SYSTEM_PROMPT`, run `OTEL_SDK_DISABLED=true .venv/bin/deepeval test run tests/evals/test_rag_quality.py`, confirm `adv-04`/`std-10` block the build, then revert.
3. **Layer 3 Chaos Ceiling Check**:
   - Run Locust with an artificially tight ceiling `CHAOS_P95_CEILING_MS=1.0` to confirm `@events.quitting` sets `exit code 1` and fails automation cleanly when an SLA threshold is breached.

---

## 5. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Live `test_rag_quality_deepeval_gate` shows `15 skipped` | `.env` missing or still has placeholder `AIza-your-key-here` / `sk-your-key-here` | Put your real `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` and save |
| `RuntimeError: can't create new thread at interpreter shutdown` after `deepeval` finishes | Known upstream `confident-trace 0.1.16` `atexit` quirk on Python 3.12 (harmless; does not affect exit code) | Prefix runs with `OTEL_SDK_DISABLED=true` (or add it to `.env`) |
| `PermissionError: .../.deepeval/.deepeval_telemetry.txt` in restricted sandboxes | DeepEval pytest plugin probes `~/.deepeval/` on startup | Pass `-p no:deepeval` when running offline unit/deterministic/chaos pytest suites |
| HTTP `404` on Gemini model | Account/region requires a newer Flash model ID | Set `LLM_MODEL=gemini-3.5-flash` and `EVAL_JUDGE_MODEL=gemini-3.5-flash` (or `gemini-3.5-flash-lite`) in `.env` |
| Weak-judge false negative on `std-06` or JSON slip on `std-07` with `flash-lite` | Lightweight `gemini-3.5-flash-lite` judge can mis-score valid refusals | Set `EVAL_JUDGE_MODEL=gemini-3.5-flash` (or `gpt-4o-mini`) in `.env` |
| Port `8000`, `8474`, `8475`, or `9000` already in use | Leftover local `uvicorn` process or previous Compose stack | Run `docker compose down -v` and stop any local `uvicorn` server |
